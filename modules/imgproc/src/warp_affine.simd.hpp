// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

namespace cv {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

void warpAffine8u(const Mat& src, Mat& dst, const int* adelta, const int* bdelta,
                  const double* M, int interpolation, int borderType, const double* borderValue);

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY
#if CV_SVE
namespace {

// The original bilinear table uses 15-bit coefficients. Each coefficient
// is a multiple of 32 except at an integer position, where the correction
// (32767 + 1) cannot change the rounded 8-bit value.
static inline svuint32_t vertical(svuint32_t top, svuint32_t bot, svuint32_t v)
{
    const svbool_t pg = svptrue_b32();
    svuint32_t sum = svmla_u32_x(pg, svlsl_n_u32_x(pg, top, 5), svsub_u32_x(pg, bot, top), v);
    return svlsr_n_u32_x(pg, svadd_n_u32_x(pg, sum, 512), 10);
}

static inline svuint32_t dotPair(svuint32_t a, svuint32_t b, svuint32_t weights, svuint32_t v)
{
    const svuint8_t w = svreinterpret_u8_u32(weights);
    return vertical(svdot_u32(svdup_u32(0), svreinterpret_u8_u32(a), w),
                    svdot_u32(svdup_u32(0), svreinterpret_u8_u32(b), w), v);
}

// Two channels per word: horizontal results fit in 13 bits each. Separate
// them before the vertical multiply so the 18-bit sums cannot overlap.
static inline svuint32_t pairedChannels(svuint32_t a, svuint32_t b, svuint32_t c, svuint32_t d,
                                       svuint32_t u, svuint32_t v)
{
    const svbool_t pg = svptrue_b32();
    a = svand_n_u32_x(pg, a, 0x00ff00ff);
    b = svand_n_u32_x(pg, b, 0x00ff00ff);
    c = svand_n_u32_x(pg, c, 0x00ff00ff);
    d = svand_n_u32_x(pg, d, 0x00ff00ff);
    svuint32_t top = svmla_u32_x(pg, svlsl_n_u32_x(pg, a, 5), svsub_u32_x(pg, b, a), u);
    svuint32_t bot = svmla_u32_x(pg, svlsl_n_u32_x(pg, c, 5), svsub_u32_x(pg, d, c), u);
    svuint32_t low = vertical(svand_n_u32_x(pg, top, 65535), svand_n_u32_x(pg, bot, 65535), v);
    svuint32_t high = vertical(svlsr_n_u32_x(pg, top, 16), svlsr_n_u32_x(pg, bot, 16), v);
    return svorr_u32_x(pg, low, svlsl_n_u32_x(pg, high, 16));
}

template<int cn>
static inline void storePixels(uchar* dst, int count, svbool_t pg, svuint32_t pixels, svuint8_t pack)
{
    if (cn == 1)
        svst1b_u32(pg, dst, pixels);
    else if (cn == 2)
        svst1h_u32(pg, (uint16_t*)dst, pixels);
    else if (cn == 3)
        svst1_u8(svwhilelt_b8_s32(0, count * 3), dst, svtbl_u8(svreinterpret_u8_u32(pixels), pack));
    else
        svst1_u32(pg, (uint32_t*)dst, pixels);
}

template<int cn>
static inline void constantEdge(const Mat& src, uchar* dst, const int* ad, const int* bd,
                                int x0, int y0, int count, const uchar* fill)
{
    for (int k = 0; k < count; ++k, dst += cn)
    {
        const int X = (int)((unsigned)x0 + ad[k]) >> 5;
        const int Y = (int)((unsigned)y0 + bd[k]) >> 5;
        const int x = X >> 5, y = Y >> 5, u = X & 31, v = Y & 31;
        const uchar* p[4];
        for (int j = 0; j < 4; ++j)
        {
            const int sx = x + (j & 1), sy = y + (j >> 1);
            p[j] = (unsigned)sx < (unsigned)src.cols && (unsigned)sy < (unsigned)src.rows
                 ? src.ptr(sy) + sx * cn : fill;
        }
        for (int ch = 0; ch < cn; ++ch)
        {
            int top = p[0][ch] * (32-u) + p[1][ch] * u;
            int bot = p[2][ch] * (32-u) + p[3][ch] * u;
            dst[ch] = (uchar)((top * (32-v) + bot * v + 512) >> 10);
        }
    }
}

template<int cn, bool nearest>
static void affineRows(const Mat& src, const Mat& dst, const Range& range, const int* adelta,
                       const int* bdelta, const double* M, int borderType, const Scalar& fill)
{
    const int lanes = (int)svcntw();
    const unsigned roundDelta = nearest ? 512 : 16;
    const unsigned stride = (unsigned)src.step;
    // SVE supports up to 256 bytes per vector. Only the first 3*lanes
    // indices are stored for C3. Other channel counts need no permutation.
    uchar indices[256] = {};
    if (cn == 3)
        for (int k = 0; k < 3 * lanes; ++k)
            indices[k] = (uchar)(k + k / 3);
    const svuint8_t pack = svld1_u8(svptrue_b8(), indices);
    uchar border[4] = {};
    unsigned color = 0;
    for (int c = 0; c < cn; ++c)
    {
        border[c] = saturate_cast<uchar>(fill[c]);
        color |= (unsigned)border[c] << (8*c);
    }
    for (int y = range.start; y < range.end; ++y)
    {
        // Keep the same 10-bit fixed-point coordinates as warpAffineBlockline.
        const int x0 = (int)((unsigned)saturate_cast<int>((M[1]*y + M[2])*1024) + roundDelta);
        const int y0 = (int)((unsigned)saturate_cast<int>((M[4]*y + M[5])*1024) + roundDelta);
        uchar* row = dst.data + (size_t)y * dst.step;
        for (int x = 0; x < dst.cols; x += lanes)
        {
            const int count = std::min(lanes, dst.cols - x);
            const svbool_t pg = svwhilelt_b32_s32(x, dst.cols);
            svint32_t X = svadd_n_s32_x(pg, svld1_s32(pg, adelta + x), x0);
            svint32_t Y = svadd_n_s32_x(pg, svld1_s32(pg, bdelta + x), y0);
            svint32_t sx = svasr_n_s32_x(pg, X, 10);
            svint32_t sy = svasr_n_s32_x(pg, Y, 10);
            if (nearest)
            {
                svbool_t valid = pg;
                if (borderType == BORDER_CONSTANT)
                {
                    valid = svand_b_z(pg,
                        svcmplt_n_u32(pg, svreinterpret_u32_s32(sx), src.cols),
                        svcmplt_n_u32(pg, svreinterpret_u32_s32(sy), src.rows));
                }
                else
                {
                    sx = svmin_n_s32_x(pg, svmax_n_s32_x(pg, sx, 0), src.cols - 1);
                    sy = svmin_n_s32_x(pg, svmax_n_s32_x(pg, sy, 0), src.rows - 1);
                }
                svuint32_t off = svmla_n_u32_x(pg, svmul_n_u32_x(pg, svreinterpret_u32_s32(sx), cn),
                                               svreinterpret_u32_s32(sy), stride);
                svuint32_t px;
                if (cn == 4)
                    px = svld1_gather_u32offset_u32(valid, (const uint32_t*)src.data, off);
                else if (cn == 1)
                    px = svld1ub_gather_u32offset_u32(valid, src.data, off);
                else
                {
                    px = svld1uh_gather_u32offset_u32(valid, (const uint16_t*)src.data, off);
                    if (cn == 3)
                    {
                        // Do not overread the last RGB pixel of the last row.
                        svuint32_t last = svld1ub_gather_u32offset_u32(valid, src.data + 2, off);
                        px = svorr_u32_x(pg, px, svlsl_n_u32_x(pg, last, 16));
                    }
                }
                storePixels<cn>(row + x*cn, count, pg, svsel_u32(valid, px, svdup_u32(color)), pack);
                continue;
            }
            svuint32_t u = svand_n_u32_x(pg, svlsr_n_u32_x(pg, svreinterpret_u32_s32(X), 5), 31);
            svuint32_t v = svand_n_u32_x(pg, svlsr_n_u32_x(pg, svreinterpret_u32_s32(Y), 5), 31);
            svbool_t outside = svorr_b_z(pg,
                svcmpge_n_u32(pg, svreinterpret_u32_s32(sx), src.cols-1),
                svcmpge_n_u32(pg, svreinterpret_u32_s32(sy), src.rows-1));
            if (svptest_any(pg, outside))
            {
                if (borderType == BORDER_CONSTANT)
                {
                    svbool_t overlap = svand_b_z(pg,
                        svcmple_n_u32(pg, svreinterpret_u32_s32(svadd_n_s32_x(pg, sx, 1)), src.cols),
                        svcmple_n_u32(pg, svreinterpret_u32_s32(svadd_n_s32_x(pg, sy, 1)), src.rows));
                    if (!svptest_any(pg, overlap))
                        storePixels<cn>(row + x*cn, count, pg, svdup_u32(color), pack);
                    else
                        constantEdge<cn>(src, row + x*cn, adelta+x, bdelta+x, x0, y0, count, border);
                    continue;
                }
                // Replicate each axis separately. A weight of 32 selects the last pixel.
                u = svsel_u32(svcmplt_n_s32(pg, sx, 0), svdup_u32(0), u);
                v = svsel_u32(svcmplt_n_s32(pg, sy, 0), svdup_u32(0), v);
                u = svsel_u32(svcmpge_n_s32(pg, sx, src.cols-1), svdup_u32(32), u);
                v = svsel_u32(svcmpge_n_s32(pg, sy, src.rows-1), svdup_u32(32), v);
                sx = svmin_n_s32_x(pg, svmax_n_s32_x(pg, sx, 0), src.cols-2);
                sy = svmin_n_s32_x(pg, svmax_n_s32_x(pg, sy, 0), src.rows-2);
            }
            svuint32_t offsets = svmla_n_u32_x(pg, svmul_n_u32_x(pg, svreinterpret_u32_s32(sx), cn),
                                               svreinterpret_u32_s32(sy), stride);
            const uchar* base = src.data;
            svuint32_t a, b, c, d;
            if (cn == 1)
            {
                a = b = svld1uh_gather_u32offset_u32(pg, (const uint16_t*)base, offsets);
                c = d = svld1uh_gather_u32offset_u32(pg, (const uint16_t*)(base + stride), offsets);
            }
            else
            {
                a = b = svld1_gather_u32offset_u32(pg, (const uint32_t*)base, offsets);
                c = d = svld1_gather_u32offset_u32(pg, (const uint32_t*)(base + stride), offsets);
                if (cn > 2)
                {
                    // The overlapping C3 gathers cover exactly six bytes.
                    const uchar* right = base + 2 * cn - 4;
                    b = svld1_gather_u32offset_u32(pg, (const uint32_t*)right, offsets);
                    d = svld1_gather_u32offset_u32(pg, (const uint32_t*)(right + stride), offsets);
                }
            }
            svuint32_t out;
            if (cn == 4)
            {
                svuint32_t even = pairedChannels(a, b, c, d, u, v);
                svuint32_t odd = pairedChannels(svlsr_n_u32_x(pg, a, 8), svlsr_n_u32_x(pg, b, 8),
                                               svlsr_n_u32_x(pg, c, 8), svlsr_n_u32_x(pg, d, 8), u, v);
                out = svorr_u32_x(pg, even, svlsl_n_u32_x(pg, odd, 8));
            }
            else
            {
                // Select bytes 0 and cn of each word with horizontal weights.
                svuint32_t inv = svsub_u32_x(pg, svdup_u32(32), u);
                svuint32_t w = svorr_u32_x(pg, inv, svlsl_n_u32_x(pg, u, (cn < 4 ? cn * 8 : 0)));
                out = dotPair(a, c, w, v);
                if (cn == 2)
                    out = svorr_u32_x(pg, out, svlsl_n_u32_x(pg, dotPair(a, c, svlsl_n_u32_x(pg, w, 8), v), 8));
                if (cn == 3)
                {
                    // Middle channel comes from byte 1 of the first word
                    // and byte 2 of the overlapping second word.
                    svuint32_t ab = svorr_u32_x(pg, svand_n_u32_x(pg, a, 0xffff), svand_n_u32_x(pg, b, 0xffff0000));
                    svuint32_t cd = svorr_u32_x(pg, svand_n_u32_x(pg, c, 0xffff), svand_n_u32_x(pg, d, 0xffff0000));
                    svuint32_t mid = svorr_u32_x(pg, svlsl_n_u32_x(pg, inv, 8), svlsl_n_u32_x(pg, u, 16));
                    out = svorr_u32_x(pg, out, svlsl_n_u32_x(pg, dotPair(ab, cd, mid, v), 8));
                    out = svorr_u32_x(pg, out, svlsl_n_u32_x(pg, dotPair(b, d, w, v), 16));
                }
            }
            storePixels<cn>(row + x*cn, count, pg, out, pack);
        }
    }
}
} // namespace

void warpAffine8u(const Mat& src, Mat& dst, const int* adelta, const int* bdelta,
                  const double* M, int interpolation, int borderType, const double* borderValue)
{
    typedef void (*Kernel)(const Mat&, const Mat&, const Range&, const int*, const int*,
                           const double*, int, const Scalar&);
    static const Kernel kernels[2][4] = {
        { affineRows<1, false>, affineRows<2, false>, affineRows<3, false>, affineRows<4, false> },
        { affineRows<1, true>,  affineRows<2, true>,  affineRows<3, true>,  affineRows<4, true> }
    };
    const Kernel kernel = kernels[interpolation == INTER_NEAREST][src.channels()-1];
    const Scalar fill(borderValue[0], borderValue[1], borderValue[2], borderValue[3]);
    parallel_for_(Range(0, dst.rows), [&](const Range& range) {
        kernel(src, dst, range, adelta, bdelta, M, borderType, fill);
    }, dst.total() / (double)(1 << 16));
}
#endif
#endif

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace cv
