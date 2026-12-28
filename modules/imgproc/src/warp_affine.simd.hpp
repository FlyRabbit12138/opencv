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

#include "warp_8u_sve.hpp"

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
                gatherNearest<cn>(src, row + x*cn, count, pg, valid, sx, sy, stride, color, pack);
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
            gatherLinear<cn>(src, row + x*cn, count, pg, sx, sy, stride, u, v, pack);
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
