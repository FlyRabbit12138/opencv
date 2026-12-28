// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

namespace cv {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

void warpPerspective8u(const Mat& src, Mat& dst, const double* M,
                       int interpolation, int borderType, const double* borderValue);

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY
#if CV_SVE
namespace {

#include "warp_8u_sve.hpp"

template<int cn>
static inline void constantEdge(const Mat& src, uchar* dst, svint32_t X, svint32_t Y,
                                int count, const uchar* fill)
{
    // Mixed border vectors are rare. Spill only their active coordinates.
    int xs[64], ys[64];
    const svbool_t pg = svwhilelt_b32_s32(0, count);
    svst1_s32(pg, xs, X);
    svst1_s32(pg, ys, Y);
    for (int k = 0; k < count; ++k, dst += cn)
    {
        const int x = xs[k] >> 5, y = ys[k] >> 5, u = xs[k] & 31, v = ys[k] & 31;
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

template<int cn>
static inline svuint8_t pixelPack()
{
    const int lanes = (int)svcntw();
    // SVE supports up to 256 bytes per vector. Only the first 3*lanes
    // indices are stored for C3. Other channel counts need no permutation.
    uchar indices[256] = {};
    if (cn == 3)
        for (int k = 0; k < 3 * lanes; ++k)
            indices[k] = (uchar)(k + k / 3);
    return svld1_u8(svptrue_b8(), indices);
}

template<int cn>
static inline unsigned borderColor(const Scalar& fill, uchar* border)
{
    unsigned color = 0;
    for (int c = 0; c < cn; ++c)
    {
        border[c] = saturate_cast<uchar>(fill[c]);
        color |= (unsigned)border[c] << (8*c);
    }
    return color;
}

// X and Y are integer coordinates for nearest, otherwise in 1/32 pixels.
template<int cn, bool nearest>
static inline void sample8u(const Mat& src, uchar* dst, int count, svbool_t pg, svint32_t X, svint32_t Y,
                            int borderType, const uchar* border, unsigned color, svuint8_t pack)
{
    const unsigned stride = (unsigned)src.step;
    svint32_t sx = nearest ? X : svasr_n_s32_x(pg, X, 5);
    svint32_t sy = nearest ? Y : svasr_n_s32_x(pg, Y, 5);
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
        gatherNearest<cn>(src, dst, count, pg, valid, sx, sy, stride, color, pack);
        return;
    }
    svuint32_t u = svand_n_u32_x(pg, svreinterpret_u32_s32(X), 31);
    svuint32_t v = svand_n_u32_x(pg, svreinterpret_u32_s32(Y), 31);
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
                storePixels<cn>(dst, count, pg, svdup_u32(color), pack);
            else
                constantEdge<cn>(src, dst, X, Y, count, border);
            return;
        }
        // Replicate each axis separately. A weight of 32 selects the last pixel.
        u = svsel_u32(svcmplt_n_s32(pg, sx, 0), svdup_u32(0), u);
        v = svsel_u32(svcmplt_n_s32(pg, sy, 0), svdup_u32(0), v);
        u = svsel_u32(svcmpge_n_s32(pg, sx, src.cols-1), svdup_u32(32), u);
        v = svsel_u32(svcmpge_n_s32(pg, sy, src.rows-1), svdup_u32(32), v);
        sx = svmin_n_s32_x(pg, svmax_n_s32_x(pg, sx, 0), src.cols-2);
        sy = svmin_n_s32_x(pg, svmax_n_s32_x(pg, sy, 0), src.rows-2);
    }
    gatherLinear<cn>(src, dst, count, pg, sx, sy, stride, u, v, pack);
}

// Two double-precision vectors produce one vector of signed coordinates.
// FRINTN and saturating FCVTZS match the NEON clamp and round-to-even.
template<bool nearest>
static inline svint32x2_t project(svbool_t pg, svfloat64_t x, const double* M,
                                  double X0, double Y0, double W0)
{
    const svfloat64_t w = svmla_n_f64_x(pg, svdup_f64(W0), x, M[6]);
    const svfloat64_t scale = svdiv_f64_z(svcmpne_n_f64(pg, w, 0.), svdup_f64(nearest ? 1. : 32.), w);
    const svfloat64_t u = svmul_f64_x(pg, svmla_n_f64_x(pg, svdup_f64(X0), x, M[0]), scale);
    const svfloat64_t v = svmul_f64_x(pg, svmla_n_f64_x(pg, svdup_f64(Y0), x, M[3]), scale);
    return svcreate2_s32(svcvt_s32_f64_x(pg, svrintn_f64_x(pg, u)),
                         svcvt_s32_f64_x(pg, svrintn_f64_x(pg, v)));
}

template<int cn, bool nearest>
static void perspectiveRows(const Mat& src, const Mat& dst, const Range& range,
                            const double* M, int borderType, const Scalar& fill)
{
    const int lanes = (int)svcntw();
    const svuint8_t pack = pixelPack<cn>();
    uchar border[4] = {};
    const unsigned color = borderColor<cn>(fill, border);
    // Keep the original block origins and HAL rounding, including W == 0.
    const int block = 64;
    const int half = (int)svcntd();
    // Visit neighbouring rows while the projected source tile is hot.
    for (int y0 = range.start; y0 < range.end; )
    {
        const int yend = y0 + std::min(16, range.end - y0);
        for (int x = 0; x < dst.cols; )
        {
            const int width = std::min(block, dst.cols - x);
            for (int y = y0; y < yend; ++y)
            {
                uchar* row = dst.data + (size_t)y * dst.step;
                const double X0 = M[0]*x + M[1]*y + M[2];
                const double Y0 = M[3]*x + M[4]*y + M[5];
                const double W0 = M[6]*x + M[7]*y + M[8];
                for (int j = 0; j < width; j += lanes)
                {
                    const int count = std::min(lanes, width - j);
                    const svbool_t pg = svwhilelt_b32_s32(j, width);
                    const svbool_t lo = svwhilelt_b64_s32(j, width);
                    const svbool_t hi = svwhilelt_b64_s32(j + half, width);
                    const svfloat64_t x1 = svcvt_f64_s64_x(lo, svindex_s64(j, 1));
                    const svfloat64_t x2 = svadd_n_f64_x(hi, x1, half);
                    const svint32x2_t a = project<nearest>(lo, x1, M, X0, Y0, W0);
                    const svint32x2_t b = project<nearest>(hi, x2, M, X0, Y0, W0);
                    const svint32_t X = svuzp1_s32(svget2_s32(a, 0), svget2_s32(b, 0));
                    const svint32_t Y = svuzp1_s32(svget2_s32(a, 1), svget2_s32(b, 1));
                    sample8u<cn, nearest>(src, row + (size_t)(x+j)*cn, count, pg, X, Y, borderType, border, color, pack);
                }
            }
            x += width;
        }
        y0 = yend;
    }
}
} // namespace

void warpPerspective8u(const Mat& src, Mat& dst, const double* M,
                       int interpolation, int borderType, const double* borderValue)
{
    typedef void (*Kernel)(const Mat&, const Mat&, const Range&, const double*, int, const Scalar&);
    static const Kernel kernels[2][4] = {
        { perspectiveRows<1, false>, perspectiveRows<2, false>, perspectiveRows<3, false>, perspectiveRows<4, false> },
        { perspectiveRows<1, true>,  perspectiveRows<2, true>,  perspectiveRows<3, true>,  perspectiveRows<4, true> }
    };
    const Kernel kernel = kernels[interpolation == INTER_NEAREST][src.channels()-1];
    const Scalar fill(borderValue[0], borderValue[1], borderValue[2], borderValue[3]);
    parallel_for_(Range(0, dst.rows), [&](const Range& range) {
        kernel(src, dst, range, M, borderType, fill);
    }, dst.total() / (double)(1 << 16));
}
#endif
#endif

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace cv
