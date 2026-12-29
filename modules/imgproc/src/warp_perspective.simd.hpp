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
#include "warp_sample_8u_sve.hpp"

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
