// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

namespace cv {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

void remapLinear8u(const Mat& src, Mat& dst, const Mat& map1, const Mat& map2,
                   int borderType, const Scalar& fill);

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY
#if CV_SVE
namespace {

#include "warp_8u_sve.hpp"
#include "warp_sample_8u_sve.hpp"

static inline svint32_t quantizeMap(svbool_t pg, svfloat32_t f)
{
    return svcvt_s32_f32_x(pg, svrintn_f32_x(pg, svmul_n_f32_x(pg, f, INTER_TAB_SIZE)));
}

template<int cn>
static void remapRows(const Mat& src, const Mat& dst, const Range& range,
                      const Mat& map1, const Mat& map2, int borderType, const Scalar& fill)
{
    const int lanes = (int)svcntw();
    const svuint8_t pack = pixelPack<cn>();
    uchar border[4] = {};
    const unsigned color = borderColor<cn>(fill, border);
    // Match the split between v_round and cvRound in RemapInvoker, including
    // non-finite and out-of-range coordinates at the end of each block.
    const int block = std::min((1 << 14) / std::min(128, dst.rows), dst.cols);
    for (int y = range.start; y < range.end; ++y)
    {
        const float* mx = map1.ptr<float>(y);
        const float* my = map2.empty() ? 0 : map2.ptr<float>(y);
        uchar* row = dst.data + (size_t)y * dst.step;
        for (int x = 0; x < dst.cols; x += block)
        {
            const int end = std::min(x + block, dst.cols);
            const int vecEnd = end - (end - x) % 8;
            for (int j = x; j < vecEnd; j += lanes)
            {
                const svbool_t pg = svwhilelt_b32_s32(j, vecEnd);
                svfloat32_t fx, fy;
                if (my)
                {
                    fx = svld1_f32(pg, mx + j);
                    fy = svld1_f32(pg, my + j);
                }
                else
                {
                    const svfloat32x2_t xy = svld2_f32(pg, mx + 2*j);
                    fx = svget2_f32(xy, 0);
                    fy = svget2_f32(xy, 1);
                }
                sample8u<cn, false>(src, row + j*cn, std::min(lanes, vecEnd - j), pg,
                                    quantizeMap(pg, fx), quantizeMap(pg, fy), borderType, border, color, pack);
            }
            for (int j = vecEnd; j < end; j += lanes)
            {
                int xs[8], ys[8];
                const int count = std::min(lanes, end - j);
                for (int k = 0; k < count; ++k)
                {
                    const int i = j + k;
                    xs[k] = cvRound((my ? mx[i] : mx[2*i]) * INTER_TAB_SIZE);
                    ys[k] = cvRound((my ? my[i] : mx[2*i+1]) * INTER_TAB_SIZE);
                }
                const svbool_t pg = svwhilelt_b32_s32(0, count);
                sample8u<cn, false>(src, row + j*cn, count, pg, svld1_s32(pg, xs), svld1_s32(pg, ys),
                                    borderType, border, color, pack);
            }
        }
    }
}
} // namespace

void remapLinear8u(const Mat& src, Mat& dst, const Mat& map1, const Mat& map2,
                   int borderType, const Scalar& fill)
{
    typedef void (*Kernel)(const Mat&, const Mat&, const Range&, const Mat&, const Mat&, int, const Scalar&);
    static const Kernel kernels[] = {remapRows<1>, remapRows<2>, remapRows<3>, remapRows<4>};
    const Kernel kernel = kernels[src.channels()-1];
    parallel_for_(Range(0, dst.rows), [&](const Range& range) {
        kernel(src, dst, range, map1, map2, borderType, fill);
    }, dst.total() / (double)(1 << 16));
}
#endif
#endif

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace cv
