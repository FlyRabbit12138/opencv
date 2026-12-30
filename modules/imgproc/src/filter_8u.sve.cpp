// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "precomp.hpp"
#include "filter.hpp"

namespace cv {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

static inline svfloat32_t loadPixels8u(svbool_t pg, const uchar* p)
{
    return svcvt_f32_u32_x(pg, svld1ub_u32(pg, p));
}

static inline void storePixels8u(svbool_t pg, uchar* p, svfloat32_t sum)
{
    // Match the AArch64 nearest-even v_round and saturating packs.
    svint32_t v = svcvt_s32_f32_x(pg, svrintn_f32_x(pg, sum));
    v = svmax_n_s32_x(pg, v, 0);
    v = svmin_n_s32_x(pg, v, 255);
    svst1b_u32(pg, p, svreinterpret_u32_s32(v));
}

int filterRow8u(const uchar** src, uchar* dst, int width, const float* coeffs, int nz, float delta)
{
    const svbool_t pg = svptrue_b32();
    const int lanes = (int)svcntw();
    // At 128 bits, the existing NEON widening and packing path is faster.
    if (lanes < 8)
        return 0;

    int i = 0;
    // Unroll across independent output samples, never across the reduction.
    // Four vectors cover a multiple of 16 bytes, preserving the original tail.
    for (; i <= width - 4 * lanes; i += 4 * lanes)
    {
        svfloat32_t s0 = svdup_n_f32(delta), s1 = s0, s2 = s0, s3 = s0;
        for (int k = 0; k < nz; ++k)
        {
            const uchar* p = src[k] + i;
            const svfloat32_t f = svdup_n_f32(coeffs[k]);
            s0 = svmla_f32_x(pg, s0, loadPixels8u(pg, p), f);
            s1 = svmla_f32_x(pg, s1, loadPixels8u(pg, p + lanes), f);
            s2 = svmla_f32_x(pg, s2, loadPixels8u(pg, p + 2 * lanes), f);
            s3 = svmla_f32_x(pg, s3, loadPixels8u(pg, p + 3 * lanes), f);
        }
        storePixels8u(pg, dst + i, s0);
        storePixels8u(pg, dst + i + lanes, s1);
        storePixels8u(pg, dst + i + 2 * lanes, s2);
        storePixels8u(pg, dst + i + 3 * lanes, s3);
    }
    return i;
}

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace cv
