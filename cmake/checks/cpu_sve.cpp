// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#if !defined(__AARCH64EL__) || !defined(__ARM_FEATURE_SVE)
#error "Little-endian AArch64 SVE is required"
#endif

#include <arm_sve.h>

// Compile only: the build host need not have SVE.
static inline void accumulate(svfloat32_t& sum, svuint8_t pixels, const float* lut)
{
    svuint32_t index = svdot_u32(svdup_u32(0), pixels, svdup_u8(1));
    sum = svadd_f32_x(svptrue_b32(), sum, svld1_gather_u32index_f32(svptrue_b32(), lut, index));
}

int main()
{
    float lut[1] = { 0.f };
    svfloat32_t sum = svdup_f32(0.f);
    accumulate(sum, svdup_u8(0), lut);
    return (int)svlastb_f32(svptrue_b32(), sum);
}
