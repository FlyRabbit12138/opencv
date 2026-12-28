// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Shared by the SVE implementations of warpAffine and warpPerspective.
#ifndef OPENCV_IMGPROC_WARP_8U_SVE_HPP
#define OPENCV_IMGPROC_WARP_8U_SVE_HPP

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
static inline void gatherNearest(const Mat& src, uchar* dst, int count, svbool_t pg, svbool_t valid,
                                 svint32_t sx, svint32_t sy, unsigned stride, unsigned color, svuint8_t pack)
{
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
        storePixels<cn>(dst, count, pg, svsel_u32(valid, px, svdup_u32(color)), pack);
}

template<int cn>
static inline void gatherLinear(const Mat& src, uchar* dst, int count, svbool_t pg, svint32_t sx, svint32_t sy,
                                unsigned stride, svuint32_t u, svuint32_t v, svuint8_t pack)
{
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
    storePixels<cn>(dst, count, pg, out, pack);
}

#endif
