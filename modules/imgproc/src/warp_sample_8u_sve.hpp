// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Included in the SVE implementation namespace after warp_8u_sve.hpp.
#ifndef OPENCV_IMGPROC_WARP_SAMPLE_8U_SVE_HPP
#define OPENCV_IMGPROC_WARP_SAMPLE_8U_SVE_HPP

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

#endif
