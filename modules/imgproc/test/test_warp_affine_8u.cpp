// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "test_precomp.hpp"

namespace opencv_test { namespace {

TEST(Imgproc_WarpAffineLinear8u, paddedRowsAndBorders)
{
    RNG rng(37421);
    const Size size(263, 139);
    const Matx23d m(31./32, 7./32, -15.5, -5./32, 33./32, 11.25);
    Mat1f mx(size), my(size);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x)
        {
            mx(y, x) = (float)(m(0, 0)*x + m(0, 1)*y + m(0, 2));
            my(y, x) = (float)(m(1, 0)*x + m(1, 1)*y + m(1, 2));
        }
    const Scalar fill(33, 96, 177, 245);
    for (int cn = 1; cn <= 4; ++cn)
    {
        Mat backing(145, 277, CV_8UC(cn));
        rng.fill(backing, RNG::UNIFORM, 0, 256);
        Mat src = backing(Rect(1, 2, size.width, size.height));
        for (int i = 0; i < 2; ++i)
        {
            const int border = i ? BORDER_REPLICATE : BORDER_CONSTANT;
            Mat reference;
            cv::remap(src, reference, mx, my, INTER_LINEAR, border, fill);
            Mat parent(145, 277, src.type(), Scalar::all(17));
            Mat expected = parent.clone();
            Rect roi(3, 1, size.width, size.height);
            reference.copyTo(expected(roi));
            Mat dst = parent(roi);
            cv::warpAffine(src, dst, m, size, INTER_LINEAR | WARP_INVERSE_MAP, border, fill);
            EXPECT_EQ(0, cv::norm(parent, expected, NORM_INF)) << cn << " " << border;
            Mat inplace = src.clone();
            cv::warpAffine(inplace, inplace, m, size, INTER_LINEAR | WARP_INVERSE_MAP, border, fill);
            EXPECT_EQ(0, cv::norm(inplace, reference, NORM_INF)) << cn << " " << border;
        }
    }
}

TEST(Imgproc_WarpAffine8u, nearestHalfPixel)
{
    RNG rng(817);
    const Matx23d m(1, 0, -1.5, 0, 1, 0.5);
    const Scalar fill(17, 34, 51, 68);
    for (int cn = 1; cn <= 4; ++cn)
    {
        Mat src(13, 129, CV_8UC(cn)), dst;
        rng.fill(src, RNG::UNIFORM, 0, 256);
        for (int i = 0; i < 2; ++i)
        {
            const int border = i ? BORDER_REPLICATE : BORDER_CONSTANT;
            cv::warpAffine(src, dst, m, src.size(), INTER_NEAREST | WARP_INVERSE_MAP, border, fill);
            for (int y = 0; y < dst.rows; ++y)
                for (int x = 0; x < dst.cols; ++x)
                    for (int c = 0; c < cn; ++c)
                    {
                        const int expected = !i && (x == 0 || y == src.rows - 1) ? (int)fill[c] :
                            src.ptr(std::min(src.rows-1, y+1))[std::max(0, x-1)*cn+c];
                        ASSERT_EQ(expected, dst.ptr(y)[x*cn+c]);
                    }
        }
    }
}

TEST(Imgproc_WarpAffineLinear8u, allFractions)
{
    RNG rng(734);
    const Matx23d m(1./32, 0, 1, 0, 1./32, 1);
    const Size size(257, 128);
    for (int cn = 1; cn <= 4; ++cn)
    {
        Mat src(6, 11, CV_8UC(cn)), dst;
        rng.fill(src, RNG::UNIFORM, 0, 256);
        cv::warpAffine(src, dst, m, size, INTER_LINEAR | WARP_INVERSE_MAP);
        for (int y = 0; y < size.height; ++y)
            for (int x = 0; x < size.width; ++x)
            {
                const int u = x % 32, v = y % 32;
                const uchar* a = src.ptr(1 + y / 32) + (1 + x / 32) * cn;
                const uchar* b = a + src.step;
                for (int c = 0; c < cn; ++c)
                {
                    const int upper = a[c] * (32 - u) + a[c + cn] * u;
                    const int lower = b[c] * (32 - u) + b[c + cn] * u;
                    ASSERT_EQ((upper * (32 - v) + lower * v + 512) >> 10, dst.ptr(y)[x*cn+c]);
                }
            }
    }
}

}} // namespace
