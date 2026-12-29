// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

TEST(Imgproc_Remap8u, floatMapsWithPadding)
{
    const Size size(269, 137);
    Mat1f mx0(size.height + 3, size.width + 9), my0(size.height + 5, size.width + 17);
    Mat1f mx = mx0(Rect(1, 2, size.width, size.height));
    Mat1f my = my0(Rect(3, 1, size.width, size.height));
    Mat_<Vec2f> paired(size);
    Mat_<Vec2s> xy(size);
    Mat1w alpha(size);
    for (int y = 0; y < size.height; ++y)
    {
        for (int x = 0; x < size.width; ++x)
        {
            // Exercise every 1/32 phase and ties on both sides of zero.
            const float u = (x - 6) + (x % 64) / 64.f;
            const float v = (y - 2) + (y % 64) / 64.f;
            mx(y, x) = u;
            my(y, x) = v;
            paired(y, x) = Vec2f(u, v);
            const int X = cvRound(u * 32), Y = cvRound(v * 32);
            xy(y, x) = Vec2s((short)(X >> 5), (short)(Y >> 5));
            alpha(y, x) = (ushort)((Y & 31)*32 + (X & 31));
        }
    }
    RNG rng(1724);
    const Scalar fill(-1., 76.5, 180., 301.);
    const int channels[] = { 1, 2, 3, 4, 5, 8 };
    for (int cn : channels)
    {
        Mat src0(size.height + 8, size.width + 9, CV_8UC(cn));
        rng.fill(src0.reshape(1), RNG::UNIFORM, 0, 256);
        Mat src = src0(Rect(1, 2, size.width, size.height));
        for (int mode = 0; mode < 2; ++mode)
        {
            const int border = mode ? BORDER_CONSTANT : BORDER_REPLICATE;
            Mat ref;
            cv::remap(src, ref, xy, alpha, INTER_LINEAR, border, fill);
            Mat parent(size.height + 5, size.width + 7, src.type());
            rng.fill(parent.reshape(1), RNG::UNIFORM, 0, 256);
            Mat expected = parent.clone();
            Rect roi(3, 2, size.width, size.height);
            ref.copyTo(expected(roi));
            Mat dst = parent(roi);
            cv::remap(src, dst, mx, my, INTER_LINEAR, border, fill);
            EXPECT_EQ(0, cv::norm(parent, expected, NORM_INF)) << cn << " " << border;
            Mat inplace = src.clone();
            cv::remap(inplace, inplace, paired, noArray(), INTER_LINEAR, border, fill);
            EXPECT_EQ(0, cv::norm(inplace, ref, NORM_INF)) << cn << " " << border;
        }
    }
}

}} // namespace
