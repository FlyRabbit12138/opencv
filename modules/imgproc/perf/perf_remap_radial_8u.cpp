// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"

namespace opencv_test { namespace {

typedef TestBaseWithParam<tuple<MatType, Size, bool> > RemapRadial8u;

PERF_TEST_P(RemapRadial8u, linear,
            testing::Combine(testing::Values(CV_8UC1, CV_8UC2, CV_8UC3, CV_8UC4, CV_8UC(5), CV_8UC(8)),
                             testing::Values(Size(1920, 1080), Size(2560, 1440)),
                             testing::Bool()))
{
    const Size size = get<1>(GetParam());
    Mat src(size, get<0>(GetParam())), dst(size, src.type());
    const bool packed = get<2>(GetParam());
    Mat mx(size, packed ? CV_32FC2 : CV_32FC1), my;
    if (!packed)
        my.create(size, CV_32F);
    const double cx = size.width * 0.5, cy = size.height * 0.5;
    for (int y = 0; y < size.height; ++y)
    {
        for (int x = 0; x < size.width; ++x)
        {
            const double dx = x - cx, dy = y - cy;
            const double scale = 1.0 + 1.e-7 * (dx*dx + dy*dy);
            const float u = (float)(cx + dx*scale), v = (float)(cy + dy*scale);
            if (packed)
                mx.at<Vec2f>(y, x) = Vec2f(u, v);
            else
            {
                mx.at<float>(y, x) = u;
                my.at<float>(y, x) = v;
            }
        }
    }
    Mat bytes = src.reshape(1);
    declare.in(bytes, WARMUP_RNG);
    TEST_CYCLE() cv::remap(src, dst, mx, my, INTER_LINEAR);
    SANITY_CHECK_NOTHING();
}

}} // namespace
