// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "perf_precomp.hpp"

namespace opencv_test { namespace {

typedef TestBaseWithParam<tuple<MatType, Size> > WarpAffine8u;

PERF_TEST_P(WarpAffine8u, rotate15,
            testing::Combine(testing::Values(CV_8UC1, CV_8UC2, CV_8UC3, CV_8UC4),
                             testing::Values(Size(1920, 1080), Size(2560, 1440))))
{
    const Size size = get<1>(GetParam());
    Mat src(size, get<0>(GetParam())), dst(size, src.type());
    const Mat matrix = getRotationMatrix2D(Point2f(size.width * 0.5f, size.height * 0.5f), 15, 1);
    declare.in(src, WARMUP_RNG);
    TEST_CYCLE() cv::warpAffine(src, dst, matrix, size, INTER_LINEAR);
    SANITY_CHECK_NOTHING();
}

// The original WarpAffine perf matrix covers C1 and C4 for nearest.
PERF_TEST_P(WarpAffine8u, nearest15,
            testing::Combine(testing::Values(CV_8UC2, CV_8UC3),
                             testing::Values(Size(1920, 1080), Size(2560, 1440))))
{
    const Size size = get<1>(GetParam());
    Mat src(size, get<0>(GetParam())), dst(size, src.type());
    const Mat matrix = getRotationMatrix2D(Point2f(size.width * 0.5f, size.height * 0.5f), 15, 1);
    declare.in(src, WARMUP_RNG);
    TEST_CYCLE() cv::warpAffine(src, dst, matrix, size, INTER_NEAREST);
    SANITY_CHECK_NOTHING();
}

}} // namespace
