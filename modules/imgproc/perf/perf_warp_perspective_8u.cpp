// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "perf_precomp.hpp"

namespace opencv_test { namespace {

typedef TestBaseWithParam<tuple<MatType, Size, int> > WarpPerspective8u;

PERF_TEST_P(WarpPerspective8u, projective,
            testing::Combine(testing::Values(CV_8UC1, CV_8UC2, CV_8UC3, CV_8UC4),
                             testing::Values(Size(1920, 1080), Size(2560, 1440)),
                             testing::Values((int)INTER_LINEAR, (int)INTER_NEAREST)))
{
    const Size size = get<1>(GetParam());
    Mat src(size, get<0>(GetParam())), dst(size, src.type());
    const Matx33d m(.91, .05, -12., -.025, .96, 31., .000031, -.000019, 1.);
    declare.in(src, WARMUP_RNG);
    TEST_CYCLE() cv::warpPerspective(src, dst, m, size, get<2>(GetParam()) | WARP_INVERSE_MAP);
    SANITY_CHECK_NOTHING();
}

}} // namespace
