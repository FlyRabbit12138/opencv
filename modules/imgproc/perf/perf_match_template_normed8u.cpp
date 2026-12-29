// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"

namespace opencv_test { namespace {

typedef TestBaseWithParam<tuple<MatType, Size> > MatchTemplateNormed8u;

PERF_TEST_P(MatchTemplateNormed8u, center64,
            testing::Combine(testing::Values(CV_8UC1, CV_8UC2, CV_8UC3, CV_8UC4),
                             testing::Values(Size(1920, 1080), Size(2560, 1440))))
{
    const Size size = get<1>(GetParam());
    Mat img(size, get<0>(GetParam()));
    RNG rng(42);
    rng.fill(img, RNG::UNIFORM, 0, 256);
    Mat templ = img(Rect(size.width/2 - 32, size.height/2 - 32, 64, 64)).clone();
    Mat result(size.height - 63, size.width - 63, CV_32F);
    TEST_CYCLE() cv::matchTemplate(img, templ, result, TM_CCOEFF_NORMED);
    SANITY_CHECK(result, 1e-5);
}

}} // namespace
