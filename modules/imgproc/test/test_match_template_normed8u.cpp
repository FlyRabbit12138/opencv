// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

TEST(Imgproc_MatchTemplate, ccoeffNormed8uChannels)
{
    RNG rng(3288);
    for (int cn = 1; cn <= 4; ++cn)
    {
        const int type = CV_8UC(cn);
        Mat parent(613, 801, type);
        rng.fill(parent, RNG::UNIFORM, 0, 256);
        Mat img = parent(Rect(3, 2, 785, 601));
        Mat templ = img(Rect(303, 217, 64, 64));
        Mat resultParent(545, 747, CV_32F, Scalar(-3));
        Mat result = resultParent(Rect(5, 1, 722, 538));
        cv::matchTemplate(img, templ, result, TM_CCOEFF_NORMED);
        const Mat ref = result.clone();
        EXPECT_EQ(-3.f, resultParent.at<float>(1, 727));
        EXPECT_EQ(-3.f, resultParent.at<float>(538, 4));
        EXPECT_TRUE(checkRange(result, true, 0, -1.00001, 1.00001));
        Point best;
        minMaxLoc(result, 0, 0, 0, &best);
        EXPECT_EQ(Point(303, 217), best);
        EXPECT_NEAR(1., result.at<float>(best), 2e-5);
        for (Point pt : {Point(0, 0), Point(296, 297), Point(721, 537)})
        {
            Mat window = img(Rect(pt, templ.size()));
            Scalar a = mean(window), b = mean(templ);
            double ab = 0, aa = 0, bb = 0;
            for (int y = 0; y < templ.rows; ++y)
                for (int x = 0; x < templ.cols*cn; ++x)
                {
                    double u = window.ptr<uchar>(y)[x] - a[x%cn];
                    double v = templ.ptr<uchar>(y)[x] - b[x%cn];
                    ab += u*v;
                    aa += u*u;
                    bb += v*v;
                }
            EXPECT_NEAR(ab/std::sqrt(aa*bb), result.at<float>(pt), 2e-5);
        }
        matchTemplate(templ, img, result, TM_CCOEFF_NORMED);
        EXPECT_EQ(0., cv::norm(ref, result, NORM_INF));
        Mat flat(templ.size(), type, Scalar(37, 80, 0, 255));
        matchTemplate(img, flat, result, TM_CCOEFF_NORMED);
        EXPECT_EQ(1., mean(result)[0]);
        Mat uniform(img.size(), type, Scalar::all(255));
        matchTemplate(uniform, templ, result, TM_CCOEFF_NORMED);
        EXPECT_EQ(0., cv::norm(result, NORM_INF));
    }
}

}} // namespace
