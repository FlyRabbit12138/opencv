// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "test_precomp.hpp"
#include "opencv2/imgproc/hal/hal.hpp"

namespace opencv_test { namespace {

TEST(Imgproc_WarpPerspective8u, paddedRowsAndHorizon)
{
    RNG rng(37421);
    const Size size(263, 139);
    const Matx33d matrices[] = {
        Matx33d(31./32, 7./32, -15.5, -5./32, 33./32, 11.25, 1./1024, -1./512, 1.),
        Matx33d(1., 0., -63.5, 0., 1., -70., 1./64, 0., -1.),
        Matx33d(.5, 0., .5, 0., .5, 1./64, 0., 0., 1.)
    };
    const Scalar fill(33, 96, 177, 245);
    for (const Matx33d& m : matrices)
    for (int mode = 0; mode < 2; ++mode)
    {
        const int interp = mode ? INTER_LINEAR : INTER_NEAREST;
        Mat_<Vec2s> xy(size);
        Mat1w alpha(size);
        for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x)
        {
            const Vec3d p = m * Vec3d(x, y, 1);
            const double scale = p[2] ? (mode ? 32. : 1.) / p[2] : 0.;
            const int u = cvRound(p[0] * scale), v = cvRound(p[1] * scale);
            xy(y, x) = mode ? Vec2s((short)(u >> 5), (short)(v >> 5)) : Vec2s((short)u, (short)v);
            alpha(y, x) = (ushort)((v & 31)*32 + (u & 31));
        }
        for (int cn = 1; cn <= 4; ++cn)
        {
            Mat backing(145, 277, CV_8UC(cn));
            rng.fill(backing, RNG::UNIFORM, 0, 256);
            Mat src = backing(Rect(1, 2, size.width, size.height));
            for (int i = 0; i < 2; ++i)
            {
                const int border = i ? BORDER_REPLICATE : BORDER_CONSTANT;
                Mat reference;
                cv::remap(src, reference, xy, mode ? Mat(alpha) : Mat(), interp, border, fill);
                Mat parent(145, 277, src.type(), Scalar::all(17));
                Mat expected = parent.clone();
                Rect roi(3, 1, size.width, size.height);
                reference.copyTo(expected(roi));
                Mat dst = parent(roi);
                cv::warpPerspective(src, dst, m, size, interp | WARP_INVERSE_MAP, border, fill);
                EXPECT_EQ(0, cv::norm(parent, expected, NORM_INF)) << cn << " " << border << " " << mode;
                Mat inplace = src.clone();
                cv::warpPerspective(inplace, inplace, m, size, interp | WARP_INVERSE_MAP, border, fill);
                EXPECT_EQ(0, cv::norm(inplace, reference, NORM_INF)) << cn << " " << border;
            }
        }
    }
}

TEST(Imgproc_WarpPerspective8u, reciprocalOverflow)
{
    // Include a scalar tail and a zero numerator in the last block.
    const Size size(73, 32);
    Mat src(size, CV_8UC3);
    RNG rng(893);
    rng.fill(src, RNG::UNIFORM, 0, 256);
    const Matx33d m(1., 0., -64., 0., 1., -9., 0., 0., 1.e-310);
    Mat_<Vec2s> xy(size);
    Mat1w alpha(size);
    for (int y = 0; y < size.height; ++y)
    for (int x = 0; x < size.width; x += 64)
    {
        cv::hal::warpPerspectiveBlockline(m.val, (short*)xy.ptr(y) + 2*x, (short*)alpha.ptr(y) + x,
                                          x - 64., y - 9., m(2, 2), std::min(64, size.width - x));
    }
    Mat expected, dst;
    cv::remap(src, expected, xy, alpha, INTER_LINEAR, BORDER_REPLICATE);
    cv::warpPerspective(src, dst, m, size, INTER_LINEAR | WARP_INVERSE_MAP, BORDER_REPLICATE);
    EXPECT_EQ(0, cv::norm(dst, expected, NORM_INF));
}

}} // namespace
