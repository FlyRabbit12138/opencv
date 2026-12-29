// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

namespace cv {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

bool correlate360(const Mat& src, int channel, Mat& img, const Mat& spectrum, Mat& dst);
void normalizeMatch8u(const Mat& img, const Mat& templ, Mat& result);

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY
#if CV_SVE
namespace {

#include "templmatch_fft_sve.hpp"

// Unsigned prefix arithmetic is modulo 2^64. Only unpack after subtracting
// the two endpoints: each final window sum and square sum fits in 32 bits.
static inline uint64_t moments8u(unsigned value)
{
    return value + ((uint64_t)(value * value) << 32);
}

// Update four consecutive columns and consume their horizontal window
// differences immediately, so the prefix scan overlaps the FP64 operations.
static void normalizeGrayRow(uint64_t* columns, uint64_t* prefix, const uchar* in,
                             const uchar* out, int width, int span, float* row,
                             double mean, double norm, double invArea)
{
    const svuint64_t shift1 = svindex_u64((uint64_t)-1,1);
    const svuint64_t shift2 = svindex_u64((uint64_t)-2,1);
    for (int i=0; i<span-1; ++i)
    {
        columns[i] += moments8u(in[i]) - moments8u(out[i]);
        prefix[i+1] = prefix[i] + columns[i];
    }
    svuint64_t carry = svdup_u64(prefix[span-1]);
    for (int i=span-1; i<width; i+=4)
    {
        const svbool_t pg = svwhilelt_b64_s32(i,width);
        const int x = i-span+1;
        svuint64_t u = svld1ub_u64(pg,in+i), v = svld1ub_u64(pg,out+i);
        svuint64_t diff = svsub_u64_x(pg,u,v);
        svuint64_t high = svlsl_n_u64_x(pg,svadd_u64_x(pg,u,v),32);
        svuint64_t a = svadd_u64_x(pg,svld1_u64(pg,columns+i),diff);
        a = svmla_u64_x(pg,a,diff,high);
        svst1_u64(pg,columns+i,a);
        a = svadd_u64_x(pg,a,svtbl_u64(a,shift1));
        a = svadd_u64_x(pg,a,svtbl_u64(a,shift2));
        a = svadd_u64_x(pg,a,carry);
        svst1_u64(pg,prefix+i+1,a);
        carry = svdup_lane_u64(a,3);
        diff = svsub_u64_x(pg,a,svld1_u64(pg,prefix+x));
        svfloat64_t num = svcvt_f64_f32_x(pg,svreinterpret_f32_u64(svld1uw_u64(pg,(const uint32_t*)(row+x))));
        svfloat64_t sum = svcvt_f64_u64_x(pg,svand_n_u64_x(pg,diff,UINT_MAX));
        svfloat64_t sq = svcvt_f64_u64_x(pg,svlsr_n_u64_x(pg,diff,32));
        num = svmls_n_f64_x(pg,num,sum,mean);
        svfloat64_t mean2 = svmul_f64_x(pg,sum,sum);
        svfloat64_t variance = svsub_f64_x(pg,sq,svmul_n_f64_x(pg,mean2,invArea));
        svfloat64_t eps = svmin_n_f64_x(pg,svmul_n_f64_x(pg,sq,10*FLT_EPSILON),0.5);
        svbool_t valid = svcmpgt_f64(pg,variance,eps);
        svfloat64_t denom = svmul_n_f64_x(pg,svsqrt_f64_z(valid,variance),norm);
        svfloat64_t mag = svabs_f64_x(pg,num);
        svbool_t divide = svcmplt_f64(pg,mag,denom);
        svfloat64_t value = svdiv_f64_z(divide,num,denom);
        if (svptest_any(pg,svcmpge_f64(pg,mag,denom)))
        {
            svfloat64_t sign = svsel_f64(svcmpgt_n_f64(pg,num,0),svdup_f64(1),svdup_f64(-1));
            svfloat64_t limit = svsel_f64(svcmplt_f64(pg,mag,svmul_n_f64_x(pg,denom,1.125)),sign,svdup_f64(0));
            value = svsel_f64(divide,value,limit);
        }
        svst1w_u64(pg,(uint32_t*)(row+x),svreinterpret_u64_f32(svcvt_f32_f64_x(pg,value)));
    }
}

template<int cn>
static void normalizeRows(const Mat& img, const Mat& templ, Mat& result, const Range& range,
                          const Scalar& mean, double norm, double invArea)
{
    const int width = img.cols * cn, span = templ.cols * cn;
    AutoBuffer<uint64_t> buffer((size_t)width * 2 + cn);
    uint64_t* columns = buffer.data();
    uint64_t* prefix = columns + width;
    std::fill(columns, prefix + cn, (uint64_t)0);
    for (int y = range.start; y < range.start + templ.rows - 1; ++y)
    {
        const uchar* src = img.ptr(y);
        for (int i = 0; i < width; ++i)
            columns[i] += moments8u(src[i]);
    }

    const svuint64_t indices = svindex_u64(0, cn);
    for (int y = range.start; y < range.end; ++y)
    {
        const uchar* in = img.ptr(y + templ.rows - 1);
        const uchar* out = y == range.start ? 0 : img.ptr(y - 1);
        if (cn == 1 && out && svcntd() == 4 && span >= 4 && width < INT_MAX - 4 && width/2 >= span)
        {
            normalizeGrayRow(columns, prefix, in, out, width, span, result.ptr<float>(y), mean[0], norm, invArea);
            continue;
        }
        uint64_t running[cn] = {};
        for (int i = 0; i < width; i += cn)
        {
            for (int k = 0; k < cn; ++k)
            {
                columns[i+k] += moments8u(in[i+k]);
                if (out)
                    columns[i+k] -= moments8u(out[i+k]);
                running[k] += columns[i+k];
                prefix[i+cn+k] = running[k];
            }
        }

        float* row = result.ptr<float>(y);
        for (int x = 0; x < result.cols; x += (int)svcntd())
        {
            const svbool_t pg = svwhilelt_b64_s32(x, result.cols);
            svfloat64_t num = svcvt_f64_f32_x(pg, svreinterpret_f32_u64(svld1uw_u64(pg, (const uint32_t*)(row+x))));
            svfloat64_t mean2 = svdup_f64(0), sq = svdup_f64(0);
            for (int k = 0; k < cn; ++k)
            {
                const uint64_t* p = prefix + x*cn + k;
                svuint64_t lo = cn == 1 ? svld1_u64(pg, p) : svld1_gather_u64index_u64(pg, p, indices);
                svuint64_t hi = cn == 1 ? svld1_u64(pg, p+span) : svld1_gather_u64index_u64(pg, p+span, indices);
                svuint64_t diff = svsub_u64_x(pg, hi, lo);
                svfloat64_t sum = svcvt_f64_u64_x(pg, svand_n_u64_x(pg, diff, UINT_MAX));
                sq = svadd_f64_x(pg, sq, svcvt_f64_u64_x(pg, svlsr_n_u64_x(pg, diff, 32)));
                mean2 = svmla_f64_x(pg, mean2, sum, sum);
                num = svmls_n_f64_x(pg, num, sum, mean[k]);
            }
            // Preserve common_matchTemplate's zero-variance and saturation rules.
            // Round the mean term before subtraction, as in the scalar loop.
            svfloat64_t variance = svsub_f64_x(pg, sq, svmul_n_f64_x(pg, mean2, invArea));
            svfloat64_t eps = svmin_n_f64_x(pg, svmul_n_f64_x(pg, sq, 10*FLT_EPSILON), 0.5);
            svbool_t valid = svcmpgt_f64(pg, variance, eps);
            svfloat64_t denom = svmul_n_f64_z(valid, svsqrt_f64_z(valid, variance), norm);
            svfloat64_t mag = svabs_f64_x(pg, num);
            svbool_t divide = svcmplt_f64(pg, mag, denom);
            svfloat64_t sign = svsel_f64(svcmpgt_n_f64(pg, num, 0), svdup_f64(1), svdup_f64(-1));
            svfloat64_t limit = svsel_f64(svcmplt_f64(pg, mag, svmul_n_f64_x(pg, denom, 1.125)),
                                          sign, svdup_f64(0));
            svfloat64_t value = svsel_f64(divide, svdiv_f64_z(divide, num, denom), limit);
            svst1w_u64(pg, (uint32_t*)(row+x), svreinterpret_u64_f32(svcvt_f32_f64_x(pg, value)));
        }
    }
}
} // namespace

bool correlate360(const Mat& src, int channel, Mat& img, const Mat& spectrum, Mat& dst)
{
    if (svcntw() != 8)
        return false;
    static const batch360::Plan plan;
    static const bool compatible = batch360::compatible(plan);
    if (!compatible)
        return false;

    AutoBuffer<batch360::Pair> work(720);
    batch360::correlate(img, spectrum, plan, work.data(), src, channel, dst);
    return true;
}

void normalizeMatch8u(const Mat& img, const Mat& templ, Mat& result)
{
    Scalar mean, sd;
    meanStdDev(templ, mean, sd);
    double norm2 = sd[0]*sd[0] + sd[1]*sd[1] + sd[2]*sd[2] + sd[3]*sd[3];
    if (norm2 < DBL_EPSILON)
    {
        result = Scalar::all(1);
        return;
    }
    const double invArea = 1. / ((double)templ.rows * templ.cols);
    const double norm = std::sqrt(norm2) / std::sqrt(invArea);
    typedef void (*Kernel)(const Mat&, const Mat&, Mat&, const Range&, const Scalar&, double, double);
    static const Kernel kernels[] = {normalizeRows<1>, normalizeRows<2>, normalizeRows<3>, normalizeRows<4>};
    Kernel kernel = kernels[img.channels()-1];
    const int stripes = std::min(getNumThreads(), std::min(result.rows / templ.rows, (int)(result.total() >> 16)));
    auto process = [&](const Range& range) { kernel(img, templ, result, range, mean, norm, invArea); };
    if (stripes > 1)
        parallel_for_(Range(0, result.rows), process, stripes);
    else
        process(Range(0, result.rows));
}
#endif
#endif

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace cv
