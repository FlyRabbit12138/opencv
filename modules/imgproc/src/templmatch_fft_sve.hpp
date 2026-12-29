// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Eight independent transforms per vector. The caller checks the vector length.
namespace batch360 {
typedef svfloat32_t F;
static inline F add(F a, F b) { return svadd_f32_x(svptrue_b32(), a, b); }
static inline F sub(F a, F b) { return svsub_f32_x(svptrue_b32(), a, b); }
static inline F mul(F a, float b) { return svmul_n_f32_x(svptrue_b32(), a, b); }
static inline F plus(F a, F b, float c) { return svmla_n_f32_x(svptrue_b32(), a, b, c); }
static inline F minus(F a, F b, float c) { return svmls_n_f32_x(svptrue_b32(), a, b, c); }
static inline F neg(F a) { return svneg_f32_x(svptrue_b32(), a); }
struct Lane
{
    float data[8];
    F get() const { return svld1_f32(svptrue_b32(), data); }
    void put(F a) { svst1_f32(svptrue_b32(), data, a); }
};
struct Pair
{
    Lane r, i;
    void put(F x, F y) { r.put(x); i.put(y); }
};
struct Plan
{
    Complexf w[360];
    int perm[360], order[360], inv[180];
    Plan()
    {
        const double y = std::sin(-2*CV_PI/360), x = std::sqrt(1-y*y);
        double c = 1, s = 0;
        for (int j = 0; j < 180; ++j)
        {
            w[j] = Complexf((float)c, (float)s);
            if (j) w[360-j] = Complexf((float)c, (float)-s);
            double next = c*x - s*y;
            s = c*y + s*x;
            c = next;
        }
        w[180] = Complexf(-1, 0);
        // Bit-reversed 8, followed by the digits for 5, 3, 3.
        for (int j = 0; j < 360; ++j)
        {
            perm[j] = (4*(j&1)+(j&2)+(j&4)/4)*45 + (j/8%5)*9 + (j/40%3)*3 + j/120;
            order[perm[j]] = j;
            if (!(j&1)) inv[perm[j]] = j/2;
        }
    }
};

static inline F realPart(F x, F y, Complexf w)
{
    return plus(mul(y, -w.im), x, w.re);
}
static inline F imagPart(F x, F y, Complexf w)
{
    return plus(mul(y, w.re), x, w.im);
}

static inline void radix4(Pair* p)
{
    F ar = p[0].r.get(), ai = p[0].i.get(), br = p[1].r.get(), bi = p[1].i.get();
    F cr = p[2].r.get(), ci = p[2].i.get(), dr = p[3].r.get(), di = p[3].i.get();
    p[0].put(add(add(ar,br),add(cr,dr)), add(add(ai,bi),add(ci,di)));
    p[2].put(sub(add(ar,br),add(cr,dr)), sub(add(ai,bi),add(ci,di)));
    p[1].put(add(sub(ar,br),sub(ci,di)), add(sub(ai,bi),sub(dr,cr)));
    p[3].put(sub(sub(ar,br),sub(ci,di)), sub(sub(ai,bi),sub(dr,cr)));
}

template<int H>
static inline void radix5(Pair* p, const Complexf* w, int k)
{
    F b = p[H].r.get(), bi = p[H].i.get(), c = p[2*H].r.get(), ci = p[2*H].i.get();
    F d = p[3*H].r.get(), di = p[3*H].i.get(), e = p[4*H].r.get(), ei = p[4*H].i.get();
    F br = realPart(b,bi,w[k]), cr = realPart(c,ci,w[2*k]);
    F dr = realPart(d,di,w[3*k]), er = realPart(e,ei,w[4*k]);
    bi = imagPart(b,bi,w[k]); ci = imagPart(c,ci,w[2*k]);
    di = imagPart(d,di,w[3*k]); ei = imagPart(e,ei,w[4*k]);
    F ur = add(br,er), ui = add(bi,ei), vr = add(dr,cr), vi = add(di,ci);
    F xr = sub(bi,ei), xi = sub(er,br), yr = sub(di,ci), yi = sub(cr,dr);
    F ar = p[0].r.get(), ai = p[0].i.get();
    F sr = add(ur,vr), si = add(ui,vi);
    p[0].put(add(ar,sr), add(ai,si));
    ar = minus(ar,sr,.25f); ai = minus(ai,si,.25f);
    F pr = sub(ur,vr), pi = sub(ui,vi);
    const float a = .5590169943749474f, g = .95105651629515357f;
    const float m = -1.5388417685876267f, n = -.36327126400268044f;
    F tr = plus(mul(yr,m),add(xr,yr),g), ti = plus(mul(yi,m),add(xi,yi),g);
    F zr = plus(mul(xr,n),add(xr,yr),g), zi = plus(mul(xi,n),add(xi,yi),g);
    F u = plus(ar,pr,a), v = plus(ai,pi,a);
    p[H].put(add(u,tr),add(v,ti));
    p[4*H].put(sub(u,tr),sub(v,ti));
    u = minus(ar,pr,a); v = minus(ai,pi,a);
    p[2*H].put(add(u,zr),add(v,zi));
    p[3*H].put(sub(u,zr),sub(v,zi));
}

template<int H>
static inline void radix3(Pair* p, const Complexf* w, int j)
{
    const int k = j*(120/H);
    F b = p[H].r.get(), bi = p[H].i.get(), c = p[2*H].r.get(), ci = p[2*H].i.get();
    F br = realPart(b,bi,w[k]), cr = realPart(c,ci,w[2*k]);
    F a = p[0].r.get(), ai = p[0].i.get();
    F v = imagPart(b,bi,w[k]), z = imagPart(c,ci,w[2*k]);
    F si = add(v,z);
    p[0].put(add(a,add(br,cr)),add(ai,si));
    // Match the two different multiply-add roundings in the vector loop
    // of DFT_R3, and its final three scalar iterations.
    if (j < H-3)
    {
        br = minus(mul(b,w[k].re),bi,w[k].im);
        cr = minus(mul(c,w[2*k].re),ci,w[2*k].im);
    }
    a = minus(a,add(br,cr),.5f);
    ai = minus(ai,si,.5f);
    F x = sub(v,z), y = sub(cr,br);
    const float g = .8660254037844386f;
    p[H].put(plus(a,x,g),plus(ai,y,g));
    p[2*H].put(minus(a,x,g),minus(ai,y,g));
}

template<int N>
static void transform(Pair* p, const Complexf* w)
{
    const int h = N/45;
    for (int i=0; i<N; i+=4) radix4(p+i);
    if (N == 360)
        for (int i=0; i<N; i+=8)
            for (int j=0; j<4; ++j)
            {
                Pair* a = p+i+j;
                F x = a[4].r.get(), y = a[4].i.get();
                F r = realPart(x,y,w[45*j]), t = plus(mul(x,w[45*j].im),y,w[45*j].re);
                F ar = a->r.get(), ai = a->i.get();
                a->put(add(ar,r),add(ai,t));
                a[4].put(sub(ar,r),sub(ai,t));
            }
    for (int i=0; i<N; i+=5*h)
        for (int j=0; j<h; ++j) radix5<h>(p+i+j,w,j*(72/h));
    for (int i=0; i<N; i+=15*h)
        for (int j=0; j<5*h; ++j) radix3<5*h>(p+i+j,w,j);
    for (int j=0; j<15*h; ++j) radix3<15*h>(p+j,w,j);
}
static void rows(float* data, const Plan& plan, Pair* p, const Mat& src, int channel, Mat& dst, bool inverse)
{
    const float scale = 1.f/(360*360);
    const int count = inverse ? dst.rows : src.rows;
    const int channels = src.channels(), width = src.cols, outputWidth = dst.cols;
    const svuint32_t step = svindex_u32(0,(unsigned)src.step);
    const svuint32_t outStep = svindex_u32(0,(unsigned)dst.step1());
    const svuint32_t offsets = svindex_u32(0,360);
    for (int i=0; i<count; i+=8)
    {
        float* a = data + 360*i;
        svbool_t pg = svwhilelt_b32_s32(i,count);
        auto load = [&](int k) { return svld1_gather_u32index_f32(pg,a+k,offsets); };
        auto store = [&](int k,F v) { svst1_scatter_u32index_f32(pg,a+k,offsets,v); };
        if (inverse)
        {
            float* d = dst.ptr<float>(i);
            // Store directly to the output ROI; accumulate planes in channel order.
            auto write = [&](int k, F v) {
                if (channel)
                    v = add(v,svld1_gather_u32index_f32(pg,d+k,outStep));
                svst1_scatter_u32index_f32(pg,d+k,outStep,v);
            };
            F ar = load(0), ai = load(359);
            p[0].put(add(ar,ai),sub(ai,ar));
            for (int k=1; k<90; ++k)
            {
                F r = load(2*k-1), t = load(2*k), u = load(359-2*k), v = load(360-2*k);
                F re = add(r,u), im = sub(t,v), x = sub(r,u), y = add(t,v);
                Complexf w = plan.w[k];
                F b = plus(mul(y,w.im),x,w.re), c = plus(mul(x,-w.im),y,w.re);
                p[plan.inv[k]].put(sub(re,c),sub(neg(im),b));
                p[plan.inv[180-k]].put(add(re,c),sub(im,b));
            }
            p[plan.inv[90]].put(mul(load(179),2),mul(load(180),2));
            transform<180>(p,plan.w);
            for (int j=0; j<outputWidth/2; ++j)
            {
                write(j*2,mul(p[j].r.get(),scale));
                write(j*2+1,mul(p[j].i.get(),-scale));
            }
            if (outputWidth & 1)
                write(outputWidth-1,mul(p[outputWidth/2].r.get(),scale));
        }
        else
        {
            const uchar* row = src.ptr(i)+channel;
            auto pixel = [&](int x) {
                if (x >= width)
                    return svdup_f32(0);
                return svcvt_f32_u32_x(svptrue_b32(), svld1ub_gather_u32offset_u32(pg,row+x*channels,step));
            };
            for (int j=0; j<180; ++j)
            {
                const int k = 2*plan.perm[2*j];
                p[j].put(pixel(k),pixel(k+1));
            }
            transform<180>(p,plan.w);
            F ar = p[0].r.get(), ai = p[0].i.get();
            store(0,add(ar,ai)); store(359,sub(ar,ai));
            for (int k=1; k<90; ++k)
            {
                F r = p[k].r.get(), t = p[k].i.get(), u = p[180-k].r.get(), v = p[180-k].i.get();
                F re = mul(add(r,u),.5f), im = mul(sub(t,v),.5f);
                F x = mul(add(t,v),.5f), y = mul(sub(u,r),.5f);
                Complexf w = plan.w[k];
                F b = realPart(x,y,w), c = imagPart(x,y,w);
                store(k*2-1,add(re,b)); store(k*2,add(im,c));
                store(359-k*2,sub(re,b)); store(360-k*2,sub(c,im));
            }
            store(179,p[90].r.get()); store(180,neg(p[90].i.get()));
        }
    }
}

// Complex conjugate product in double, matching mulSpectrums for CV_32F.
// SVE widens even lanes. Shift one element to handle odd lanes separately.
static inline void product(Pair& dst, F ar, F ai, F br, F bi)
{
    const svbool_t pg = svptrue_b64();
    auto wide = [&](F x) { return svcvt_f64_f32_x(pg, x); };
    auto odd = [&](F x) { return wide(svtrn2_f32(x,x)); };
    auto merge = [&](svfloat64_t x, svfloat64_t y) {
        return svtrn1_f32(svcvt_f32_f64_x(pg,x),svcvt_f32_f64_x(pg,y));
    };
    auto real = [&](svfloat64_t x, svfloat64_t y, svfloat64_t u, svfloat64_t v) {
        return svmla_f64_x(pg,svmul_f64_x(pg,x,u),y,v);
    };
    // Conjugate again on entry to the inverse transform.
    auto imag = [&](svfloat64_t x, svfloat64_t y, svfloat64_t u, svfloat64_t v) {
        return svmls_f64_x(pg,svmul_f64_x(pg,x,v),y,u);
    };
    dst.put(merge(real(wide(ar),wide(ai),wide(br),wide(bi)),real(odd(ar),odd(ai),odd(br),odd(bi))),
            merge(imag(wide(ar),wide(ai),wide(br),wide(bi)),imag(odd(ar),odd(ai),odd(br),odd(bi))));
}

static void correlate(Mat& block, const Mat& spectrum, const Plan& plan, Pair* p, const Mat& src, int channel, Mat& dst)
{
    float* data = block.ptr<float>();
    const float* coeff = spectrum.ptr<float>();
    const int rowsOut = dst.rows;
    rows(data,plan,p,src,channel,dst,false);
    if (src.rows < 360)
        std::fill(data+src.rows*360,data+360*360,0.f);
    Pair* q = p+360;
    // The two outer CCS columns each hold a real signal.
    for (int j=0; j<360; ++j)
    {
        const float* edge = data + plan.perm[j]*360;
        p[j].r.data[0] = edge[0];
        p[j].r.data[1] = edge[359];
        p[j].r.put(svld1_f32(svwhilelt_b32_s32(0,2),p[j].r.data));
        p[j].i.put(svdup_f32(0));
    }
    transform<360>(p,plan.w);
    for (int j=0; j<360; ++j)
    {
        int k = plan.perm[j], f = std::min(k,360-k);
        const float* t = coeff + (f == 0 ? 0 : 2*f-1)*360;
        q[j].r.put(svdup_f32(0));
        q[j].i.put(svdup_f32(0));
        for (int c=0; c<2; ++c)
        {
            const int x = c*359;
            double a = p[f].r.data[c], b = p[f].i.data[c], u = t[x];
            double v = (f == 0 || f == 180) ? 0 : t[x+360];
            q[j].r.data[c] = (float)(a*u + b*v);
            q[j].i.data[c] = (f == 0 || f == 180) ? 0 : (float)((k>180) ? b*u-a*v : a*v-b*u);
        }
    }
    transform<360>(q,plan.w);
    for (int j=0; j<rowsOut; ++j)
    {
        data[j*360] = q[j].r.data[0];
        data[j*360+359] = q[j].r.data[1];
    }
    for (int x=1; x<180; x+=8)
    {
        svbool_t pg = svwhilelt_b32_s32(x,180);
        float* col = data + 2*x - 1;
        for (int j=0; j<360; ++j)
        {
            svfloat32x2_t v = svld2_f32(pg,col+j*360);
            p[plan.order[j]].put(svget2_f32(v,0),svget2_f32(v,1));
        }
        transform<360>(p,plan.w);
        for (int j=0; j<360; ++j)
        {
            svfloat32x2_t v = svld2_f32(pg,coeff+2*x-1+j*360);
            product(q[plan.order[j]],p[j].r.get(),p[j].i.get(),svget2_f32(v,0),svget2_f32(v,1));
        }
        transform<360>(q,plan.w);
        for (int j=0; j<rowsOut; ++j)
            svst2_f32(pg,col+j*360,svcreate2_f32(q[j].r.get(),neg(q[j].i.get())));
    }
    rows(data,plan,p,src,channel,dst,true);
}

// OpenCV's DFT butterflies can have different contraction orders in other
// compiler / backend configurations. Check against the loaded core once.
static bool compatible(const Plan& plan)
{
    Mat src(360,360,CV_8U), block, dst(360,360,CV_32F), ref, spectrum(360,360,CV_32F);
    RNG rng(0x360);
    rng.fill(src,RNG::UNIFORM,0,256);
    src.convertTo(block,CV_32F);
    rng.fill(spectrum,RNG::UNIFORM,-1.f,1.f);
    dft(block,ref);
    mulSpectrums(ref,spectrum,ref,0,true);
    dft(ref,ref,DFT_INVERSE | DFT_SCALE);
    AutoBuffer<Pair> workspace(720);
    correlate(block,spectrum,plan,workspace.data(),src,0,dst);
    return std::memcmp(dst.data,ref.data,block.total()*sizeof(float)) == 0;
}
} // namespace batch360
