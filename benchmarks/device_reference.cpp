// OpenCV CUDA 4.13 reference. No CPU fallback.
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudafeatures2d.hpp>
#include <opencv2/cudawarping.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdio>
#include <cmath>
#include <vector>
#include <chrono>
namespace g=cv::cuda;
using Mat=cv::Mat;
using G=g::GpuMat;
using Clock=std::chrono::steady_clock;
#define API extern "C" __declspec(dllexport)
#define FAILURE catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return -1;}
static double elapsed(Clock::time_point t){
    g::Stream::Null().waitForCompletion();
    return std::chrono::duration<double,std::micro>(Clock::now()-t).count();
}
struct Oracle {
    int w=0,h=0;
    cv::Ptr<g::DFT> fft;
    G left,right,a,b,c,d,ka,kb,da,db,m1,m2;
    cv::Ptr<g::ORB> orb;
    cv::Ptr<g::DescriptorMatcher> matcher;
    void prepare(int width,int height){
        if(w==width&&h==height)return;
        w=width;h=height;
        fft=g::createDFT(cv::Size(w,h),cv::DFT_COMPLEX_INPUT);
        auto basis=[](int n){
            Mat table(n,n,CV_32F);
            for(int k=0;k<n;k++)for(int i=0;i<n;i++)
                table.at<float>(k,i)=float(std::sqrt((k?2.:1.)/n)*std::cos(CV_PI*(i+.5)*k/n));
            return table;
        };
        left.upload(basis(h));right.upload(basis(w));
    }
    std::vector<G> pool=std::vector<G>(31);
};
API Oracle* refBegin(){
    try{
        g::setDevice(0);g::printShortCudaDeviceInfo(0);
        auto ref=std::make_unique<Oracle>();
        ref->orb=g::ORB::create(500,1.2f,4,16,0,2,cv::ORB::FAST_SCORE,31,20,true);
        ref->matcher=g::DescriptorMatcher::createBFMatcher(cv::NORM_HAMMING);
        return ref.release();
    }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return nullptr;}
}
API void refEnd(Oracle* r){delete r;}
API double refSpectrum(Oracle* r,int w,int h,int cosine,float* src,float* dst){
    try{
        r->prepare(w,h);
        int type=cosine?CV_32F:CV_32FC2;
        Mat data(h,w,type,src),output(h,w,type,dst);
        auto t=Clock::now();
        r->a.upload(data);
        if(!cosine)r->fft->compute(r->a,r->b);
        else{
            g::gemm(r->left,r->a,1,cv::noArray(),0,r->c);
            g::gemm(r->c,r->right,1,cv::noArray(),0,r->b,cv::GEMM_2_T);
        }
        r->b.download(output);
        return elapsed(t);
    }FAILURE
}
struct Pair {float x,y,u,v;};
API double refOrb(Oracle* r,int w,int h,uchar* x,uchar* y,Pair* out,int* count){
    try{
        Mat first(h,w,CV_8U,x),second(h,w,CV_8U,y);
        auto t=Clock::now();
        r->a.upload(first);r->b.upload(second);
        r->orb->detectAndComputeAsync(r->a,cv::noArray(),r->ka,r->da);
        r->orb->detectAndComputeAsync(r->b,cv::noArray(),r->kb,r->db);
        std::vector<cv::KeyPoint> a,b;
        std::vector<cv::DMatch> ab,ba;
        r->matcher->matchAsync(r->da,r->db,r->m1);
        r->matcher->matchAsync(r->db,r->da,r->m2);
        r->matcher->matchConvert(r->m1,ab);
        r->matcher->matchConvert(r->m2,ba);
        r->orb->convert(r->ka,a);r->orb->convert(r->kb,b);
        *count=0;
        std::vector<int> reverse(b.size(),-1);
        for(auto m:ba)reverse.at(m.queryIdx)=m.trainIdx;
        for(auto m:ab)if(m.distance<=64 && reverse.at(m.trainIdx)==m.queryIdx){
            if(*count>=4096)return -1;
            auto p=a.at(m.queryIdx).pt,q=b.at(m.trainIdx).pt;
            out[(*count)++]={p.x,p.y,q.x,q.y};
        }
        return elapsed(t);
    }FAILURE
}

// Same mapped P016 surface. BT.2020 NCL limited range, inverse PQ or HLG.
// Readback for correctness is intentionally outside the timed section.
// Optional column-major linear RGB matrix, evaluated after tone mapping.
static thread_local float linearMap[9];
API void refMatrix(const float* m){for(int i=0;i<9;i++)linearMap[i]=m[i];}
API int refCube(Oracle* ref,int n,float* rgb,float* remap){
    try{
        Mat lut(n*n,n,CV_32FC3,rgb);
        ref->pool[27].upload(lut);
        for(int i=0;i<3;i++){
            if(remap)ref->pool[28+i].upload(Mat(1,129,CV_32F,remap+129*i));
            else ref->pool[28+i].release();
        }
        return 0;
    }FAILURE
}
API double refColor(Oracle* ref,const void* ptr,int pitch,int w,int h,int transfer,float* rgba){
    try{
        bool icc=transfer==316;
        bool matrix=transfer==216;
        bool tone=transfer==116||matrix||icc; // benchmark-only PQ -> Rec.709
        if(tone)transfer=16;
        G y(h,w,CV_16UC1,const_cast<void*>(ptr),pitch);
        G uv(h/2,w/2,CV_16UC2,(uchar*)ptr+size_t(h)*pitch,pitch);
        auto& p=ref->pool;
        auto t=Clock::now();
        y.convertTo(p[0],CV_32F,1./(64*876),-64./876);
        uv.convertTo(p[1],CV_32FC2,1./(64*896),-512./896);
        g::split(p[1],&p[2]);
        for(int i=0;i<2;i++)g::resize(p[2+i],p[4+i],{w,h},0,0,cv::INTER_NEAREST);
        g::addWeighted(p[0],1,p[5],1.4746,0,p[6]);
        g::addWeighted(p[0],1,p[4],1.8814,0,p[8]);
        g::addWeighted(p[6],-.2627/.678,p[8],-.0593/.678,0,p[9]);
        g::addWeighted(p[0],1/.678,p[9],1,0,p[7]);
        for(int i=0;i<3;i++){
            auto& x=p[10];auto& out=p[16+i];
            g::max(p[6+i],0.,x);g::min(x,1.,x);
            if(transfer==16){
                g::pow(x,32./2523,p[11]);
                p[11].convertTo(p[12],CV_32F,1.,-3424./4096);
                g::max(p[12],0.,p[12]);
                p[11].convertTo(p[13],CV_32F,-2392./128,2413./128);
                g::divide(p[12],p[13],p[14]);g::pow(p[14],16384./2610,out);
            }else{
                g::multiply(x,x,out,1./3.);
                x.convertTo(p[11],CV_32F,1/.17883277,-.55991073/.17883277);
                g::exp(p[11],p[12]);
                p[12].convertTo(p[13],CV_32F,1./12,.28466892/12);
                g::compare(x,cv::Scalar::all(.5),p[14],cv::CMP_GT);
                p[13].copyTo(out,p[14]);
            }
        }
        if(tone){
            const double mat[][3]={{1.660491,-.587641,-.072850},{-.124550,1.132900,-.008350},{-.018151,-.100579,1.118730}};
            for(int i=0;i<3;i++){
                g::addWeighted(p[16],mat[i][0],p[17],mat[i][1],0,p[i]);
                g::addWeighted(p[i],1,p[18],mat[i][2],0,p[i]);
            }
            auto& y709=p[3];auto& mapped=p[4];auto& k=p[5];
            g::addWeighted(p[0],.2126,p[1],.7152,0,y709);
            g::addWeighted(y709,1,p[2],.0722,0,y709);
            g::max(y709,1e-9,p[6]);
            y709.convertTo(p[7],CV_32F,10000./203);
            p[7].convertTo(p[8],CV_32F,.203*.203,1);
            p[7].convertTo(p[9],CV_32F,1,1);
            g::multiply(p[7],p[8],mapped);
            g::divide(mapped,p[9],mapped);g::min(mapped,1.,mapped);
            g::divide(mapped,p[6],k);
            for(int i=0;i<3;i++){
                g::subtract(p[i],y709,p[i]);
                p[i].convertTo(p[7],CV_32F,-1);
                g::max(p[7],1e-12,p[7]);g::divide(mapped,p[7],p[8]);g::min(k,p[8],k);
                mapped.convertTo(p[7],CV_32F,-1,1);
                g::max(p[i],1e-12,p[8]);g::divide(p[7],p[8],p[9]);g::min(k,p[9],k);
            }
            g::compare(y709,cv::Scalar::all(1e-9),p[10],cv::CMP_LE);
            for(int i=0;i<3;i++){
                g::multiply(k,p[i],p[7]);g::add(mapped,p[7],p[7]);
                g::max(p[7],0.,p[7]);g::min(p[7],1.,p[7]);
                if(matrix){
                    p[7].copyTo(p[16+i]);
                    p[16+i].setTo(cv::Scalar::all(0),p[10]);
                    continue;
                }
                if(icc){
                    g::pow(p[7],1./2.4,p[8]);p[8].convertTo(p[16+i],CV_32F,1.055,-.055);
                    g::compare(p[7],cv::Scalar::all(.0031308),p[9],cv::CMP_LE);
                    p[7].convertTo(p[8],CV_32F,12.92);p[8].copyTo(p[16+i],p[9]);
                    p[16+i].setTo(cv::Scalar::all(0),p[10]);
                    continue;
                }
                g::pow(p[7],.45,p[8]);p[8].convertTo(p[16+i],CV_32F,1.099,-.099);
                g::compare(p[7],cv::Scalar::all(.018),p[9],cv::CMP_LT);
                p[7].convertTo(p[8],CV_32F,4.5);p[8].copyTo(p[16+i],p[9]);
                p[16+i].setTo(cv::Scalar::all(0),p[10]);
            }
        }
        if(matrix){
            for(int i=0;i<3;i++){
                g::addWeighted(p[16],linearMap[i],p[17],linearMap[i+3],0,p[i]);
                g::addWeighted(p[i],1,p[18],linearMap[i+6],0,p[i]);
            }
            for(int i=0;i<3;i++)p[i].copyTo(p[16+i]);
        }
        if(icc){
            // Flatten B slices into rows. Bilinear RG remaps plus linear B interpolation.
            int n=p[27].cols;
            if(!p[28].empty()){
                p[21].create(h,w,CV_32F);p[21].setTo(cv::Scalar::all(0));
                for(int i=0;i<3;i++){
                    p[16+i].convertTo(p[22],CV_32F,128);
                    g::remap(p[28+i],p[i],p[22],p[21],cv::INTER_LINEAR,cv::BORDER_REPLICATE);
                }
            }else for(int i=0;i<3;i++)p[16+i].convertTo(p[i],CV_32F,n-1);
            p[2].convertTo(p[3],CV_32S,1.,-.5);
            p[3].convertTo(p[4],CV_32F);
            g::min(p[4],double(n-2),p[4]);g::max(p[4],0.,p[4]);
            g::subtract(p[2],p[4],p[5]);
            g::addWeighted(p[1],1,p[4],n,0,p[6]);
            g::addWeighted(p[1],1,p[4],n,n,p[7]);
            g::remap(p[27],p[8],p[0],p[6],cv::INTER_LINEAR,cv::BORDER_REPLICATE);
            g::remap(p[27],p[9],p[0],p[7],cv::INTER_LINEAR,cv::BORDER_REPLICATE);
            g::split(p[8],&p[10]);g::split(p[9],&p[13]);
            for(int i=0;i<3;i++){
                g::subtract(p[13+i],p[10+i],p[16+i]);
                g::multiply(p[16+i],p[5],p[16+i]);
                g::add(p[16+i],p[10+i],p[16+i]);
            }
        }
        p[19].create(h,w,CV_32F);p[19].setTo(cv::Scalar::all(1));
        g::merge(&p[16],4,p[20]);
        double us=elapsed(t);
        if(rgba){Mat host(h,w,CV_32FC4,rgba);p[20].download(host);}
        return us;
    }FAILURE
}
// Upload and download once. Report the 4 forward/inverse pairs only.
API double refResident(Oracle* r,int w,int h,float* src,float* dst){
    try{
        r->prepare(w,h);
        auto inverse=g::createDFT(cv::Size(w,h),cv::DFT_INVERSE|cv::DFT_SCALE|cv::DFT_COMPLEX_INPUT);
        r->a.upload(Mat(h,w,CV_32FC2,src));
        r->fft->compute(r->a,r->b);
        inverse->compute(r->b,r->a);
        r->a.upload(Mat(h,w,CV_32FC2,src));
        g::Stream::Null().waitForCompletion();
        auto t=Clock::now();
        for(int i=0;i<4;i++){
            r->fft->compute(r->a,r->b);
            inverse->compute(r->b,r->a);
        }
        double us=elapsed(t);
        Mat result(h,w,CV_32FC2,dst);
        r->a.download(result);
        return us;
    }FAILURE
}
