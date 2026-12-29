// Benchmark only. Link the CUDA PyrLK translation units from OpenCV contrib.
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudafeatures2d.hpp>
#include <opencv2/cudaoptflow.hpp>
#include <opencv2/cudafilters.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cstdio>
namespace g=cv::cuda;
using G=g::GpuMat;
using Clock=std::chrono::steady_clock;
#define API extern "C" __declspec(dllexport)
#define FAIL catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return -1;}
static double elapsed(Clock::time_point start){
    g::Stream::Null().waitForCompletion();
    return std::chrono::duration<double,std::micro>(Clock::now()-start).count();
}
API double spectralRef(int w,int h,float* data,float* mask,float* out){
    try{
        auto f=g::createDFT({w,h},cv::DFT_COMPLEX_INPUT);
        auto inv=g::createDFT({w,h},cv::DFT_COMPLEX_INPUT|cv::DFT_INVERSE|cv::DFT_SCALE);
        G a,b,c,m;
        m.upload(cv::Mat(h,w,CV_32FC2,mask));
        auto apply=[&]{f->compute(a,b);g::mulSpectrums(b,m,c,0);inv->compute(c,a);};
        cv::Mat host(h,w,CV_32FC2,data),result(h,w,CV_32FC2,out);
        a.upload(host);apply();a.upload(host);g::Stream::Null().waitForCompletion();
        auto t=Clock::now();apply();double us=elapsed(t);
        a.download(result);return us;
    }FAIL
}
API double videoRef(int w,int h,uchar* first,uchar* next,uchar* output){
    try{
        auto filter=g::createGaussianFilter(CV_8UC4,CV_8UC4,{7,7},1.,1.,cv::BORDER_REPLICATE,cv::BORDER_REPLICATE);
        G frame,blur,history[3],result;
        cv::Mat host(h,w,CV_8UC4,output);
        for(auto& a:history)a.upload(cv::Mat(h,w,CV_8UC4,first));
        frame.upload(cv::Mat(h,w,CV_8UC4,next));
        filter->apply(frame,blur);g::addWeighted(blur,.75,history[0],.25,0,result);
        result.download(host);
        auto t=Clock::now();
        for(auto& a:history){
            frame.upload(cv::Mat(h,w,CV_8UC4,next));
            filter->apply(frame,blur);g::addWeighted(blur,.75,a,.25,0,a);
            a.download(host);
        }
        return elapsed(t);
    }FAIL
}
API double trackRef(int w,int h,uchar* first,uchar* next,int* stats){
    try{
        auto orb=g::ORB::create(500,1.2f,4,16,0,2,cv::ORB::FAST_SCORE,31,20,true);
        auto lk=g::SparsePyrLKOpticalFlow::create({11,11},3,30);
        G a,b,k,d,xy,q,back,s1,s2;
        auto t=Clock::now();
        a.upload(cv::Mat(h,w,CV_8U,first));b.upload(cv::Mat(h,w,CV_8U,next));
        orb->detectAndComputeAsync(a,cv::noArray(),k,d);
        if(k.empty())return -1;
        G rows[]={k.row(0),k.row(1)};g::merge(rows,2,xy);
        lk->calc(a,b,xy,q,s1);lk->calc(b,a,q,back,s2);
        cv::Mat p,r,u,v,z;
        xy.download(p);q.download(r);back.download(u);s1.download(v);s2.download(z);
        double us=elapsed(t);
        stats[0]=p.cols;stats[1]=stats[2]=0;
        for(int i=0;i<p.cols;i++){
            auto base=p.at<cv::Point2f>(0,i);
            if(!v.at<uchar>(0,i)||!z.at<uchar>(0,i)||cv::norm(u.at<cv::Point2f>(0,i)-base)>1.5)continue;
            stats[1]++;
            if(cv::norm(r.at<cv::Point2f>(0,i)-base-cv::Point2f(7,4))<=2)stats[2]++;
        }
        return us;
    }FAIL
}
