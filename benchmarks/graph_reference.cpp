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
        if(mask)m.upload(cv::Mat(h,w,CV_32FC2,mask));
        auto apply=[&]{f->compute(a,b);if(mask)g::mulSpectrums(b,m,c,0);inv->compute(mask?c:b,a);};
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

struct RefSequence {
    cv::Ptr<g::ORB> orb=g::ORB::create(500,1.2f,4,16,0,2,cv::ORB::FAST_SCORE,31,20,true);
    cv::Ptr<g::SparsePyrLKOpticalFlow> lk=g::SparsePyrLKOpticalFlow::create({11,11},3,30);
    cv::Ptr<g::DescriptorMatcher> matcher=g::DescriptorMatcher::createBFMatcher(cv::NORM_HAMMING);
    G prev,cur,desc,xy,q,back,s1,s2;
    cv::Mat points;
    int n=0;
};
API void* seqOpen(){
    try{return new RefSequence;}catch(...){return nullptr;}
}
API void seqClose(RefSequence* r){delete r;}
// op 0 initializes, 1 advances, 2 tries mutual anchor matches, 3 reseeds.
API int seqSeed(RefSequence* r,int w,int h,uchar* data,float* xy,int count){
    try{
        r->prev.upload(cv::Mat(h,w,CV_8U,data));
        r->points=cv::Mat(1,count,CV_32FC2,xy).clone();
        r->xy.upload(r->points);
        return r->n=count;
    }FAIL
}
API int seqStep(RefSequence* r,int op,int w,int h,uchar* data,float* out){
    try{
        if(op==0){
            G k;
            r->prev.upload(cv::Mat(h,w,CV_8U,data));
            r->orb->detectAndComputeAsync(r->prev,cv::noArray(),k,r->desc);
            if(k.empty()||k.cols>500)return -1;
            G rows[]={k.row(0),k.row(1)};g::merge(rows,2,r->xy);
            r->xy.download(r->points);
            r->n=k.cols;
            for(int i=0;i<r->n;++i){
                auto p=r->points.at<cv::Point2f>(0,i);
                out[3*i]=p.x;out[3*i+1]=p.y;out[3*i+2]=1;
            }
        }else if(op==1){
            r->cur.upload(cv::Mat(h,w,CV_8U,data));
            r->lk->calc(r->prev,r->cur,r->xy,r->q,r->s1);
            r->lk->calc(r->cur,r->prev,r->q,r->back,r->s2);
            cv::Mat a,b,u,v;
            r->q.download(a);r->back.download(b);r->s1.download(u);r->s2.download(v);
            for(int i=0;i<r->n;++i){
                auto& p=r->points.at<cv::Point2f>(0,i);
                bool ok=u.at<uchar>(0,i)&&v.at<uchar>(0,i)&&cv::norm(b.at<cv::Point2f>(0,i)-p)<=1.5;
                if(ok)p=a.at<cv::Point2f>(0,i);
                out[3*i]=p.x;out[3*i+1]=p.y;out[3*i+2]=ok;
            }
            r->xy.upload(r->points);std::swap(r->prev,r->cur);
        }else if(op==2){
            G k,d;
            r->orb->detectAndComputeAsync(r->prev,cv::noArray(),k,d);
            std::fill(out,out+3*r->n,0.f);
            if(d.empty())return r->n;
            std::vector<cv::DMatch> ab,ba;
            r->matcher->match(r->desc,d,ab);r->matcher->match(d,r->desc,ba);
            cv::Mat key;k.download(key);
            for(auto m:ab)if(m.distance<=48&&m.trainIdx>=0&&m.trainIdx<int(ba.size())&&ba[m.trainIdx].trainIdx==m.queryIdx){
                out[3*m.queryIdx]=key.at<float>(0,m.trainIdx);
                out[3*m.queryIdx+1]=key.at<float>(1,m.trainIdx);
                out[3*m.queryIdx+2]=1;
            }
        }else{
            if(op==4)std::swap(r->prev,r->cur);
            for(int i=0;i<r->n;++i)r->points.at<cv::Point2f>(0,i)={out[3*i],out[3*i+1]};
            r->xy.upload(r->points);
        }
        return r->n;
    }FAIL
}

API double queueRef(int w,int h,int count,uchar* inputs,uchar* output){
    try{
        auto filter=g::createGaussianFilter(CV_8UC4,CV_8UC4,{7,7},1.,1.,cv::BORDER_REPLICATE,cv::BORDER_REPLICATE);
        G frame,blur,history;
        auto t=Clock::now();
        for(int i=0;i<count;i++){
            frame.upload(cv::Mat(h,w,CV_8UC4,inputs+4*w*h*i));
            filter->apply(frame,blur);
            if(!i)blur.copyTo(history);
            else g::addWeighted(blur,.75,history,.25,0,history);
            cv::Mat host(h,w,CV_8UC4,output+4*w*h*i);
            history.download(host);
        }
        return elapsed(t);
    }FAIL
}

// Match the two pinned staging slots and ordered history of CudaVideoQueue.
API double queueAsyncRef(int w,int h,int count,uchar* inputs,uchar* output,int pinned){
    try{
        auto filter=g::createGaussianFilter(CV_8UC4,CV_8UC4,{7,7},1.,1.,cv::BORDER_REPLICATE,cv::BORDER_REPLICATE);
        g::Stream upload,compute,download;
        g::Event sent[2],processed[2],done[2];
        g::HostMem in[2],out[2];
        G frames[2],blur(h,w,CV_8UC4),history(h,w,CV_8UC4);
        for(int i=0;i<2;i++){
            in[i].create(h,w,CV_8UC4);out[i].create(h,w,CV_8UC4);
            frames[i].create(h,w,CV_8UC4);
        }
        auto take=[&](int i){
            done[i%2].waitForCompletion();
            cv::Mat host(h,w,CV_8UC4,output+4*w*h*i);
            out[i%2].createMatHeader().copyTo(host);
        };
        frames[0].setTo(cv::Scalar::all(0),compute);
        filter->apply(frames[0],blur,compute);
        compute.waitForCompletion();
        auto t=Clock::now();
        for(int i=0;i<count;i++){
            int k=i%2;
            if(pinned && i>=2)upload.waitEvent(done[k]);
            cv::Mat source(h,w,CV_8UC4,inputs+4*w*h*i);
            auto m=pinned?source:in[k].createMatHeader();
            if(!pinned)source.copyTo(m);
            frames[k].upload(m,upload);sent[k].record(upload);
            compute.waitEvent(sent[k]);
            filter->apply(frames[k],blur,compute);
            if(!i)blur.copyTo(history,compute);
            else g::addWeighted(blur,.75,history,.25,0,history,-1,compute);
            history.copyTo(frames[k],compute);
            processed[k].record(compute);
            download.waitEvent(processed[k]);
            auto dst=pinned?cv::Mat(h,w,CV_8UC4,output+4*w*h*i):out[k].createMatHeader();
            frames[k].download(dst,download);done[k].record(download);
            if(!pinned && i)take(i-1);
        }
        if(pinned)download.waitForCompletion();else take(count-1);
        return elapsed(t);
    }FAIL
}

API int copyP010Ref(const void* pixels,int pitch,void* target,int stride,int w,int h){
    try{
        G src(h+h/2,w,CV_16UC1,const_cast<void*>(pixels),pitch),dst(h+h/2,w,CV_16UC1,target,stride);
        src.copyTo(dst,g::Stream::Null());
        return dst.data==target?0:-1;
    }FAIL
}
