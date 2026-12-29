#include "next.cpp"
#include <opencv2/video/tracking.hpp>

struct Pair {float x,y,u,v;};
extern "C" __declspec(dllexport) double realOrb(uchar* a,uchar* b,int w,int h,Pair* pairs,int* count){
    try{
        Mat first(h,w,CV_8U,a),second(h,w,CV_8U,b);
        auto orb=ORB::create(500,1.2f,4,16,0,2,ORB::FAST_SCORE,31,20);
        std::vector<KeyPoint> p,q;
        std::vector<DMatch> matches;
        Mat x,y;
        auto begin=Clock::now();
        orb->detectAndCompute(first,noArray(),p,x);
        orb->detectAndCompute(second,noArray(),q,y);
        if(!x.empty()&&!y.empty())BFMatcher(NORM_HAMMING,true).match(x,y,matches);
        auto us=std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
        *count=0;
        for(auto m:matches)if(m.distance<=64){
            auto l=p[m.queryIdx].pt,r=q[m.trainIdx].pt;
            if(*count>=4096)return -1;
            pairs[(*count)++]={l.x,l.y,r.x,r.y};
        }
        return us;
    }catch(...){return -1;}
}
// Independent proxy for adjacent frames. Reject inconsistent forward/backward tracks.
extern "C" __declspec(dllexport) int flowCheck(uchar* a,uchar* b,int w,int h,Pair* pairs,int count,int* valid){
    try{
        *valid=0;if(!count)return 0;
        Mat first(h,w,CV_8U,a),second(h,w,CV_8U,b);
        std::vector<Point2f> x,y,z;
        for(int i=0;i<count;i++)x.emplace_back(pairs[i].x,pairs[i].y);
        std::vector<uchar> f,r;
        std::vector<float> err;
        calcOpticalFlowPyrLK(first,second,x,y,f,err);
        calcOpticalFlowPyrLK(second,first,y,z,r,err);
        int hit=0;
        for(int i=0;i<count;i++)if(f[i]&&r[i]&&norm(x[i]-z[i])<=1){
            ++*valid;
            if(norm(y[i]-Point2f(pairs[i].u,pairs[i].v))<=2)++hit;
        }
        return hit;
    }catch(...){return -1;}
}
extern "C" __declspec(dllexport) double halfResize(uchar* data,int w,int h,uchar* result){
    try{
        Mat src(h,w,CV_8U,data),dst(h/2,w/2,CV_8U,result);
        auto begin=Clock::now();
        resize(src,dst,dst.size());
        return std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
    }catch(...){return -1;}
}
