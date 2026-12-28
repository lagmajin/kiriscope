// Optional OpenCV primitives for kiriscope.studiofx.PlaneBackend
#include <opencv2/video/tracking.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#ifdef _WIN32
#define PUBLIC_API extern "C" __declspec(dllexport)
#else
#define PUBLIC_API extern "C"
#endif
struct PointXY { float x,y; };
PUBLIC_API int kiriFlow(const unsigned char* a,const unsigned char* b,int w,int h,
                        PointXY* p,PointXY* q,unsigned char* ok,float* err,int capacity) try {
    cv::Mat prev(h,w,CV_8U,const_cast<unsigned char*>(a));
    cv::Mat next(h,w,CV_8U,const_cast<unsigned char*>(b));
    std::vector<cv::Point2f> x,y;
    cv::goodFeaturesToTrack(prev,x,capacity,0.01,5.0);
    if(x.size()<4) return 0;
    std::vector<unsigned char> status;
    std::vector<float> errors;
    cv::calcOpticalFlowPyrLK(prev,next,x,y,status,errors);
    for(size_t i=0;i<x.size();++i){
        p[i]={x[i].x,x[i].y};
        ok[i]=status[i];
        if(ok[i]) { q[i]={y[i].x,y[i].y}; err[i]=errors[i]; }
    }
    return int(x.size());
} catch(...) { return -1; }

PUBLIC_API int kiriFit(PointXY* p,PointXY* q,int n,double tolerance,double* out) try {
    static_assert(sizeof(PointXY)==2*sizeof(float));
    cv::Mat mask;
    auto m=cv::findHomography(cv::Mat(n,1,CV_32FC2,p),cv::Mat(n,1,CV_32FC2,q),
                              cv::RANSAC,tolerance,mask);
    if(m.empty()) return -1;
    for(int i=0;i<9;i++) out[i]=m.at<double>(i/3,i%3);
    return cv::countNonZero(mask);
} catch(...) { return -1; }
