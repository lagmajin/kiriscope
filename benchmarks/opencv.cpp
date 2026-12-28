// Optional CPU reference for benchmarks only.
#include <opencv2/video/tracking.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>
#include <cmath>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
struct Point { double x,y; };
static std::vector<cv::KalmanFilter> filters;
API const char *cvInit(int n) {
  cv::setNumThreads(1);
  filters.clear();
  for (int i=0;i<n;i++) {
    filters.emplace_back(4,2,0,CV_64F);
    auto& f=filters.back();
    f.transitionMatrix=(cv::Mat_<double>(4,4)<<1,0,1,0, 0,1,0,1, 0,0,1,0, 0,0,0,1);
    cv::setIdentity(f.measurementMatrix);
    f.processNoiseCov=(cv::Mat_<double>(4,4)<<.25,0,.5,0, 0,.25,0,.5, .5,0,1,0, 0,.5,0,1);
    f.errorCovPost=(cv::Mat_<double>(4,4)<<1,0,0,0, 0,1,0,0, 0,0,9,0, 0,0,0,9);
  }
  return CV_VERSION;
}
API void cvStep(Point *z,Point *out) {
  for (size_t i=0;i<filters.size();++i) {
    auto& f=filters[i];
    f.predict();
    if (std::isfinite(z[i].x)) f.correct(cv::Mat(2,1,CV_64F,z+i));
    out[i]={f.statePost.at<double>(0),f.statePost.at<double>(1)};
  }
}
API void cvPair(int flow,unsigned char *a,unsigned char *b,Point *points,
                int n,Point *out,unsigned char *ok) {
  cv::Mat prev(256,256,CV_8U,a),curr(256,256,CV_8U,b);
  if (flow) {
    std::vector<cv::Point2f> p,q,back;
    for(int i=0;i<n;++i) p.emplace_back(points[i].x,points[i].y);
    std::vector<unsigned char> f,r;
    cv::calcOpticalFlowPyrLK(prev,curr,p,q,f,cv::noArray(),{15,15},2);
    cv::calcOpticalFlowPyrLK(curr,prev,q,back,r,cv::noArray(),{15,15},2);
    for(int i=0;i<n;++i) {
      out[i]={q[i].x,q[i].y};
      ok[i]=f[i] && r[i] && cv::norm(p[i]-back[i])<=1;
    }
    return;
  }
  for(int i=0;i<n;++i) {
    ok[i]=0;
    int x=std::round(points[i].x),y=std::round(points[i].y);
    if(x<10||y<10||x>245||y>245) continue;
    auto ref=prev(cv::Rect(x-10,y-10,21,21));
    cv::Scalar mean,sd;
    cv::meanStdDev(ref,mean,sd);
    if(sd[0]<4)continue;
    auto roi=cv::Rect(x-26,y-26,53,53)&cv::Rect(0,0,256,256);
    cv::Mat map;
    cv::matchTemplate(curr(roi),ref,map,cv::TM_CCOEFF_NORMED);
    double best,second;
    cv::Point pos;
    cv::minMaxLoc(map,nullptr,&best,nullptr,&pos);
    map(cv::Rect(pos.x-5,pos.y-5,11,11)&cv::Rect(0,0,map.cols,map.rows)).setTo(-2);
    cv::minMaxLoc(map,nullptr,&second);
    ok[i]=best>=.8 && best-second>=.08;
    out[i]={double(pos.x+roi.x+10),double(pos.y+roi.y+10)};
  }
}
