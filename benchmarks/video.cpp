// OpenCV CPU baseline. The table is precomposed once, before timing.
#include <opencv2/imgproc.hpp>
#include <cstring>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
static cv::Mat table,work,history;
API int configure(int channels,const unsigned char *curve,int threads) {
  cv::setNumThreads(threads);
  table.create(1,256,CV_MAKETYPE(CV_8U,channels));
  for(int i=0;i<256;++i) for(int c=0;c<channels;++c)
    table.data[channels*i+c]=curve[256*c+i];
  work.release();
  history.release();
  return cv::getNumThreads();
}
API void compareFrame(int mode,int w,int h,int c,unsigned char *src,unsigned char *dst,int cut) {
  int type=CV_MAKETYPE(CV_8U,c);
  cv::Mat a(h,w,type,src), b(h,w,type,dst);
  if(mode==0) {
    cv::LUT(a,table,b);
    return;
  }
  if(mode==2) cv::LUT(a,table,work);
  cv::GaussianBlur(mode==1?a:work,b,{11,11},1.5,1.5,cv::BORDER_REPLICATE);
  if(mode==2) {
    if(!cut) cv::addWeighted(b,0.75,history,0.25,0,b);
    b.copyTo(history);
  }
}
