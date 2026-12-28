// Test-only OpenCV oracle. Time the operation, excluding comparison conversion.
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cstring>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

API void referenceThreads(int n){ cv::setNumThreads(n); }
API const char* referenceVersion(){
    cv::setNumThreads(1);
    return CV_VERSION;
}

API double reference(int op, unsigned char* data, int w, int h, int c, int stride,
                     double* result, size_t capacity){
    try {
        cv::Mat src(h,w,CV_MAKETYPE(CV_8U,c),data,stride), out, stats, centers;
        auto kernel=cv::getStructuringElement(cv::MORPH_RECT,{5,5});
        cv::Matx23d move(1,0,2.5,0,1,-1.25);
        auto start=std::chrono::steady_clock::now();
        switch(op){
        case 0: cv::cvtColor(src,out,cv::COLOR_RGB2GRAY);break;
        case 1: cv::resize(src,out,{w/2+1,h/2+1},0,0,cv::INTER_LINEAR);break;
        case 2: cv::GaussianBlur(src,out,{7,7},1);break;
        case 3: cv::blur(src,out,{7,7});break;
        case 4: cv::Sobel(src,out,CV_32F,1,0);break;
        case 5: cv::dilate(src,out,kernel,{-1,-1},1,cv::BORDER_REPLICATE);break;
        case 6: cv::morphologyEx(src,out,cv::MORPH_OPEN,kernel,{-1,-1},1,cv::BORDER_REPLICATE);break;
        case 7: cv::warpAffine(src,out,move,{w,h});break;
        case 8: cv::equalizeHist(src,out);break;
        case 9: cv::integral(src,out,CV_64F);break;
        case 10: cv::distanceTransform(src,out,cv::DIST_L2,cv::DIST_MASK_PRECISE);break;
        case 11: cv::connectedComponentsWithStats(src,out,stats,centers,8,CV_32S,cv::CCL_SAUF);break;
        case 12: cv::threshold(src,out,127,255,cv::THRESH_BINARY);break;
        case 13: cv::medianBlur(src,out,3);break;
        case 14: cv::adaptiveThreshold(src,out,255,cv::ADAPTIVE_THRESH_MEAN_C,cv::THRESH_BINARY,7,3);break;
        case 15: cv::Canny(src,out,80,160,3,true);break;
        default: return -1;
        }
        double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        if(out.total()*out.channels()!=capacity)return -2;
        cv::Mat converted(out.rows,out.cols,CV_MAKETYPE(CV_64F,out.channels()),result);
        out.convertTo(converted,CV_64F);
        return us;
    } catch(...) {return -3;}
}
