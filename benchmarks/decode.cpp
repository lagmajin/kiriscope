#include "../native/frame_reader.hpp"
#include <opencv2/imgproc.hpp>
#include <memory>
struct Reference {
    reader::Decoder decoder;
    cv::Mat packed,rgba,blurred,history;
};
extern "C" __declspec(dllexport) void* refOpen(const char* file){
    try{
        cv::setNumThreads(1);
        auto r=std::make_unique<Reference>();
        r->decoder.open(file,false);
        return r.release();
    }catch(...){return nullptr;}
}
extern "C" __declspec(dllexport) void refClose(Reference* r){delete r;}
extern "C" __declspec(dllexport) int refRead(Reference* r,unsigned char* out,int w,int h,int cut,int64_t* pts){
    try{
        if(!r->decoder.next())return 0;
        auto f=r->decoder.frame;
        if(f->format!=AV_PIX_FMT_YUV420P||f->width!=w||f->height!=h)return -1;
        *pts=f->best_effort_timestamp;
        r->packed.create(h*3/2,w,CV_8UC1);
        auto p=r->packed.data;
        for(int k=0;k<3;k++){
            int len=k?w/2:w;
            for(int j=0;j<(k?h/2:h);j++,p+=len)memcpy(p,f->data[k]+j*f->linesize[k],len);
        }
        cv::cvtColor(r->packed,r->rgba,cv::COLOR_YUV2RGBA_I420);
        cv::GaussianBlur(r->rgba,r->blurred,{7,7},1,1,cv::BORDER_REPLICATE);
        if(cut||r->history.empty())r->blurred.copyTo(r->history);
        else cv::addWeighted(r->history,.25,r->blurred,.75,0,r->history);
        if(out)memcpy(out,r->history.data,size_t(w)*h*4);
        return 1;
    }catch(...){return -2;}
}
