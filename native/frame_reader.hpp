#pragma once
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <wrl/client.h>
#include <stdexcept>
extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/hwcontext_d3d11va.h>
}
namespace reader {
inline void require(bool value,const char* msg){if(!value)throw std::runtime_error(msg);}
struct Decoder {
    AVFormatContext* file=nullptr;
    AVCodecContext* codec=nullptr;
    AVBufferRef* device=nullptr;
    AVFrame* frame=nullptr;
    AVPacket* packet=nullptr;
    int stream=-1;
    bool flushed=false;
    ~Decoder(){
        av_packet_free(&packet);av_frame_free(&frame);
        avcodec_free_context(&codec);av_buffer_unref(&device);avformat_close_input(&file);
    }
    void open(const char* path,bool hardware){
        require(avformat_open_input(&file,path,nullptr,nullptr)>=0,"open media failed");
        require(avformat_find_stream_info(file,nullptr)>=0,"no stream info");
        const AVCodec* impl=nullptr;
        stream=av_find_best_stream(file,AVMEDIA_TYPE_VIDEO,-1,-1,&impl,0);
        require(stream>=0 && impl,"video stream unavailable");
        codec=avcodec_alloc_context3(impl);
        require(codec && avcodec_parameters_to_context(codec,file->streams[stream]->codecpar)>=0,"codec setup failed");
        if(hardware){
            require(av_hwdevice_ctx_create(&device,AV_HWDEVICE_TYPE_D3D11VA,nullptr,nullptr,0)>=0,"D3D11VA unavailable");
            codec->hw_device_ctx=av_buffer_ref(device);
            require(codec->hw_device_ctx,"invalid hardware context");
            codec->get_format=[](AVCodecContext*,const AVPixelFormat* p){
                for(;*p!=AV_PIX_FMT_NONE;++p)if(*p==AV_PIX_FMT_D3D11)return *p;
                return AV_PIX_FMT_NONE;
            };
        }
        codec->thread_count=1;
        require(avcodec_open2(codec,impl,nullptr)>=0,"codec open failed");
        packet=av_packet_alloc();frame=av_frame_alloc();
        require(packet&&frame,"frame allocation failed");
    }
    bool next(){
        for(;;){
            int r=avcodec_receive_frame(codec,frame);
            if(!r)return true;
            if(r==AVERROR_EOF)return false;
            require(r==AVERROR(EAGAIN)&&!flushed,"frame decode failed");
            for(;;){
                r=av_read_frame(file,packet);
                if(r==AVERROR_EOF){
                    flushed=true;
                    require(avcodec_send_packet(codec,nullptr)>=0,"flush failed");
                    break;
                }
                require(r>=0,"packet read failed");
                if(packet->stream_index==stream){
                    r=avcodec_send_packet(codec,packet);
                    av_packet_unref(packet);
                    require(r>=0,"decoder submission failed");
                    break;
                }
                av_packet_unref(packet);
            }
        }
    }
};
}
