module kiriscope.decode;

static import std.stdio;

import kiriscope.accelerate : NativePlugin;
import kiriscope.mat : Mat8;
import std.exception : enforce;
import std.string : fromStringz,toStringz;
import std.path : absolutePath;
import std.algorithm : canFind;

enum DecodeStatus { end, submitted, full }
enum QueueStatus { empty, ready, pending }

/// Borrowed ID3D11Texture2D, valid until pop/download/close. Time is in stream ticks.
struct ResidentFrame {
    void* texture;
    long pts;
}

/// Single producer/consumer thread. GPU dispatch is asynchronous.
/// FFmpeg packet I/O and decoder submission can block the calling thread.
final class ResidentDecoder {
    private alias Open=extern(C) void* function(const(char)*,int,int,int*,char*);
    private alias Release=extern(C) void function(void*);
    private alias Submit=extern(C) int function(void*,int,char*);
    private alias Front=extern(C) int function(void*,void**,long*,int);
    private alias Pop=extern(C) int function(void*,ubyte*);
    private NativePlugin plugin;
    private void* state;
    private Submit send;
    private Front peek;
    private Pop take;
    private Release release;
    private int[4] info;
    private Mat8 staging;
    int width() const {return info[0];}
    int height() const {return info[1];}
    double secondsPerTick() const {return double(info[2])/info[3];}

    this(string library,string file,int capacity=3,int weight=64){
        enforce(file.length && !file.canFind(char(0)));
        plugin=new NativePlugin(library);
        scope(failure)plugin.close();
        release=plugin.symbol!Release("kiri_decode_close");
        send=plugin.symbol!Submit("kiri_decode_submit");
        peek=plugin.symbol!Front("kiri_decode_front");
        take=plugin.symbol!Pop("kiri_decode_pop");
        char[512] error;
        state=plugin.symbol!Open("kiri_decode_open")(file.absolutePath.toStringz,capacity,weight,info.ptr,error.ptr);
        enforce(state !is null,error.ptr.fromStringz.idup);
    }
    DecodeStatus submit(bool cut=false){
        enforce(state !is null);
        char[512] error;
        auto rc=send(state,cut,error.ptr);
        enforce(rc>=0,error.ptr.fromStringz.idup);
        return cast(DecodeStatus)rc;
    }
    QueueStatus front(ref ResidentFrame frame,bool wait=false){
        enforce(state !is null);
        frame=ResidentFrame.init;
        auto rc=peek(state,&frame.texture,&frame.pts,wait);
        enforce(rc>=0,"D3D11 completion failed");
        return cast(QueueStatus)rc;
    }
    /// Release the oldest frame without reading it back.
    void pop(){
        enforce(state !is null && take(state,null)==0,"Empty queue");
    }
    void download(ref Mat8 dst){
        enforce(state !is null);
        dst.create(width,height,4);
        if(dst.continuous)enforce(!take(state,dst.pixels.ptr),"Readback failed");
        else{
            staging.create(width,height,4);
            enforce(!take(state,staging.pixels.ptr),"Readback failed");
            staging.copyTo(dst);
        }
    }
    void close(){
        if(state !is null)release(state);
        state=null;
        plugin.close();
    }
}

import kiriscope.mat : Mat32f;
import kiriscope.profiles : ColorCube;

enum DisplayMode { sourceLinear, linear709, rec709, sRGB }
struct DisplaySettings {
    DisplayMode mode;
    float white=203, peak=1000, exposure=0;
}

/// encodeOnly skips the RGBA texture. The frame exposes only the borrowed decoder mapping.
enum NvTarget { directX11, directX12, encodeOnly }

/// Borrowed NVDEC mapping and DirectX RGBA32F texture until next() or close().
/// Pitch is in bytes. P016 contains the ten most significant bits.
struct NvFrame {
    int width,height,bits,primaries,transfer,matrix,fullRange,pitch;
    long microseconds;
    const(void)* luma;
    void* texture;
}

/// Progressive AVC/HEVC 4:2:0. Use one thread on the same CUDA device.
final class NvBridge {
    private alias Open=extern(C) void* function(const(char)*,int,char*);
    private alias Next=extern(C) int function(void*,NvFrame*,char*);
    private alias Read=extern(C) int function(void*,float*);
    private alias Render=extern(C) int function(void*);
    private Render render;
    private alias Release=extern(C) void function(void*);
    private NativePlugin plugin;
    private void* state;
    private Release release;
    private Next advance;
    private Read read;
    private NvFrame current;
    private alias Color=extern(C) int function(void*,int,float,float,float);
    private alias Start=extern(C) void* function(void*,int,int,int,char*);
    private alias Submit=extern(C) int function(void*,void*,const(ubyte)**,char*);
    private alias Finish=extern(C) int function(void*,char*);
    private alias QueueFrame=extern(C) int function(void*,void*,char*);
    private alias CollectFrame=extern(C) int function(void*,const(ubyte)**,char*);
    private int pending,capacity;
    private bool diskOutput;
    private void* encoder;
    private Submit submit;
    private Finish finish;
    /// Applied after the display transform. The cube must preserve the output
    /// encoding indicated by the selected mode when exporting tagged video.
    void setCube(const ColorCube cube=ColorCube.init){
        enforce(state && !encoder);
        if(cube.edge || cube.rgb.length || cube.remap.length)cube.validate();
        alias Upload=extern(C) int function(void*,const(float)*,int);
        if(cube.remap.length){
            auto data=cube.rgb~cube.remap;
            enforce(!plugin.symbol!Upload("kiri_nv_adaptive")(state,data.ptr,cube.edge),"Cannot upload adaptive LUT");
        }else enforce(!plugin.symbol!Upload("kiri_nv_cube")(state,cube.rgb.ptr,cube.edge),"Cannot upload 3D LUT");
        if(current.texture)refresh();
    }
    void setDisplay(DisplaySettings cfg){
        enforce(state && !encoder);
        enforce(!plugin.symbol!Color("kiri_nv_color")(state,cfg.mode,cfg.white,cfg.peak,cfg.exposure),"Invalid display settings");
        if(current.texture)refresh();
    }
    /// Start after the first successful next(). Requires DirectX 12 or encodeOnly.
    void beginEncode(int fpsNum,int fpsDen,int qp=18,int buffers=1,bool fastPreset=false){
        enforce(buffers>=1 && buffers<=3);
        enforce(state && current.luma && !encoder);
        submit=plugin.symbol!Submit("kiri_hevc_frame");
        finish=plugin.symbol!Finish("kiri_hevc_close");
        char[512] error;
        encoder=plugin.symbol!Start(fastPreset?"kiri_hevc_fast":"kiri_hevc_open")(state,fpsNum,fpsDen,qp,error.ptr);
        enforce(encoder !is null,error.ptr.fromStringz.idup);
        capacity=buffers;
        if(buffers>1){
            scope(failure)finishEncode();
            alias Configure=extern(C) int function(void*,int,char*);
            enforce(!plugin.symbol!Configure("kiri_hevc_buffers")(encoder,buffers,error.ptr),error.ptr.fromStringz.idup);
        }
    }
    version(Windows){
        /// Attach a fresh binary disk file before queuing. Do not use the file
        /// concurrently. Acknowledge packets with waitWritten, then finishEncode.
        void directOutput(ref std.stdio.File file){
            enforce(encoder && !pending && !diskOutput && file.isOpen && file.tell()==0);
            alias Attach=extern(C) int function(void*,void*,char*);
            char[512] error;
            enforce(!plugin.symbol!Attach("kiri_hevc_sink")(encoder,file.windowsHandle,error.ptr),
                    error.ptr.fromStringz.idup);
            diskOutput=true;
        }
        void waitWritten(){
            enforce(encoder && diskOutput && pending);
            alias Ack=extern(C) int function(void*,char*);
            char[512] error;
            enforce(!plugin.symbol!Ack("kiri_hevc_ack")(encoder,error.ptr),error.ptr.fromStringz.idup);
            --pending;
        }
    }
    /// Return one owned HEVC Annex B packet for the current frame.
    ubyte[] encodeFrame(){
        enforce(encoder && current.luma && !pending && !diskOutput);
        const(ubyte)* data;
        char[512] error;
        int n=submit(encoder,state,&data,error.ptr);
        enforce(n>0,error.ptr.fromStringz.idup);
        return data[0..n].dup;
    }
    /// Pack the current frame, then encode in parallel with next().
    void queueEncode(bool deferPack=false){
        enforce(encoder && current.luma && pending<capacity);
        char[512] error;
        enforce(!plugin.symbol!QueueFrame(deferPack?"kiri_hevc_defer":"kiri_hevc_queue")(encoder,state,error.ptr),error.ptr.fromStringz.idup);
        pending++;
    }
    /// Optional GPU copier. Pitches in bytes, W x (H + H/2) ushort samples.
    /// Complete the copy on CUDA stream 0 before returning or enqueue there.
    alias CopyP010=extern(C) int function(const(void)*,int,void*,int,int,int);
    /// Encode unmodified limited-range BT.2020 NCL PQ/HLG directly from NVDEC.
    /// Requires encodeOnly, sourceLinear and no LUT. NVENC is still lossy.
    void queueSourceP010(CopyP010 copy=null){
        enforce(encoder && current.luma && pending<capacity);
        alias Enqueue=extern(C) int function(void*,void*,CopyP010,char*);
        char[512] error;
        enforce(!plugin.symbol!Enqueue("kiri_hevc_p010")(encoder,state,copy,error.ptr),error.ptr.fromStringz.idup);
        pending++;
    }
    /// Retrieve the oldest packet. Drain all pending packets before finishEncode().
    ubyte[] collectEncode(){return collectBorrowed().dup;}
    /// Write the borrowed packet before the encoder reuses its storage.
    void writeEncode(ref std.stdio.File output){
        output.rawWrite(collectBorrowed());
    }
    private const(ubyte)[] collectBorrowed(){
        enforce(encoder && pending && !diskOutput);
        const(ubyte)* data;
        char[512] error;
        int n=plugin.symbol!CollectFrame("kiri_hevc_collect")(encoder,&data,error.ptr);
        enforce(n>0,error.ptr.fromStringz.idup);
        pending--;
        return data[0..n];
    }
    void finishEncode(){
        enforce(!pending,"Collect the last HEVC packet first");
        if(!encoder)return;
        char[512] error;
        scope(exit){encoder=null;diskOutput=false;}
        enforce(!finish(encoder,error.ptr),error.ptr.fromStringz.idup);
    }
    this(string library,string file,NvTarget target=NvTarget.directX11){
        enforce(file.length && !file.canFind(char(0)));
        plugin=new NativePlugin(library);
        scope(failure)plugin.close();
        release=plugin.symbol!Release("kiri_nv_close");
        advance=plugin.symbol!Next("kiri_nv_next");
        render=plugin.symbol!Render("kiri_nv_render");
        read=plugin.symbol!Read("kiri_nv_read");
        char[512] error;
        state=plugin.symbol!Open("kiri_nv_open")(file.absolutePath.toStringz,target,error.ptr);
        enforce(state !is null,error.ptr.fromStringz.idup);
    }
    bool next(ref NvFrame frame){
        enforce(state !is null);
        current=NvFrame.init;frame=current;
        char[512] error;
        int rc=advance(state,&current,error.ptr);
        enforce(rc>=0,error.ptr.fromStringz.idup);
        frame=current;
        return rc!=0;
    }
    /// Recompute the shared texture without decoding or advancing.
    void refresh(){enforce(state && current.texture && !render(state));}
    Mat32f download(){
        enforce(state && current.texture);
        auto image=Mat32f(current.width,current.height,4);
        enforce(!read(state,image.pixels.ptr),"DirectX readback failed");
        return image;
    }
    void close(){
        scope(exit){if(state !is null)release(state);state=null;plugin.close();}
        // On early close, drain outstanding work and discard the unread packet.
        pending=0;
        finishEncode();
    }
}
