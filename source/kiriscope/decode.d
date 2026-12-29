module kiriscope.decode;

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
