module kiriscope.accelerate;

import kiriscope.mat : Mat8,Mat64f;
import kiriscope.features : OrbPoint,BinaryMatch,pattern;
import kiriscope.spectral : SpectrumValue;
import std.exception : enforce;
import std.path : absolutePath;
import std.string : toStringz;

package final class NativePlugin {
    version(Windows){
        import core.sys.windows.windows;
        private HMODULE handle;
    }else version(Posix){
        import core.sys.posix.dlfcn;
        private void* handle;
    }
    this(string path){
        import std.algorithm : canFind;
        enforce(path.length && !path.canFind(char(0)));
        version(Windows){
            import std.utf : toUTF16z;
            handle=LoadLibraryW(path.absolutePath.toUTF16z);
        }else version(Posix)handle=dlopen(path.absolutePath.toStringz,RTLD_NOW|RTLD_LOCAL);
        enforce(handle !is null,"Cannot load "~path);
    }
    T symbol(T)(string name){
        T fn;
        version(Windows)fn=cast(T)GetProcAddress(handle,name.toStringz);
        else version(Posix)fn=cast(T)dlsym(handle,name.toStringz);
        enforce(fn !is null,"Missing "~name);
        return fn;
    }
    void close(){
        if(handle is null)return;
        version(Windows)FreeLibrary(handle);
        else version(Posix)dlclose(handle);
        handle=null;
    }
}

/// One CUDA session per caller. Reuses device buffers and the last cuFFT plan.
final class CudaVision {
    private alias Open=extern(C) void* function();
    private alias Release=extern(C) void function(void*);
    private alias Transform=extern(C) int function(void*,void*,int,int,int,int);
    private alias Detect=extern(C) int function(void*,const(ubyte)*,int,int,OrbPoint*,int,int,int,const(void)*);
    private alias Nearest=extern(C) int function(void*,const(OrbPoint)*,int,const(OrbPoint)*,int,uint*);
    private NativePlugin plugin;
    private void* session;
    private Release release;
    private Transform transform;
    private Detect detect;
    private Nearest nearest;
    private uint[] indices;
    static assert(OrbPoint.sizeof==64 && OrbPoint.bits.offsetof==32 && SpectrumValue.sizeof==16);

    this(string library){
        plugin=new NativePlugin(library);
        scope(failure)plugin.close();
        release=plugin.symbol!Release("kiri_accel_close");
        transform=plugin.symbol!Transform("kiri_transform");
        detect=plugin.symbol!Detect("kiri_orb");
        nearest=plugin.symbol!Nearest("kiri_nearest");
        session=plugin.symbol!Open("kiri_accel_open")();
        enforce(session !is null);
    }
    void close(){
        if(session !is null)release(session);
        session=null;plugin.close();
    }
    void fft2InPlace(SpectrumValue[] data,int w,int h,bool inverse=false){
        enforce(session && w>0 && h>0 && long(w)*h==data.length);
        enforce(!transform(session,data.ptr,w,h,0,inverse),"cuFFT failed");
    }
    Mat64f dct2(const Mat64f src,bool inverse=false){
        enforce(session && !src.empty && src.channels==1);
        auto dst=src.clone();
        enforce(!transform(session,dst.pixels.ptr,dst.width,dst.height,1,inverse),"CUDA DCT failed");
        return dst;
    }
    OrbPoint[] detectOrb(Mat8 src,int limit=500,int levels=4,int threshold=20){
        enforce(session && !src.empty && src.channels==1 && limit>0 && limit<=65535);
        if(!src.continuous)src=src.clone();
        auto pts=new OrbPoint[limit];
        int n=detect(session,src.pixels.ptr,src.width,src.height,pts.ptr,limit,levels,threshold,pattern.ptr);
        enforce(n>=0 && n<=limit,"CUDA ORB failed");
        return pts[0..n];
    }
    BinaryMatch[] matchOrb(const(OrbPoint)[] a,const(OrbPoint)[] b,bool mutual=true,int maxDistance=256){
        enforce(session && a.length<=65535 && b.length<=65535 && maxDistance>=0 && maxDistance<=256);
        if(!a.length || !b.length)return null;
        if(indices.length<a.length+b.length)indices.length=a.length+b.length;
        enforce(!nearest(session,a.ptr,cast(int)a.length,b.ptr,cast(int)b.length,indices.ptr));
        BinaryMatch[] matches;
        foreach(i,v;indices[0..a.length]){
            uint j=v&65535;
            if((v>>16)<=maxDistance && (!mutual || (indices[a.length+j]&65535)==i))
                matches~=BinaryMatch(i,j,cast(int)(v>>16));
        }
        return matches;
    }
}
