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
    private alias Stage=extern(C) int function(void*,int,const(void)*,int,int,int,int,int,int,const(void)*,int);
    private alias Pair=extern(C) int function(void*,int);
    private alias Points=extern(C) int function(void*,int,OrbPoint*,int);
    private alias Results=extern(C) int function(void*,uint*,int);
    private Stage stage;
    private Pair pair;
    private Points points;
    private Results results;
    private int[2] limits;
    private NativePlugin plugin;
    private void* session;
    private Release release;
    private alias FFT32=extern(C) int function(void*,float*,int,int,int);
    private FFT32 single,staged;
    private void* resident;
    private int residentW,residentH;
    private Transform transform;
    private Detect detect;
    private Nearest nearest;
    private uint[] indices;
    static assert(OrbPoint.sizeof==64 && OrbPoint.bits.offsetof==32 && SpectrumValue.sizeof==16);

    this(string library){
        plugin=new NativePlugin(library);
        scope(failure)plugin.close();
        release=plugin.symbol!Release("kiri_accel_close");
        single=plugin.symbol!FFT32("kiri_fft32");
        transform=plugin.symbol!Transform("kiri_transform");
        detect=plugin.symbol!Detect("kiri_orb");
        nearest=plugin.symbol!Nearest("kiri_nearest");
        stage=plugin.symbol!Stage("kiri_orb_stage");
        pair=plugin.symbol!Pair("kiri_orb_pair");
        points=plugin.symbol!Points("kiri_orb_points");
        results=plugin.symbol!Results("kiri_orb_results");
        session=plugin.symbol!Open("kiri_accel_open")();
        enforce(session !is null);
    }
    void close(){
        if(resident !is null)release(resident);
        resident=null;
        if(session !is null)release(session);
        session=null;plugin.close();
    }
    void stageSpectrum(float[] samples,int w,int h){
        enforce(session && w>0 && h>0 && long(w)*h<=(1<<26) && samples.length==2L*w*h);
        if(!resident){
            staged=plugin.symbol!FFT32("kiri_spectrum");
            resident=plugin.symbol!Open("kiri_accel_open")();
            enforce(resident !is null);
        }
        residentW=0;
        enforce(!staged(resident,samples.ptr,w,h,0),"CUDA FFT upload failed");
        residentW=w;residentH=h;
    }
    void residentFFT(bool inverse=false){
        enforce(resident && residentW);
        scope(failure)residentW=0;
        enforce(!staged(resident,null,residentW,residentH,inverse?2:1),"CUDA resident FFT failed");
    }
    /// Multiply unshifted complex bins by a Gaussian or its complement.
    /// Sigma is measured in cycles per pixel. Call after residentFFT().
    void frequencyFilter(float sigma,bool highPass=false){
        applyGain(sigma,highPass?1:0);
    }
    /// Unit amount unsharp masking in the unshifted spectrum.
    void frequencySharpen(float sigma){applyGain(sigma,2);}
    void frequencyBand(float lower,float upper){
        enforce(lower>=1e-6f && lower<upper && upper<=1);
        enforce(resident && residentW);
        alias Band=extern(C) int function(void*,float,float);
        enforce(!plugin.symbol!Band("kiri_band")(resident,.5f/(lower*lower),.5f/(upper*upper)));
    }
    private void applyGain(float sigma,int mode){
        enforce(sigma>=1e-6f && sigma<=1.0f,"Expected sigma in [1e-6,1]");
        float scale=0.5f/(sigma*sigma);
        enforce(resident && residentW);
        alias Gain=extern(C) int function(void*,float,int);
        enforce(!plugin.symbol!Gain("kiri_frequency")(resident,scale,mode),"CUDA frequency filter failed");
    }
    void readSpectrum(float[] samples){
        enforce(resident && residentW && samples.length==2L*residentW*residentH);
        enforce(!staged(resident,samples.ptr,residentW,residentH,3),"CUDA FFT download failed");
    }
    void fft2InPlace(SpectrumValue[] data,int w,int h,bool inverse=false){
        enforce(session && w>0 && h>0 && long(w)*h==data.length);
        enforce(!transform(session,data.ptr,w,h,0,inverse),"cuFFT failed");
    }
    /// Interleaved real/imaginary components in row-major order.
    void fft32InPlace(float[] pairs,int w,int h,bool inverse=false){
        enforce(session && w>0 && h>0 && long(w)*h*2==pairs.length);
        enforce(!single(session,pairs.ptr,w,h,inverse),"Single precision cuFFT failed");
    }
    Mat64f dct2(const Mat64f src,bool inverse=false){
        enforce(session && !src.empty && src.channels==1);
        auto dst=src.clone();
        enforce(!transform(session,dst.pixels.ptr,dst.width,dst.height,1,inverse),"CUDA DCT failed");
        return dst;
    }
    private void stageInput(int slot,const(void)* src,int pitch,int w,int h,int limit,int levels,int threshold,bool device){
        enforce(session && (slot==0 || slot==1) && src && w>0 && h>0 && pitch>=w);
        enforce(!stage(session,slot,src,pitch,w,h,limit,levels,threshold,pattern.ptr,device),"ORB staging failed");
        limits[slot]=limit;
    }
    void stageOrb(int slot,const Mat8 src,int limit=500,int levels=4,int threshold=20){
        enforce(!src.empty && src.channels==1 && src.stride<=int.max);
        stageInput(slot,src.row(0).ptr,cast(int)src.stride,src.width,src.height,limit,levels,threshold,false);
    }
    /// Device pointer on the current CUDA context. Keep alive through completion.
    void stageDeviceOrb(int slot,const(void)* src,int pitch,int w,int h,int limit=500,int levels=4,int threshold=20){
        stageInput(slot,src,pitch,w,h,limit,levels,threshold,true);
    }

    auto trackOrb(T)(const Mat8 first,T ctx,int limit=500,int levels=4,int threshold=20){
        import kiriscope.compute : ResidentLK;
        enforce(limit>0 && limit<=4096 && session !is null);
        stageOrb(0,first,limit,levels,threshold);
        alias Seed=extern(C) int function(void*,void*,uint,int);
        auto seed=plugin.symbol!Seed("kiri_seed_flow");
        int n=seed(session,null,0,0);
        enforce(n>=0 && n<=limit,"CUDA ORB count");
        if(!n)return cast(ResidentLK)null;
        return new ResidentLK(ctx,first.width,first.height,n,(void* dst){
            enforce(dst && !seed(session,dst,n,first.width*first.height),"CUDA LK handoff");
        });
    }
    void pairOrb(int maxDistance=64){
        enforce(session && !pair(session,maxDistance),"Stage both ORB slots before pairing");
    }
    OrbPoint[] readPoints(int slot){
        enforce(session && (slot==0 || slot==1) && limits[slot]>0);
        auto data=new OrbPoint[limits[slot]];
        int n=points(session,slot,data.ptr,limits[slot]);
        enforce(n>=0 && n<=data.length);
        return data[0..n];
    }
    BinaryMatch[] readMatches(){
        enforce(session && limits[0]>0);
        auto data=new uint[2*limits[0]];
        int n=results(session,data.ptr,limits[0]);
        enforce(n>=0 && n<=limits[0],"Call pairOrb first");
        auto matches=new BinaryMatch[n];
        foreach(i,ref m;matches)m=BinaryMatch(data[2*i],data[2*i+1]&65535,cast(int)(data[2*i+1]>>16));
        return matches;
    }
    OrbPoint[] detectOrb(Mat8 src,int limit=500,int levels=4,int threshold=20){
        enforce(session && !src.empty && src.channels==1 && limit>0 && limit<=65535);
        if(!src.continuous)src=src.clone();
        auto pts=new OrbPoint[limit];
        limits[0]=limit;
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

/// Two queued RGB(A)8 frames, one ordered Gaussian/temporal history.
/// Source storage can be reused immediately. Receive in submission order.
final class CudaVideoQueue {
    private alias Open=extern(C) void* function(int,int,int,int,const(float)*);
    private alias Submit=extern(C) int function(void*,const(ubyte)*,int);
    private alias Receive=extern(C) int function(void*,ubyte*,int);
    private alias Release=extern(C) void function(void*);
    private NativePlugin dll;
    private Submit send;
    private Receive take;
    private Release release;
    private void* queue;
    private size_t bytes;
    private uint count;
    uint pending() const {return count;}
    this(string library,int w,int h,int channels=4,double sigma=1){
        import std.math : exp,ceil;
        enforce(w>0 && h>0 && long(w)*h<=(1<<25) && (channels==3 || channels==4));
        enforce(sigma>0 && ceil(3*sigma)<=32);
        int r=cast(int)ceil(3*sigma);
        float[33] weights;
        weights[0]=1;
        double sum=1;
        foreach(i;1..r+1){
            auto v=exp(-.5*(i/sigma)^^2);
            weights[i]=cast(float)v;
            sum+=2*v;
        }
        foreach(ref v;weights[0..r+1])v=cast(float)(v/sum);
        bytes=size_t(w)*h*channels;
        dll=new NativePlugin(library);
        scope(failure)dll.close();
        send=dll.symbol!Submit("kiri_queue_submit");
        take=dll.symbol!Receive("kiri_queue_receive");
        release=dll.symbol!Release("kiri_queue_close");
        queue=dll.symbol!Open("kiri_queue_open")(w,h,channels,r,weights.ptr);
        enforce(queue !is null,"CUDA queue allocation failed");
    }
    void submit(const(ubyte)[] frame,int weight=64,bool cut=false){
        enforce(queue && frame.length==bytes && count<2 && weight>=0 && weight<=256);
        if(send(queue,frame.ptr,cut?-1:weight)){close();throw new Exception("CUDA submission failed");}
        count++;
    }
    bool receive(ubyte[] frame,bool wait=true){
        enforce(queue && count && frame.length==bytes);
        int rc=take(queue,frame.ptr,wait);
        if(rc==1)return false;
        if(rc){close();throw new Exception("CUDA readback failed");}
        count--;
        return true;
    }
    /// Direct DMA with a single completion wait. Keep the pinned batch for reuse.
    void process(CudaPinnedBatch batch,int weight=64,bool cut=false){
        enforce(queue && !count && batch !is null && batch.ptr && batch.stride==bytes &&
                weight>=0 && weight<=256);
        alias Run=extern(C) int function(void*,const(ubyte)*,ubyte*,int,int,int);
        if(dll.symbol!Run("kiri_video_batch")(queue,batch.input.ptr,batch.output.ptr,batch.frames,weight,cut)){
            close();throw new Exception("CUDA batch processing failed");
        }
    }
    void close(){
        if(!queue)return;
        release(queue);queue=null;count=0;dll.close();
    }
}

/// Page-locked packed bytes. Do not retain the slices after close().
final class CudaPinnedBatch {
    private NativePlugin dll;
    private alias Release=extern(C) void function(ubyte*);
    private Release release;
    private ubyte* ptr;
    private size_t stride;
    private int frames;
    this(string library,size_t frameBytes,int count){
        enforce(count>0 && frameBytes && frameBytes<=size_t.max/2/count);
        stride=frameBytes;frames=count;
        dll=new NativePlugin(library);
        scope(failure)dll.close();
        alias Pin=extern(C) ubyte* function(size_t);
        release=dll.symbol!Release("kiri_video_unpin");
        ptr=dll.symbol!Pin("kiri_video_pin")(2*stride*count);
        enforce(ptr !is null,"Cannot allocate pinned video batch");
    }
    ubyte[] input(){enforce(ptr);return ptr[0..stride*frames];}
    ubyte[] output(){enforce(ptr);return ptr[stride*frames..2*stride*frames];}
    void close(){
        if(!ptr)return;
        release(ptr);ptr=null;dll.close();
    }
}
