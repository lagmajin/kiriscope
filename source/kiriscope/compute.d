module kiriscope.compute;

import kiriscope.mat : Mat8;

import kiriscope.studiofx : StudioWhite,StudioBlend;
import kiriscope : Image, Point, Kalman2D, TemplateMatch, FlowResult;
import std.math : isFinite, abs;
import std.exception : enforce;
import std.string : fromStringz, toStringz;

enum Backend { cpu, vulkan, directX12, cuda }

version (Windows) {
    import core.sys.windows.windows : LoadLibraryW, GetProcAddress, FreeLibrary, HMODULE;
    import std.utf : toUTF16z;
} else {
    import core.sys.posix.dlfcn;
}


private enum Op : uint { create, destroy, allocate, free, upload, dispatch, download, parallax, sequenceMatch, streamMatch, writeSlot, fusedPatch, studio, vision, deviceAddress }
private struct Request {
    Op op;
    uint w, h, sobel, level;
    void* src, dst;
    uint* host;
    char[512] error = 0;
}
private alias Run = extern(C) int function(void**, Request*);
private struct Slot { void* ptr; size_t capacity; bool busy; }
private enum Kind { input, gray, edges, threshold, curve, gaussian }
private class Node {
    Node parent;
    Kind kind;
    uint w, h, children;
    ubyte level;
    ubyte[] table;
    Image cpu;
    void* buffer;
    bool ready;
}
struct Stats {
    ulong allocations, reuses, uploads, dispatches, downloads, reservedBytes;
}


/// Synchronous, single-threaded execution context. Load only trusted libraries.
final class Context {
    private struct Job {
        int op, n, w, h, radius, extra;
        double threshold, margin;
        const(ubyte)* a, b;
        const(Point)* points, centers;
        double* output;
        void* scratch;
        size_t capacity;
        char[512] error = 0;
    }
    private alias Track = extern(C) int function(void*, Job*);
    private Track track;
    private alias CurveRun = extern(C) int function(void*,Request*,const(ubyte)*);
    private CurveRun curveRun;

    private void submit(ref Job job) {
        enforce(!closed && track !is null, "Tracking requires a CUDA tracking library");
        size_t pixels = size_t(job.w)*job.h;
        size_t size = 96 + size_t(job.n)*72;
        if (job.op == 1) size += 2*pixels + 8*size_t(job.n)*(2*job.radius+1)^^2;
        if (job.op == 2) size += 4*pixels;
        job.capacity = (size+3) & ~size_t(3);
        job.scratch = acquire(cast(uint)(job.capacity/4),1);
        scope(exit) foreach (ref slot; pool) if (slot.ptr == job.scratch) slot.busy = false;
        auto status = track(device,&job);
        enforce(status == 0, job.error.ptr.fromStringz.idup);
    }

    /// Predict all states and optionally correct with finite observations.
    /// A nonfinite coordinate indicates an occluded point.
    void kalmanStep(Kalman2D[] states, const(Point)[] observations = null) {
        static assert(Kalman2D.sizeof == 56 && Point.sizeof == 16);
        enforce(states.length && states.length <= (1u<<20) &&
                (!observations.length || observations.length == states.length), "Invalid batch");
        Job j;
        j.n = cast(int)states.length;
        j.points = observations.length ? observations.ptr : null;
        j.output = cast(double*)states.ptr;
        submit(j);
    }

    private double[] imageJob(ref Job j, const Image previous, const Image current,
                              const(Point)[] points) {
        enforce(previous.width == current.width && previous.height == current.height &&
                previous.width && previous.height && previous.width <= (1u<<25)/previous.height,
                "Expected equal nonempty tracking images up to 32M pixels");
        enforce(points.length && points.length <= (1u<<20), "Invalid point count");
        foreach (p; points)
            enforce(isFinite(p.x) && isFinite(p.y) && abs(p.x)<1e8 && abs(p.y)<1e8,
                    "Invalid tracking coordinate");
        const a = previous.channels == 1 ? previous : previous.gray();
        const b = current.channels == 1 ? current : current.gray();
        auto data = new double[points.length*5];
        j.w = a.width;
        j.h = a.height;
        j.a = a.pixels.ptr;
        j.b = b.pixels.ptr;
        j.n = cast(int)points.length;
        j.points = points.ptr;
        j.output = data.ptr;
        submit(j);
        return data;
    }

    TemplateMatch[] matchTemplates(const Image previous, const Image current,
                                   const(Point)[] anchors, const(Point)[] centers,
                                   int radius = 48, int half = 10,
                                   double threshold = 0.8, double margin = 0.08) {
        enforce(radius >= 0 && radius <= 64 && half >= 1 && half <= 63 &&
                threshold >= -1 && threshold <= 1 && margin >= 0 && margin <= 2 &&
                anchors.length == centers.length &&
                anchors.length <= (1u<<26)/((2*radius+1)^^2), "Invalid template parameters");
        foreach (p; centers)
            enforce(isFinite(p.x) && isFinite(p.y) && abs(p.x)<1e8 && abs(p.y)<1e8,
                    "Invalid search center");
        Job j;
        j.op = 1;
        j.radius = radius;
        j.extra = half;
        j.threshold = threshold;
        j.margin = margin;
        j.centers = centers.ptr;
        auto data = imageJob(j,previous,current,anchors);
        auto results = new TemplateMatch[anchors.length];
        foreach (i,ref m; results) {
            size_t k = 5*i;
            m = TemplateMatch(Point(data[k],data[k+1]),data[k+2],data[k+3],data[k+4]!=0);
        }
        return results;
    }

    FlowResult[] opticalFlow(const Image previous, const Image current,
                             const(Point)[] points, int radius = 7, int levels = 2,
                             double maxError = 1) {
        enforce(radius >= 1 && radius <= 7 && levels >= 0 && levels <= 15 &&
                isFinite(maxError) && maxError >= 0, "Invalid CUDA flow parameters");
        Job j;
        j.op = 2;
        j.radius = radius;
        j.extra = levels;
        j.threshold = maxError;
        auto data = imageJob(j,previous,current,points);
        auto results = new FlowResult[points.length];
        foreach (i,ref f; results) {
            size_t k = 5*i;
            f = FlowResult(Point(data[k],data[k+1]),data[k+2],data[k+4]!=0);
        }
        return results;
    }

    private Backend activeBackend;
    private VideoRun videoRun;
    VideoPipeline video(uint width, uint height, uint channels = 4) {
        return new VideoPipeline(this,width,height,channels);
    }
    private Run run;
    private bool closed;
    private void* device;
    private Slot[] pool;
    private ulong generation;
    private Stats counters;
    Stats stats() const { return counters; }
    version (Windows) private HMODULE handle;
    else private void* handle;

    private this() {}

    static Context open(Backend backend, string library = null) {
        auto ctx = new Context;
        ctx.activeBackend=backend;
        if (backend == Backend.cpu) return ctx;
        import std.path : absolutePath;
        import std.algorithm : canFind;
        enforce(library.length && !library.canFind(cast(char)0),
                "Provide the backend library path");
        auto path = absolutePath(library);
        enforce(backend <= Backend.cuda, "Invalid backend");
        auto symbol = "kiriscope_v2_" ~ backendNames[backend];
        version (Windows) {
            ctx.handle = LoadLibraryW(path.toUTF16z);
            enforce(ctx.handle !is null, "Cannot load " ~ path);
            ctx.run = cast(Run)GetProcAddress(ctx.handle, symbol.toStringz);
        } else {
            ctx.handle = dlopen(path.toStringz, RTLD_NOW | RTLD_LOCAL);
            enforce(ctx.handle !is null, "Cannot load " ~ path ~ ": " ~ dlerror().fromStringz.idup);
            ctx.run = cast(Run)dlsym(ctx.handle, symbol.toStringz);
        }
        if (backend == Backend.cuda) {
            version (Windows) ctx.track = cast(Track)GetProcAddress(ctx.handle, "kiriscope_tracking_v1");
            else ctx.track = cast(Track)dlsym(ctx.handle, "kiriscope_tracking_v1");
        }
        if (backend == Backend.cuda) {
            version (Windows) ctx.curveRun = cast(CurveRun)GetProcAddress(ctx.handle, "kiriscope_curve_v1");
            else ctx.curveRun = cast(CurveRun)dlsym(ctx.handle, "kiriscope_curve_v1");
        }
        version (Windows) ctx.videoRun = cast(VideoRun)GetProcAddress(ctx.handle, "kiriscope_video_v1");
        else ctx.videoRun = cast(VideoRun)dlsym(ctx.handle, "kiriscope_video_v1");
        if (!ctx.run) {
            ctx.close();
            throw new Exception("Missing entry point " ~ symbol);
        }
        scope(failure) ctx.close();
        ctx.call(Request(Op.create));
        return ctx;
    }

    private enum backendNames = ["cpu", "vulkan", "dx12", "cuda"];

    private void* call(Request r) {
        auto code = run(&device, &r);
        enforce(code == 0, r.error.ptr.fromStringz.idup);
        return r.dst;
    }

    /// Synchronous sparse patch matching on Vulkan or DirectX 12.
    void parallax(const(ubyte)[] prev,const(ubyte)[] cur,int width,int[4][] rows){
        import core.stdc.string : memcpy;
        enforce(!closed&&run !is null&&track is null&&width>=15&&prev.length==cur.length&&
                cur.length%width==0&&cur.length/width>=15&&cur.length<=int.max-3&&rows.length<=65535);
        if(!rows.length)return;
        uint plane=cast(uint)((cur.length+3)/4);
        uint words=2+2*plane+4*cast(uint)rows.length;
        auto packed=new uint[words];
        packed[0]=width;packed[1]=cast(uint)(cur.length/width);
        memcpy(packed.ptr+2,prev.ptr,prev.length);
        memcpy(packed.ptr+2+plane,cur.ptr,cur.length);
        memcpy(packed.ptr+2+2*plane,rows.ptr,rows.length*16);
        submitPatches(packed,rows,Op.parallax);
    }

    /// Upload each gray frame once. Group rows by adjacent pair, equal counts per pair.
    void residentParallax(const(ubyte)[] frames,int width,int height,int[4][] rows){
        import core.stdc.string : memcpy;
        enforce(!closed&&run !is null&&track is null&&width>=15&&height>=15);
        size_t n=size_t(width)*height;
        enforce(n<=int.max-3&&frames.length%n==0&&frames.length/n>=2&&frames.length<=128*1024*1024);
        uint count=cast(uint)(frames.length/n);
        enforce(rows.length&&rows.length<=65535&&rows.length%(count-1)==0);
        uint plane=cast(uint)((n+3)/4);
        auto packed=new uint[4+plane*count+4*rows.length];
        packed[0]=width;packed[1]=height;packed[2]=count;packed[3]=cast(uint)(rows.length/(count-1));
        foreach(t;0..count)memcpy(packed.ptr+4+t*plane,frames.ptr+t*n,n);
        memcpy(packed.ptr+4+plane*count,rows.ptr,rows.length*16);
        submitPatches(packed,rows,Op.sequenceMatch);
    }
    /// One input upload per frame. reset() invalidates the returned stream.
    final class PatchStream {
        private uint width,height,points,words,plane;
        private void* frames,output;
        private ulong epoch,index;
        private uint[] host;
        private this(uint w,uint h,uint count){
            enforce(!closed&&run !is null&&track is null&&w>=15&&w<=65535&&h>=15&&
                    ulong(w)*h<=60000000&&count>0&&count<=65535);
            width=w;height=h;points=count;plane=(w*h+3)/4;
            words=2+plane+4*count;epoch=generation;
            frames=acquire(2*words,1);output=acquire(2*words,1);
            host=new uint[words];
        }
        bool push(const(ubyte)[] gray,int[4][] rows,bool fused=false){
            import core.stdc.string : memcpy;
            enforce(!closed&&epoch==generation&&gray.length==width*height&&rows.length==points);
            host[0]=width|cast(uint)((index/2)%2)<<16;
            host[1]=height;
            memcpy(host.ptr+2,gray.ptr,gray.length);
            memcpy(host.ptr+2+plane,rows.ptr,rows.length*16);
            if(fused&&index){
                call(Request(Op.fusedPatch,words,1,cast(uint)(index%2),points,frames,output,host.ptr));
                index++;counters.uploads++;
            }else{
                call(Request(Op.writeSlot,words,1,0,cast(uint)(index%2)*words,null,frames,host.ptr));
                counters.uploads++;
                if(!index++){return false;}
                call(Request(Op.streamMatch,words*2,1,4,points,frames,output));
                call(Request(Op.download,points*2,1,0,0,output,null,host.ptr));
            }
            foreach(i,ref row;rows){row[2]=cast(int)host[2*i];row[3]=cast(int)host[2*i+1];}
            counters.dispatches++;counters.downloads++;
            return true;
        }
        void restart(){index=0;}
    }
    PatchStream patchStream(uint w,uint h,uint count){return new PatchStream(w,h,count);}
    /// 11x11 sparse LK, up to four pyramid levels, forward/backward validation.
    FlowResult[] planeFlow(const Image previous,const Image current,const(Point)[] points,double maxError=1.5){
        import kiriscope.tracking : pyramid;
        import core.stdc.string : memcpy;
        import std.algorithm : max;
        enforce(!closed && run !is null && points.length<=65535 && isFinite(maxError) && maxError>=0);
        enforce(previous.width==current.width && previous.height==current.height &&
                previous.width>=14 && previous.height>=14 &&
                cast(ulong)previous.width*previous.height<=1u<<26);
        if(!points.length)return null;
        auto a=pyramid(previous,3,5),b=pyramid(current,3,5);
        size_t words=20+points.length*2;
        foreach(im;a)words+=2*((im.pixels.length+3)/4);
        auto data=studioBuffer(max(words,points.length*4));
        data[0]=cast(uint)points.length;data[1]=cast(uint)a.length;
        auto packed=cast(float[])data[];
        foreach(i,p;points){
            enforce(isFinite(p.x)&&isFinite(p.y)&&abs(p.x)<1e8&&abs(p.y)<1e8);
            packed[20+2*i]=cast(float)p.x;packed[21+2*i]=cast(float)p.y;
        }
        uint offset=20+2*data[0];
        foreach(i,im;a){
            auto k=4+4*i;
            data[k]=im.width;data[k+1]=im.height;
            foreach(j,frame;[im,b[i]]){
                data[k+2+j]=offset;
                memcpy(data.ptr+offset,frame.pixels.ptr,frame.pixels.length);
                offset+=cast(uint)((frame.pixels.length+3)/4);
            }
        }
        auto output=new float[points.length*4];
        studioDispatch(data,output,8);
        auto result=new FlowResult[points.length];
        foreach(i,ref r;result){
            auto k=4*i;
            r.position=points[i];
            if(output[k+3]!=1)continue;
            r.roundTripError=output[k+2];
            if(r.roundTripError<=maxError && isFinite(output[k]) && isFinite(output[k+1]))
                r=FlowResult(Point(output[k],output[k+1]),r.roundTripError,true);
        }
        return result;
    }

    private void studioDispatch(uint[] data,float[] output,uint kind){
        enforce(!closed && run !is null && data[0]<=65535*256 && output.length<=data.length);
        uint words=cast(uint)data.length;
        auto a=acquire(words,1);
        scope(exit)foreach(ref slot;pool)if(slot.ptr==a)slot.busy=false;
        auto b=acquire(words,1);
        scope(exit)foreach(ref slot;pool)if(slot.ptr==b)slot.busy=false;
        call(Request(Op.upload,words,1,0,0,null,a,data.ptr));
        call(Request(Op.studio,words,1,kind,kind==8?data[0]:(data[0]+255)/256,a,b));
        call(Request(Op.download,cast(uint)output.length,1,0,0,b,null,cast(uint*)output.ptr));
        counters.uploads++;counters.dispatches++;counters.downloads++;
    }
    /// 15 rotations/scales per normalized 7x7 feature. One score per pair.
    package float[] recoveryMatches(const(float)[] keys,const(float)[] targets){
        import std.algorithm : max;
        enforce(keys.length && keys.length%735==0 && keys.length<=96*735 &&
                targets.length && targets.length%49==0 && targets.length<=240*49);
        uint cols=cast(uint)(targets.length/49),n=cast(uint)(keys.length/735)*cols;
        auto data=studioBuffer(max(n,4+keys.length+targets.length));
        data[0]=n;data[1]=cols;data[2]=cast(uint)keys.length;
        auto f=cast(float[])data;
        f[4..4+keys.length]=keys[];
        foreach(i;0..cols)foreach(k;0..49)f[4+keys.length+k*cols+i]=targets[49*i+k];
        auto scores=new float[n];
        studioDispatch(data,scores,15);
        return scores;
    }
    package float[] recoveryGrid(const Image image,const(float)[] pattern,uint cols,uint rows){
        import std.algorithm : max;
        import core.stdc.string : memcpy;
        enforce(cols && rows && cast(ulong)cols*rows<=65535*256 &&
            image.channels==1 && image.pixels.length<=1u<<26 && pattern.length==192);
        auto data=studioBuffer(max(cols*rows,196+(image.pixels.length+3)/4));
        data[0]=cols*rows;data[1]=cols;data[2]=image.width;data[3]=image.height;
        (cast(float[])data)[4..196]=pattern[];
        memcpy(data.ptr+196,image.pixels.ptr,image.pixels.length);
        auto scores=new float[cols*rows];
        studioDispatch(data,scores,16);
        return scores;
    }
    private uint[] studioInput;
    private uint[] studioBuffer(size_t n){
        if(studioInput.length<n)studioInput.length=n;
        return studioInput[0..n];
    }
    void planeScores(const(ubyte)[] gray,int w,float[] scores){
        import core.stdc.string : memcpy;
        enforce(w>=5 && gray.length%w==0 && gray.length/w>=5 &&
                gray.length<=65535*256 && scores.length==gray.length);
        auto data=studioBuffer(gray.length);
        data[0]=cast(uint)gray.length; data[1]=w;
        memcpy(data.ptr+2,gray.ptr,gray.length);
        studioDispatch(data,scores,5);
    }
    void gradeComposite(const(float)[] base,const(float)[] top,float[] dst,
                        StudioWhite white,StudioBlend mode,float opacity){
        import core.stdc.string : memcpy;
        import std.algorithm : clamp;
        enforce(base.length && base.length%4==0 && base.length==top.length &&
                top.length==dst.length && dst.length/4<=65535*256 && isFinite(opacity));
        if(mode!=StudioBlend.normal && mode!=StudioBlend.multiply && mode!=StudioBlend.screen){
            auto layer=new ResidentGrade(this,cast(uint)(base.length/4));
            scope(exit)releasePair(layer.bg,layer.fg);
            layer.configure(mode,clamp(opacity,0f,1f),&white);
            layer.base(base);layer.foreground(top);layer.apply();layer.download(dst);
            return;
        }
        auto data=studioBuffer(8+2*dst.length);
        data[0]=cast(uint)(dst.length/4);
        auto params=cast(float[])data[1..7];
        params[0..3]=white.gain[];
        params[3]=white.tint;params[4]=white.brightness;params[5]=clamp(opacity,0f,1f);
        data[7]=mode;
        memcpy(data.ptr+8,base.ptr,base.length*4);
        memcpy(data.ptr+8+base.length,top.ptr,top.length*4);
        studioDispatch(data,dst,6);
    }

    private void releasePair(void* a,void* b){
        foreach(ref slot;pool)if(slot.ptr==a||slot.ptr==b)slot.busy=false;
    }
    /// Independent image pair. For sequences, reuse ResidentLK directly.
    FlowResult[] pyramidFlow(const Image a,const Image b,const(Point)[] points){
        enforce(a.width==b.width && a.height==b.height && a.channels==1 && b.channels==1);
        if(!points.length)return null;
        auto stream=new ResidentLK(this,a.width,a.height,points);
        scope(exit)releasePair(stream.packed,stream.work);
        stream.start(a.pixels);
        stream.advance(b.pixels,false);
        auto result=new FlowResult[points.length];
        stream.download(result);
        return result;
    }

    private void submitPatches(uint[] packed,int[4][] rows,Op op){
        uint words=cast(uint)packed.length;
        auto a=acquire(words,1);
        scope(exit)foreach(ref slot;pool)if(slot.ptr==a)slot.busy=false;
        auto b=acquire(words,1);
        scope(exit)foreach(ref slot;pool)if(slot.ptr==b)slot.busy=false;
        call(Request(Op.upload,words,1,0,0,null,a,packed.ptr));
        call(Request(op,words,1,2,cast(uint)rows.length,a,b));
        call(Request(Op.download,cast(uint)rows.length*2,1,0,0,b,null,packed.ptr));
        foreach(i,ref r;rows){
            r[2]=cast(int)packed[2*i];r[3]=cast(int)packed[2*i+1];
        }
        counters.uploads++;counters.dispatches++;counters.downloads++;
    }
    package struct VisionStep {uint op,width,height,param;}
    private void* orbInput,orbStorage,orbResults;
    private size_t orbSize;
    package void orbUpload(uint[] data,uint words){
        enforce(!closed && data.length && words<=(1u<<25) && data.length<=words);
        if(orbSize!=words){
            reset();
            orbInput=acquire(cast(uint)data.length,1);
            orbStorage=acquire(words,1);
            orbResults=acquire(16400,1);
            orbSize=words;
        }
        call(Request(Op.upload,cast(uint)data.length,1,0,0,null,orbInput,data.ptr));
    }
    package void orbDispatch(uint op,uint width,uint height,uint param){
        enforce(!closed && orbSize && ((op>=29 && op<=37) || op==39 || op==40 || op==42 || op==43));
        if(op==36 || op==37 || op==40)call(Request(Op.vision,width,height,op,param,orbStorage,orbResults));
        else call(Request(Op.vision,width,height,op,param,orbInput,orbStorage));
    }
    package void orbDownload(uint[] output,bool pairs=false){
        enforce(!closed && output.length && output.length<=(pairs?16400:orbSize));
        call(Request(Op.download,cast(uint)output.length,1,0,0,pairs?orbResults:orbStorage,null,output.ptr));
    }
    private void* frontSpectrum,backSpectrum;
    private uint spectrumWords;
    package void spectrumUpload(uint[] input,uint size){
        enforce(!closed && input.length && input.length<=size && size<=(1u<<25));
        spectrumWords=0;
        reset();
        frontSpectrum=acquire(size,1);
        backSpectrum=acquire(size,1);
        call(Request(Op.upload,cast(uint)input.length,1,0,0,null,frontSpectrum,input.ptr));
        spectrumWords=size;
    }
    package void spectrumApply(VisionStep[] steps){
        import std.algorithm : swap;
        enforce(!closed && spectrumWords);
        scope(failure)spectrumWords=0;
        foreach(step;steps){
            call(Request(Op.vision,step.width,step.height,step.op,step.param,frontSpectrum,backSpectrum));
            swap(frontSpectrum,backSpectrum);
        }
    }
    package void spectrumRead(uint[] output){
        enforce(!closed && output.length && output.length<=spectrumWords);
        call(Request(Op.download,cast(uint)output.length,1,0,0,frontSpectrum,null,output.ptr));
    }
    package void visionRun(uint[] input,uint[] output,VisionStep[] steps){
        import std.algorithm : max;
        auto size=max(input.length,output.length);
        enforce(size<=(1u<<25));
        spectrumUpload(input,cast(uint)size);
        spectrumApply(steps);
        spectrumRead(output);
    }
    private void* acquire(uint w, uint h) {
        size_t bytes = size_t(w) * h * 4;
        size_t best = pool.length;
        foreach (i, slot; pool)
            if (!slot.busy && slot.capacity >= bytes &&
                (best == pool.length || slot.capacity < pool[best].capacity))
                best = i;
        if (best < pool.length) {
            pool[best].busy = true;
            counters.reuses++;
            return pool[best].ptr;
        }
        auto ptr = call(Request(Op.allocate, w, h));
        pool ~= Slot(ptr, bytes, true);
        counters.allocations++;
        counters.reservedBytes += bytes;
        return ptr;
    }

    /// Invalidate all graph handles and recycle storage after synchronous work.
    void reset() {
        enforce(!closed, "Closed context");
        generation++;
        foreach (ref slot; pool) slot.busy = false;
    }

    /// Free unused device buffers without invalidating the active graph.
    void trim() {
        enforce(!closed, "Closed context");
        size_t keep;
        foreach (slot; pool) {
            if (slot.busy) pool[keep++] = slot;
            else {
                call(Request(Op.free, 0, 0, 0, 0, slot.ptr));
                counters.reservedBytes -= slot.capacity;
            }
        }
        pool.length = keep;
    }

    void close() {
        if (closed) return;
        reset();
        trim();
        if (device) call(Request(Op.destroy));
        closed = true;
        run = null;
        if (handle !is null) {
            version (Windows) FreeLibrary(handle);
            else dlclose(handle);
            handle = null;
        }
    }

    /// Transfer one byte per gray pixel, padded to a whole word.
    Pipeline uploadPackedGray(const Image image) {
        enforce(!closed && image.channels==1 && image.width && image.height);
        version(BigEndian) return upload(image);
        if(!run)return upload(image);
        auto n=new Node;
        auto w=n.w=image.width,h=n.h=image.height;
        enforce(w<=65535*16 && h<=65535*16 && w<=(1u<<25)/h);
        uint words=(w*h+3)/4;
        auto packed=new uint[words];
        (cast(ubyte[])packed)[0..w*h]=image.pixels[];
        auto tmp=acquire(w,h);
        scope(exit)foreach(ref slot;pool)if(slot.ptr==tmp)slot.busy=false;
        n.buffer=acquire(w,h);
        call(Request(Op.upload,words,1,0,0,null,tmp,packed.ptr));
        call(Request(Op.studio,w,h,20,0,tmp,n.buffer));
        counters.uploads++;counters.dispatches++;
        n.ready=true;
        return Pipeline(this,n,generation);
    }

    Pipeline upload(const Image image) {
        enforce(!closed && image.width && image.height, "Closed context or empty image");
        auto n = new Node;
        auto w = n.w = image.width, h = n.h = image.height;
        if (run) {
            enforce(w <= 65535*16 && h <= 65535*16 && w <= (1u<<25)/h, "GPU image too large");
            auto input = new uint[w*h];
            auto pixels = image.pixels;
            foreach (i, ref p; input) {
                if (image.channels == 1) p = pixels[i] * 0x010101u;
                else p = pixels[3*i] | (pixels[3*i+1]<<8) | (pixels[3*i+2]<<16);
            }
            n.buffer = acquire(w,h);
            call(Request(Op.upload,w,h,0,0,null,n.buffer,input.ptr));
            counters.uploads++;
        } else {
            n.cpu = Image(w,h,image.channels);
            n.cpu.pixels[] = image.pixels[];
        }
        n.ready = true;
        return Pipeline(this,n,generation);
    }

    /// Release unbranched intermediate results once consumed. An older handle
    /// can be requested again and will be recomputed from the nearest cache.
    bool recycleIntermediates;
    private void recycle(Node src){
        if(recycleIntermediates && run && src.parent && src.children==1){
            releasePair(src.buffer,null);
            src.buffer=null;
            src.ready=false;
        }
    }
    // Walk backwards to the nearest cached result, then execute in dependency order.
    private void evaluate(Node target) {
        Node[] path;
        for (auto n = target; !n.ready; n = n.parent) path ~= n;
        while (path.length) {
            auto src = path[$-1].parent;
            auto end = path.length;
            bool sobel;
            uint level = 256;
            if(path[$-1].kind==Kind.gaussian){
                auto blur=path[--end];
                bool edge=end && blur.children==1 && path[end-1].kind==Kind.edges;
                if(edge)--end;
                auto last=path[end];
                if(end && last.children==1 && path[end-1].kind==Kind.threshold){
                    last=path[--end];
                    level=last.level;
                }
                if(run){
                    auto tmp=acquire(last.w,last.h);
                    scope(exit)foreach(ref slot;pool)if(slot.ptr==tmp)slot.busy=false;
                    last.buffer=acquire(last.w,last.h);
                    call(Request(Op.studio,last.w,last.h,17,256,src.buffer,tmp));
                    call(Request(Op.studio,last.w,last.h,edge?19:18,level,tmp,last.buffer));
                    counters.dispatches+=2;
                }else{
                    last.cpu=src.cpu.gray.blur(1);
                    if(edge)last.cpu=last.cpu.edges;
                    if(level<256)last.cpu=last.cpu.threshold(cast(ubyte)level);
                }
                last.ready=true;
                recycle(src);
                path.length=end;
                continue;
            }
            // Compose exact byte mappings in order. Never cross a cached branch
            // or move a nonlinear operation ahead of a spatial filter.
            ubyte[256] lut = void;
            bool mapped;
            do {
                auto n = path[--end];
                if (n.kind == Kind.edges) sobel = true;
                if (n.kind == Kind.curve) {
                    if (!mapped) {
                        foreach (i,ref v; lut)
                            v = cast(ubyte)(level == 256 ? i : (i > level ? 255 : 0));
                    }
                    foreach (ref v; lut) v = n.table[v];
                    mapped = true;
                }
                if (n.kind == Kind.threshold) {
                    if (mapped) {
                        foreach (ref v; lut) v = v > n.level ? 255 : 0;
                    } else if (level == 256 || n.level == 255) level = n.level;
                }
                if (!end || n.children > 1 || path[end-1].kind==Kind.gaussian ||
                    (path[end-1].kind == Kind.edges && (sobel || mapped || level != 256))) break;
            } while (true);
            auto dst = path[end];
            if (run) {
                dst.buffer = acquire(dst.w,dst.h);
                auto r = Request(Op.dispatch,dst.w,dst.h,sobel,level,src.buffer,dst.buffer);
                if (mapped) {
                    auto code = curveRun(device,&r,lut.ptr);
                    enforce(code == 0,r.error.ptr.fromStringz.idup);
                } else call(r);
                counters.dispatches++;
            } else {
                dst.cpu = sobel ? src.cpu.edges() : src.cpu.gray();
                if (mapped) {
                    foreach (ref v; dst.cpu.pixels) v = lut[v];
                } else if (level < 256) dst.cpu = dst.cpu.threshold(cast(ubyte)level);
            }
            dst.ready = true;
            recycle(src);
            path.length = end;
        }
    }
}

struct Pipeline {
    private Context ctx;
    private Node node;
    private ulong generation;

    private void check() {
        enforce(ctx !is null && !ctx.closed && generation == ctx.generation, "Expired graph");
    }

    private Pipeline append(Kind kind, ubyte level = 0) {
        check();
        auto child = new Node;
        child.parent = node;
        child.kind = kind;
        child.level = level;
        child.w = node.w;
        child.h = node.h;
        node.children++;
        return Pipeline(ctx,child,generation);
    }

    Pipeline gray() { return append(Kind.gray); }
    /// Grayscale, Gaussian sigma 1, radius 3. Quantizes before the next filter.
    Pipeline gaussianBlur() { return append(Kind.gaussian); }
    Pipeline edges() { return append(Kind.edges); }
    Pipeline threshold(ubyte value) { return append(Kind.threshold,value); }

    /// Apply an 8-bit luminance lookup table. Adjacent tables are composed.
    Pipeline curve(const(ubyte)[] table) {
        check();
        enforce(table.length == 256, "A curve requires 256 values");
        enforce(!ctx.run || ctx.curveRun !is null, "Curves require CPU or CUDA curve support");
        auto child = append(Kind.curve);
        child.node.table = table.dup;
        return child;
    }

    /// Materialize this result without a host transfer.
    Pipeline execute() {
        check();
        ctx.evaluate(node);
        return this;
    }

    Image downloadPackedGray() {
        check();
        enforce(node.kind!=Kind.input);
        version(BigEndian) return download();
        if(!ctx.run)return download();
        execute();
        uint w=node.w,h=node.h,words=(w*h+3)/4;
        auto tmp=ctx.acquire(w,h);
        scope(exit)foreach(ref slot;ctx.pool)if(slot.ptr==tmp)slot.busy=false;
        auto packed=new uint[words];
        ctx.call(Request(Op.studio,w,h,21,0,node.buffer,tmp));
        ctx.call(Request(Op.download,words,1,0,0,tmp,null,packed.ptr));
        ctx.counters.dispatches++;ctx.counters.downloads++;
        auto dst=Image(w,h);
        dst.pixels[]=(cast(ubyte[])packed)[0..w*h];
        return dst;
    }

    Image download() {
        check();
        enforce(node.kind != Kind.input, "Expected an operation");
        execute();
        auto dst = Image(node.w,node.h);
        if (ctx.run) {
            auto output = new uint[node.w*node.h];
            ctx.call(Request(Op.download,node.w,node.h,0,0,node.buffer,null,output.ptr));
            ctx.counters.downloads++;
            foreach (i,p; output) dst.pixels[i] = cast(ubyte)p;
        } else dst.pixels[] = node.cpu.pixels[];
        return dst;
    }
}

/// Independent channel curves, indexed in R,G,B,A order. Start with identity().
struct ColorCurve {
    ubyte[256][4] map;
    static ColorCurve identity() {
        ColorCurve result;
        foreach (ref channel; result.map)
            foreach (i, ref v; channel) v = cast(ubyte)i;
        return result;
    }
}

private struct VideoJob {
    int op, w, h, channels;
    void* frame, scratch, history;
    ubyte* host;
    ColorCurve lut;
    int mapped, radius, straight, blend;
    float[33] weights;
    char[512] error = 0;
}
private alias VideoRun = extern(C) int function(void*,VideoJob*);

/// Single resident frame, reused until Context.reset or close.
final class VideoPipeline {
    private Context ctx;
    private ulong generation;
    private VideoJob job;
    private bool loaded, pendingBlur;
    private this(Context owner, uint w, uint h, uint channels) {
        enforce(!owner.closed && owner.videoRun !is null, "Video extension required");
        enforce(w && h && h <= 65535*8 && w <= (1u<<25)/h && (channels==3 || channels==4),
                "Expected packed RGB8 or RGBA8 up to 32M pixels");
        ctx = owner;
        generation = ctx.generation;
        job.w = w;
        job.h = h;
        job.channels = channels;
        job.frame = ctx.acquire(w,h);
    }
    private void checkFrame() {
        enforce(ctx !is null && !ctx.closed && generation == ctx.generation, "Expired video pipeline");
    }
    /// Return all persistent storage without invalidating sibling pipelines.
    void close(){
        if(ctx is null)return;
        if(!ctx.closed && generation==ctx.generation){
            ctx.releasePair(job.frame,job.history);
            if(job.scratch)ctx.releasePair(job.scratch,null);
        }
        ctx=null;
    }
    private void dispatch(int op) {
        bool transient=ctx.recycleIntermediates && !job.scratch && (op==3 || op==5 || op==6);
        if(transient)job.scratch=ctx.acquire(job.w*4,job.h);
        scope(exit)if(transient){
            ctx.releasePair(job.scratch,null);
            job.scratch=null;
        }
        job.op = op;
        auto code = ctx.videoRun(ctx.device,&job);
        enforce(code == 0, job.error.ptr.fromStringz.idup);
    }
    private void checkSize(size_t n) {
        checkFrame();
        enforce(n == size_t(job.w)*job.h*job.channels, "Wrong frame byte count");
    }
    private Mat8 stagingMat;

    /// Pitched views use a reusable staging image. Packed images pass through directly.
    VideoPipeline upload(const Mat8 image) {
        checkFrame();
        enforce(image.width==job.w && image.height==job.h && image.channels==job.channels,
                "Video frame shape mismatch");
        if(image.continuous)return upload(image.pixels);
        image.copyTo(stagingMat);
        return upload(stagingMat.pixels);
    }

    void downloadTo(ref Mat8 image) {
        checkFrame();
        enforce(loaded,"Upload a frame first");
        image.create(job.w,job.h,job.channels);
        if(image.continuous)download(image.pixels);
        else{
            stagingMat.create(job.w,job.h,job.channels);
            download(stagingMat.pixels);
            stagingMat.copyTo(image);
        }
    }

    VideoPipeline upload(const(ubyte)[] data) {
        checkSize(data.length);
        job.host = cast(ubyte*)data.ptr;
        scope(exit) job.host = null;
        dispatch(0);
        ctx.counters.uploads++;
        loaded = true;
        pendingBlur = false;
        job.mapped = 0;
        return this;
    }
    VideoPipeline curve(const ref ColorCurve next) {
        checkFrame();
        enforce(loaded, "Upload a frame first");
        if (pendingBlur) execute();
        if (!job.mapped) job.lut = next;
        else foreach (k, ref channel; job.lut.map)
            foreach (ref v; channel) v = next.map[k][v];
        job.mapped = 1;
        return this;
    }
    /// Separable Gaussian with replicated borders. Straight RGBA optionally
    /// uses premultiplied samples and returns straight color.
    VideoPipeline blur(double sigma = 1, bool straightAlpha = false) {
        import std.math : exp, ceil;
        checkFrame();
        enforce(loaded && sigma > 0 && ceil(3*sigma) <= 32, "Invalid frame or sigma");
        enforce(!straightAlpha || job.channels == 4, "Straight alpha requires RGBA");
        if (pendingBlur) execute();
        job.radius = cast(int)ceil(3*sigma);
        job.straight = straightAlpha;
        double sum = 1;
        job.weights[0] = 1;
        foreach (i; 1..job.radius+1) {
            auto value = exp(-0.5*(i/sigma)^^2);
            job.weights[i] = cast(float)value;
            sum += 2*value;
        }
        foreach (ref v; job.weights[0..job.radius+1]) v = cast(float)(v/sum);
        if (!ctx.recycleIntermediates && !job.scratch) job.scratch = ctx.acquire(job.w*4,job.h);
        pendingBlur = true;
        return this;
    }
    /// Blend with the previous output in byte space. Set cut on discontinuities.
    VideoPipeline temporal(int historyWeight = 64, bool cut = false) {
        return blendFrame(historyWeight,cut,null);
    }
    /// CUDA queues the final copy behind the blur without an intermediate wait.
    void temporalDownload(ubyte[] dst,int historyWeight=64,bool cut=false){
        checkSize(dst.length);
        if(ctx.activeBackend!=Backend.cuda || !pendingBlur){
            temporal(historyWeight,cut).download(dst);
            return;
        }
        blendFrame(historyWeight,cut,dst.ptr);
        ctx.counters.downloads++;
    }
    private VideoPipeline blendFrame(int historyWeight,bool cut,ubyte* dst){
        checkFrame();
        enforce(loaded && historyWeight >= 0 && historyWeight <= 256, "Invalid history blend");
        if (!job.history) {
            job.history = ctx.acquire(job.w,job.h);
            cut = true;
        }
        job.blend = cut ? -1 : historyWeight;
        job.host=dst;
        scope(exit)job.host=null;
        dispatch(dst ? 6 : pendingBlur ? 5 : 4);
        ctx.counters.dispatches += pendingBlur ? 2 : 1;
        pendingBlur = false;
        job.mapped = 0;
        return this;
    }
    VideoPipeline execute() {
        checkFrame();
        enforce(loaded, "Upload a frame first");
        if (pendingBlur) {
            dispatch(3);
            ctx.counters.dispatches += 2;
            job.mapped = 0;
            pendingBlur = false;
        } else if (job.mapped) {
            dispatch(2);
            ctx.counters.dispatches++;
            job.mapped = 0;
        }
        return this;
    }
    void download(ubyte[] data) {
        checkSize(data.length);
        execute();
        job.host = data.ptr;
        scope(exit) job.host = null;
        dispatch(1);
        ctx.counters.downloads++;
    }
}

/// Float RGBA device layers. Only upload or download crosses the image boundary.
final class ResidentGrade {
    import kiriscope.studiofx : StudioCurve,StudioWheels;
    private Context ctx;
    private ulong generation;
    private void* fg;
    private void* bg;
    private uint words;
    private uint[64] config;
    private bool hasBase,hasTop,configured;
    private uint[] staging;

    this(Context owner,uint pixels){
        enforce(owner !is null && !owner.closed && owner.run !is null && pixels>0 && pixels<=65535*256);
        ctx=owner;generation=ctx.generation;
        words=64+4*pixels;
        config[0]=pixels;
        fg=ctx.acquire(words,1);
        bg=ctx.acquire(words,1);
    }
    private void check(){
        enforce(!ctx.closed && generation==ctx.generation,"Expired resident grade");
    }
    void base(const(float)[] rgba){
        check();enforce(rgba.length==words-64);
        ctx.call(Request(Op.upload,words-64,1,0,0,null,bg,cast(uint*)rgba.ptr));
        ctx.counters.uploads++;
        hasBase=true;
    }
    void foreground(const(float)[] rgba){
        import core.stdc.string : memcpy;
        check();enforce(rgba.length==words-64);
        if(!staging.length)staging.length=words;
        staging[0..64]=config[];
        memcpy(staging.ptr+64,rgba.ptr,rgba.length*4);
        ctx.call(Request(Op.upload,words,1,0,0,null,fg,staging.ptr));
        ctx.counters.uploads++;
        hasTop=true;
    }
    void configure(StudioBlend mode,float opacity,StudioWhite* white=null,
                   StudioCurve curve=StudioCurve.init,StudioWheels* wheels=null){
        check();
        enforce(cast(uint)mode<=cast(uint)StudioBlend.silhouetteLuma);
        enforce(opacity>=0 && opacity<=1 && curve.points.length<=20);
        curve.validate();
        uint[64] next;
        auto p=cast(float[])next[];
        next[0]=config[0];p[6]=opacity;next[7]=mode;
        if(white){
            next[9]|=1;p[1..4]=white.gain[];p[4]=white.tint;p[5]=white.brightness;
        }
        if(wheels){
            foreach(g;wheels.gamma)enforce(g>0 && isFinite(g));
            next[9]|=2;p[10..13]=wheels.lift[];p[13..16]=wheels.gamma[];p[16..19]=wheels.gain[];
            p[19]=wheels.saturation;p[20]=wheels.contrast;p[21]=wheels.brightness;
        }
        next[8]=cast(uint)curve.points.length;
        foreach(i,q;curve.points){
            p[24+2*i]=cast(float)q.x;p[25+2*i]=cast(float)q.y;
            enforce(isFinite(p[24+2*i]) && isFinite(p[25+2*i]) && (!i||p[24+2*i]>p[22+2*i]));
        }
        // Alpha-only operations do not consume foreground RGB.
        if(mode==StudioBlend.stencilAlpha || mode==StudioBlend.silhouetteAlpha){
            next[8]=0;next[9]=0;
        }
        if(white && *white==StudioWhite.init)next[9]&=~1u;
        if(wheels && *wheels==StudioWheels.init)next[9]&=~2u;
        if(configured && config==next)return;
        if(hasTop){
            ctx.call(Request(Op.upload,64,1,0,0,null,fg,next.ptr));
            ctx.counters.uploads++;
        }
        config=next;
        configured=true;
    }
    void compose(StudioBlend mode,float opacity,StudioWhite* white=null,
                 StudioCurve curve=StudioCurve.init,StudioWheels* wheels=null){
        configure(mode,opacity,white,curve,wheels);
        apply();
    }
    void apply(){
        check();enforce(hasBase && hasTop && configured);
        ctx.call(Request(Op.studio,words,1,7,(config[0]+255)/256,fg,bg));
        ctx.counters.dispatches++;
    }
    void download(float[] rgba){
        check();enforce(hasBase && rgba.length==words-64);
        ctx.call(Request(Op.download,words-64,1,0,0,bg,null,cast(uint*)rgba.ptr));
        ctx.counters.downloads++;
    }
}

/// A rolling pair of 8-bit pyramids and sparse LK positions.
/// Context.reset invalidates the stream. Failed points keep their last position.
final class ResidentLK {
    private Context ctx;
    private ulong generation;
    private void* packed;
    private void* work;
    private uint words,count,width,height;
    private uint[] host;
    private bool ready;
    private bool paired;

    this(Context owner,uint w,uint h,const(Point)[] initial,bool twoPerGroup=false){
        import std.algorithm : max;
        enforce(owner !is null && !owner.closed && owner.run !is null);
        enforce(w>=14 && h>=14 && cast(ulong)w*h<=1u<<26 && initial.length && initial.length<=65535);
        ctx=owner;generation=ctx.generation;width=w;height=h;paired=twoPerGroup;
        setup(w,h,cast(uint)initial.length);
        resetPoints(initial);
    }
    // Only the count crosses the host boundary. The packed input starts
    // after the ORB pattern, and point coordinates occupy the first two words.
    package this(Context owner,uint w,uint h,uint n,void delegate(void*) seed=null){
        enforce(n && n<=4096 && owner !is null && !owner.closed && (seed ? owner.activeBackend==Backend.cuda : owner.orbSize!=0) && w>=33 && h>=33);
        ctx=owner;generation=ctx.generation;width=w;height=h;
        setup(w,h,n);
        scope(failure)ctx.releasePair(packed,work);
        ctx.call(Request(Op.upload,20,1,0,0,null,packed,host.ptr));
        if(seed)seed(ctx.call(Request(Op.deviceAddress,0,0,0,0,packed)));
        else {
            ctx.call(Request(Op.vision,n,1,49,0,ctx.orbStorage,packed));
            ctx.call(Request(Op.vision,(w*h+3)/4,1,50,host[6],ctx.orbInput,packed));
            ctx.counters.dispatches+=2;
        }
        ctx.counters.uploads++;
        if(host[1]>1){
            ctx.call(Request(Op.upload,20,1,0,0,null,work,host.ptr));
            ctx.counters.uploads++;
            buildLevels(1);
        }
        initialized=true;
    }
    uint length() const {return count;}
    void close(){
        if(ctx is null)return;
        if(!ctx.closed && ctx.generation==generation)ctx.releasePair(packed,work);
        ctx=null;
    }
    private void setup(uint w,uint h,uint n){
        import std.algorithm : max;
        count=n;
        host=new uint[20+max(2*count,(w*h+3)/4)];
        host[0]=count;
        words=20+2*count;
        foreach(i;0..4){
            if(w<14||h<14)break;
            host[1]++;
            int k=4+i*4;
            host[k]=w;host[k+1]=h;
            host[k+2]=words;words+=(w*h+3)/4;
            host[k+3]=words;words+=(w*h+3)/4;
            w=(w+1)/2;h=(h+1)/2;
        }
        words=max(words,count*4);
        packed=ctx.acquire(words,1);
        work=ctx.acquire(words,1);
    }
    private void check(){
        enforce(ctx !is null && !ctx.closed && ctx.generation==generation,"Expired LK stream");
    }
    void resetPoints(const(Point)[] points){
        check();enforce(points.length==count);
        auto xy=cast(float[])host[20..20+2*count];
        foreach(i,p;points){
            enforce(p.x>=0 && p.x<width && p.y>=0 && p.y<height);
            xy[2*i]=cast(float)p.x;xy[2*i+1]=cast(float)p.y;
        }
        ctx.call(Request(Op.upload,20+2*count,1,0,0,null,packed,host.ptr));
        ctx.counters.uploads++;
        ready=false;
    }
    private void dispatch(uint op,uint groups,bool reverse){
        ctx.call(Request(Op.studio,words,1,op,groups,reverse?work:packed,reverse?packed:work));
        ctx.counters.dispatches++;
    }
    private void build(const(ubyte)[] frame,uint slot){
        import core.stdc.string : memcpy;
        enforce(frame.length==width*height);
        host[3]=slot;
        memcpy(host.ptr+20,frame.ptr,frame.length);
        ctx.call(Request(Op.upload,20+(width*height+3)/4,1,0,0,null,work,host.ptr));
        ctx.counters.uploads++;
        buildLevels();
    }
    private void buildLevels(uint start=0){
        foreach(i;start..host[1]){
            auto k=4+4*i;
            dispatch(9+i,(host[k]*host[k+1]+1023)/1024,true);
        }
    }
    private bool initialized;
    void start(const(ubyte)[] first){
        check();build(first,0);ready=false;initialized=true;
    }
    void advance(const(ubyte)[] next,bool propagate=true){
        import std.algorithm : swap;
        check();enforce(initialized);
        build(next,1);
        dispatch(paired?13:8,paired?(count+1)/2:count,false);
        if(propagate)dispatch(14,(count+255)/256,true);
        foreach(i;0..host[1])swap(host[6+4*i],host[7+4*i]);
        ready=true;
    }
    // Before the next advance both pyramids still exist. Keep the last
    // accepted one as source and roll back any propagated point updates.
    package void rejectAdvance(const(Point)[] previous){
        import std.algorithm : swap;
        check();
        enforce(ready && previous.length==count);
        foreach(i;0..host[1])swap(host[6+4*i],host[7+4*i]);
        resetPoints(previous);
    }
    void download(FlowResult[] result){
        check();enforce(ready && result.length==count);
        auto data=new float[4*count];
        ctx.call(Request(Op.download,count*4,1,0,0,work,null,cast(uint*)data.ptr));
        ctx.counters.downloads++;
        foreach(i,ref r;result){
            size_t k=i*4;
            r=FlowResult(Point(data[k],data[k+1]),data[k+2],data[k+3]==1 && data[k+2]<=1.5f);
        }
    }
}

/// Cached RGB8/RGBA8 point curve followed by optional finite Gaussian.
/// One instance per fixed effect and clip. Temporal filters require full frames.
final class ChangedRowsVideo {
    private VideoPipeline pipe;
    private ColorCurve curve;
    private uint height, stride, radius;
    private bool straight, ready;
    private double sigma;
    private ubyte[] input, output, work;
    private const(ubyte)[] previous;
    private uint transferred;
    uint rowsTransferred() const {return transferred;}
    this(Context ctx,uint w,uint h,uint channels,ColorCurve lut,double blurSigma=0,bool straightAlpha=false){
        import std.math : ceil;
        enforce(blurSigma>=0 && ceil(3*blurSigma)<=32 && (!straightAlpha || channels==4));
        pipe=ctx.video(w,h,channels);
        height=h;stride=w*channels;curve=lut;
        straight=straightAlpha;sigma=blurSigma;radius=cast(uint)ceil(3*sigma);
        output=new ubyte[stride*h];work=new ubyte[output.length];
    }
    /// Borrowed result, valid until the next call.
    const(ubyte)[] process(const(ubyte)[] frame){
        return updateRows(frame,false,1);
    }
    /// Retain immutable frame storage. Include both blur margins in the cutoff.
    /// A full pass avoids the scratch-to-result copy for broad changes.
    private double threshold=0.75;
    private bool hasProfile;
    private string profileKey(string device,string driver){
        import std.format : format;
        import std.digest : toHexString;
        pipe.checkFrame();
        enforce(device.length && driver.length,"Device ID and driver version required");
        auto bytes=cast(const(ubyte)[])curve.map[];
        return format("KiriRows-v1|%s|%s:%s|%s:%s|%s|%s|%s|%.17g|%s|%s",
            pipe.ctx.activeBackend,device.length,device,driver.length,driver,
            pipe.job.w,height,pipe.job.channels,sigma,straight,toHexString(bytes));
    }
    /// Caller supplies a stable device identifier and driver version. One file per profile.
    void saveProfile(string path,string device,string driver){
        import std.file : write,rename,remove,exists;
        import std.format : format;
        import std.uuid : randomUUID;
        import std.digest.crc : crc32Of;
        import std.digest : toHexString;
        enforce(hasProfile,"Calibrate before saving");
        auto body=profileKey(device,driver)~format("\n%.17g %.17g %.17g",threshold,candidate,estimatedSaving);
        auto tmp=path~"."~randomUUID().toString();
        scope(failure)if(exists(tmp))remove(tmp);
        write(tmp,body~"\n"~toHexString(crc32Of(body)));
        rename(tmp,path);
    }
    /// A miss leaves the active policy intact. CRC detects accidental corruption.
    bool loadProfile(string path,string device,string driver){
        import std.file : readText,getSize;
        import std.string : split;
        import std.conv : to;
        import std.digest.crc : crc32Of;
        import std.digest : toHexString;
        import std.math : isFinite;
        auto key=profileKey(device,driver);
        try{
            if(getSize(path)>key.length+256)return false;
            auto data=readText(path);
            if(data.length<=key.length+10 || data[0..key.length]!=key ||
               data[key.length]!='\n' || data[$-9]!='\n' ||
               data[$-8..$]!=toHexString(crc32Of(data[0..$-9])))return false;
            auto fields=data[key.length+1..$-9].split();
            if(fields.length!=3)return false;
            auto cutoff=fields[0].to!double,best=fields[1].to!double,gain=fields[2].to!double;
            if(!(best>0 && best<=1 && gain>=0 && gain<=1 && cutoff==(gain>0.04?best:0.75)))return false;
            threshold=cutoff;candidate=best;estimatedSaving=gain;hasProfile=true;
            return true;
        }catch(Exception){return false;}
    }
    private double candidate=0.75,estimatedSaving=0;
    double fullThreshold() const {return threshold;}
    double measuredCandidate() const {return candidate;}
    double estimatedFractionSaved() const {return estimatedSaving;}
    const(ubyte)[] processAuto(immutable(ubyte)[] frame){
        return processAuto(frame,threshold);
    }
    const(ubyte)[] processAuto(immutable(ubyte)[] frame,double fullFraction){
        enforce(fullFraction>0 && fullFraction<=1);
        return updateRows(frame,true,fullFraction);
    }
    /// Profile this device, extent, format and effect before playback.
    /// Invalidates the borrowed output. The next update starts from a full frame.
    double calibrate(immutable(ubyte)[] sample){
        import std.datetime.stopwatch : StopWatch;
        import std.algorithm : sort;
        pipe.checkFrame();
        enforce(sample.length==output.length);
        scope(exit){ready=false;previous=null;transferred=0;}
        ready=false;
        processAuto(sample);
        // Minimize total median cost over a uniform grid of transfer heights.
        double sum=0,minimum=0,choice=0.25;
        double fixedCost=0,fixedDelta=0;
        foreach(pct;[30u,40u,50u,60u,70u,80u,90u]){
            uint rows=cast(uint)(ulong(height)*pct/100);
            if(rows<=4*radius || rows>=height)continue;
            uint start=(height-rows)/2+2*radius;
            auto alt=sample.dup;
            foreach(ref p;alt[start*stride..(start+rows-4*radius)*stride])p^=127;
            auto other=alt.idup;
            long[5][2] times;
            foreach(t;0..5)foreach(j;0..2){
                int full=(j+t)%2;
                auto frame=j==0?other:sample;
                StopWatch clock;clock.start();
                updateRows(frame,true,full?0.0:1.0);
                clock.stop();
                times[full][t]=clock.peek.total!"nsecs";
            }
            foreach(ref values;times)sort(values[]);
            sum+=double(times[0][2])-times[1][2];
            fixedCost+=times[pct<75?0:1][2];
            if(pct<75)fixedDelta=sum;
            if(sum<minimum){minimum=sum;choice=(pct+5)/100.0;}
        }
        // Do not replace the default when the estimated benefit is within noise.
        candidate=choice;
        estimatedSaving=fixedCost>0?(fixedDelta-minimum)/fixedCost:0;
        threshold=estimatedSaving>0.04?choice:0.75;
        hasProfile=true;
        return threshold;
    }
    private const(ubyte)[] updateRows(const(ubyte)[] frame,bool retain,double cutoff){
        import std.algorithm : min;
        import core.stdc.string : memcmp;
        pipe.checkFrame();
        enforce(frame.length==output.length);
        uint lo=0,hi=height;
        transferred=0;
        if(ready){
            bool same(uint row){
                auto k=row*stride;
                return memcmp(previous.ptr+k,frame.ptr+k,stride)==0;
            }
            while(lo<hi && same(lo))lo++;
            if(lo==hi)return output;
            while(hi>lo && same(hi-1))hi--;
        }
        // Changed pixels affect r more rows. Computing those outputs needs another r.
        uint top=lo>radius?lo-radius:0,bottom=min(height,hi+radius);
        uint start=top>radius?top-radius:0,end=min(height,bottom+radius);
        ready=false;
        if(retain && end-start>=height*cutoff){
            top=start=0;
            bottom=end=height;
        }
        pipe.job.h=end-start;
        scope(exit)pipe.job.h=height;
        pipe.upload(frame[start*stride..end*stride]).curve(curve);
        if(radius)pipe.blur(sigma,straight);
        if(top==start && bottom==end)pipe.download(output[start*stride..end*stride]);
        else{
            pipe.download(work[0..(end-start)*stride]);
            output[top*stride..bottom*stride]=work[(top-start)*stride..(bottom-start)*stride];
        }
        if(retain)previous=frame;
        else{
            if(!input.length)input=new ubyte[output.length];
            if(previous.ptr!=input.ptr)input[]=frame[];
            else input[lo*stride..hi*stride]=frame[lo*stride..hi*stride];
            previous=input;
        }
        transferred=end-start;
        ready=true;
        return output;
    }
}
