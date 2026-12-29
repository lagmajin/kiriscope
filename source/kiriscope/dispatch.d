module kiriscope.dispatch;

import kiriscope.mat : Mat8;
import kiriscope.stream : Trial;
import kiriscope.compute : Backend;
import std.algorithm : sort,max;
import std.math : abs;
import std.datetime.stopwatch : StopWatch;
import std.exception : enforce;

/// Per-operation, per-shape selector. Callbacks must overwrite their output.
/// During warmup reset stateful operations and use the same input for each candidate.
final class AutoExecutor(T){
    alias Run=void delegate(ref T);
    alias Error=int function(const T,const T);
    private Trial[] results;
    private Backend[] backends;
    private Run[] paths;
    private size_t best;
    private Error compare;
    private int tolerance;
    private bool ready;
    this(Run cpu,Error compare,int maxError=0){
        enforce(cpu !is null && compare !is null && maxError>=0);
        paths=[cpu];backends=[Backend.cpu];
        this.compare=compare;tolerance=maxError;
    }
    void register(Backend backend,Run run){
        enforce(backend!=Backend.cpu && run !is null);
        paths~=run;backends~=backend;ready=false;
    }
    Backend backend() const {return backends[best];}
    const(Trial)[] trials() const {return results;}
    void invalidate(){ready=false;best=0;}
    void calibrate(){
        ready=false;results=null;best=0;
        T reference;
        foreach(i,run;paths){
            Trial t=Trial(backends[i]);
            try{
                T dst;
                run(dst);
                long[5] times;
                foreach(ref ns;times){
                    StopWatch sw;sw.start();run(dst);sw.stop();
                    ns=sw.peek.total!"nsecs";
                }
                sort(times[]);
                t.nanoseconds=times[2];
                if(i==0)reference=dst;
                else{
                    t.maxError=compare(reference,dst);
                    if(t.maxError>=0 && t.maxError<=tolerance &&
                       t.nanoseconds<results[best].nanoseconds)best=i;
                }
            }catch(Exception e){
                if(i==0)throw e;
                t.failure=e.msg;
            }
            results~=t;
        }
        ready=true;
    }
    void process(ref T dst){
        if(!ready && paths.length>1)calibrate();
        try{paths[best](dst);}
        catch(Exception e){
            if(!best)throw e;
            results[best].failure=e.msg;best=0;
            paths[0](dst);
        }
    }
}

int imageError(const Mat8 a,const Mat8 b){
    enforce(!a.empty && a.width==b.width && a.height==b.height && a.channels==b.channels);
    int err;
    foreach(y;0..a.height){
        auto p=a.row(y);
        foreach(i,v;b.row(y))err=max(err,abs(int(v)-p[i]));
    }
    return err;
}

unittest {
    auto pick=new AutoExecutor!Mat8((ref Mat8 d){d=Mat8(3,1);d.pixels[]=5;},&imageError);
    pick.register(Backend.cuda,(ref Mat8 d){d=Mat8(3,1);d.pixels[]=7;});
    pick.register(Backend.vulkan,(ref Mat8 d){throw new Exception("offline");});
    Mat8 result;
    pick.process(result);
    assert(pick.backend==Backend.cpu && result.pixels[0]==5);
    assert(pick.trials[1].maxError==2 && pick.trials[2].failure.length);
}


import kiriscope.vectorops : VectorFilters;
import kiriscope.cpu : CpuPipeline;
import kiriscope.imgproc : binaryMask,Border;
import std.path : absolutePath;
import std.string : toStringz;

enum FilterKind { linear,correlation,dilate,erode,box,threshold }

/// One instance per operation. Recalibrates when dimensions or parameters change.
final class AutoFilter {
    private alias Run=extern(C) int function(void**,const(ubyte)*,ubyte*,int,int,int,int,int,
                                            int,int,const(double)*,int,int);
    private alias Release=extern(C) void function(void*);
    private Run run;
    private Release release;
    private void* buffers;
    version(Windows){
        import core.sys.windows.windows : HMODULE,LoadLibraryW,FreeLibrary,GetProcAddress;
        private HMODULE library;
    }else version(Posix){
        import core.sys.posix.dlfcn;
        private void* library;
    }
    private VectorFilters vector;
    private CpuPipeline cpu;
    private AutoExecutor!Mat8 selector;
    private Mat8 input,packed,output;
    private int w,h,c,W,H,r,kw;
    private FilterKind op;
    private double[] coeff;
    private string path;

    this(string cudaPath=null,uint threads=0){
        vector=new VectorFilters();
        cpu=new CpuPipeline(threads);
        selector=new AutoExecutor!Mat8(&host,&imageError);
        if(cudaPath.length){
            path=absolutePath(cudaPath);
            selector.register(Backend.cuda,&device);
        }
    }
    private void load(){
        version(Windows){
            import std.utf : toUTF16z;
            if(!library)library=LoadLibraryW(path.toUTF16z);
            enforce(library !is null,"CUDA filters unavailable");
            release=cast(Release)GetProcAddress(library,"kiri_filters_close");
            run=cast(Run)GetProcAddress(library,"kiri_filters_run");
        }else version(Posix){
            if(!library)library=dlopen(path.toStringz,RTLD_NOW|RTLD_LOCAL);
            enforce(library !is null,"CUDA filters unavailable");
            release=cast(Release)dlsym(library,"kiri_filters_close");
            run=cast(Run)dlsym(library,"kiri_filters_run");
        }
        enforce(run !is null && release !is null,"Invalid filters library");
    }
    private void device(ref Mat8 dst){
        if(!run || !release)load();
        auto source=input;
        if(!source.continuous){source.copyTo(packed);source=packed;}
        dst.create(W,H,c);
        enforce(run(&buffers,source.pixels.ptr,dst.pixels.ptr,w,h,c,W,H,op,r,
                    coeff.ptr,kw,kw?cast(int)(coeff.length/kw):0)==0,"CUDA filter failed");
    }
    private void host(ref Mat8 dst){
        final switch(op){
            case FilterKind.linear: vector.resizeInto(input,dst,W,H);break;
            case FilterKind.correlation: vector.filterInto(input,dst,coeff,kw);break;
            case FilterKind.dilate:case FilterKind.erode:
                vector.morphInto(input,dst,r,op==FilterKind.dilate);break;
            case FilterKind.box: cpu.boxInto(input,dst,r,Border.replicate);break;
            case FilterKind.threshold: dst=binaryMask(input,r);break;
        }
    }
    Backend backend() const {return selector.backend;}
    const(Trial)[] trials() const {return selector.trials;}
    void process(Mat8 src,ref Mat8 dst,FilterKind kind,int value=1,int width=0,int height=0,
                 const(double)[] kernel=null,int kernelWidth=0){
        enforce(cpu !is null && !src.empty && value>=0 && value<=255 &&
                kind>=FilterKind.linear && kind<=FilterKind.threshold);
        if(kind!=FilterKind.linear){width=src.width;height=src.height;}
        enforce(width>0 && height>0);
        if(kind==FilterKind.threshold)enforce(src.channels==1);
        if(kind==FilterKind.correlation)
            enforce(kernelWidth>0 && kernelWidth%2 && kernel.length%kernelWidth==0 &&
                    kernel.length/kernelWidth%2);
        else enforce(!kernel.length && !kernelWidth);
        if(w!=src.width || h!=src.height || c!=src.channels || W!=width || H!=height ||
           r!=value || op!=kind || kw!=kernelWidth || coeff!=kernel){
            selector.invalidate();
            w=src.width;h=src.height;c=src.channels;W=width;H=height;
            r=value;op=kind;kw=kernelWidth;coeff=kernel.dup;
        }
        input=src;
        scope(exit)input=Mat8.init;
        selector.process(output);
        output.copyTo(dst);
    }
    void close(){
        if(cpu is null)return;
        cpu.close();cpu=null;
        if(buffers)release(buffers);
        version(Windows){if(library)FreeLibrary(library);}
        else version(Posix){if(library)dlclose(library);}
    }
}

unittest {
    auto f=new AutoFilter("missing-filter.invalid",1);
    scope(exit)f.close();
    auto src=Mat8(7,9);
    src.pixels[]=42;
    Mat8 dst;
    f.process(src,dst,FilterKind.linear,0,3,5);
    assert(f.backend==Backend.cpu && dst.width==3 && dst.pixels[0]==42);
    f.process(src,src,FilterKind.threshold,40);
    assert(src.pixels[0]==255);
}

import kiriscope.compute : Context;
import kiriscope.stream : DeviceLibrary;

/// Dispatch any repeatable Context operation or pipeline with a host-visible result.
/// Keep one instance per workload. Call invalidate when shape or parameters change.
final class AutoContext(T){
    alias Operation=void delegate(Context,ref T);
    private Operation operation;
    private AutoExecutor!T selector;
    private bool closed;
    private final class Candidate {
        DeviceLibrary spec;
        Context context;
        this(DeviceLibrary spec){this.spec=spec;}
        void invoke(ref T result){
            if(context is null)context=Context.open(spec.backend,spec.path);
            context.reset();
            operation(context,result);
        }
    }
    private Candidate[] paths;
    this(Operation op,AutoExecutor!T.Error compare,DeviceLibrary[] devices,int maxError=0){
        enforce(op !is null);
        operation=op;
        auto host=new Candidate(DeviceLibrary(Backend.cpu));
        paths=[host];
        selector=new AutoExecutor!T(&host.invoke,compare,maxError);
        foreach(d;devices)if(d.backend!=Backend.cpu){
            auto p=new Candidate(d);
            paths~=p;
            selector.register(d.backend,&p.invoke);
        }
    }
    void process(ref T dst){enforce(!closed);selector.process(dst);}
    void invalidate(){selector.invalidate();}
    Backend backend() const {return selector.backend;}
    const(Trial)[] trials() const {return selector.trials;}
    void close(){
        if(closed)return;
        foreach(p;paths)if(p.context !is null)p.context.close();
        closed=true;
    }
}

unittest {
    import kiriscope : Image;
    auto frame=Image(7,5,3);
    frame.pixels[]=123;
    auto graph=new AutoContext!Mat8((Context ctx,ref Mat8 dst){
        auto result=ctx.upload(frame).gray.threshold(120).download();
        dst=Mat8.wrap(result.pixels,7,5);
    },&imageError,[DeviceLibrary(Backend.cuda,"missing-kiri.invalid")]);
    scope(exit)graph.close();
    Mat8 dst;
    graph.process(dst);
    assert(dst.pixels[0]==255 && graph.backend==Backend.cpu);
}
