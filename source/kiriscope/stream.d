module kiriscope.stream;

import kiriscope : Image;
import kiriscope.mat : Mat8;
import kiriscope.cpu : CpuPipeline;
import kiriscope.imgproc : Border;
import kiriscope.compute : Context,Backend;
import std.algorithm : sort,max;
import std.math : abs;
import std.datetime.stopwatch : StopWatch;
import std.exception : enforce;

struct DeviceLibrary {
    Backend backend;
    string path;
}
struct Trial {
    Backend backend;
    long nanoseconds;
    int maxError;
    string failure;
}

/// One independent stream per instance. Calibrate once per frame shape.
final class AutoBlur {
    private CpuPipeline cpu;
    private Context gpu;
    private Image upload;
    private int w,h;
    private Backend selected;
    private Trial[] timings;
    private DeviceLibrary[] devices;
    this(DeviceLibrary[] candidates=null,uint threads=0){
        devices=candidates.dup;
        cpu=new CpuPipeline(threads);
    }
    Backend backend() const {return selected;}
    const(Trial)[] trials() const {return timings;}
    private void run(Context ctx,const Mat8 src,ref Mat8 dst){
        if(ctx is null){
            cpu.gaussianInto(src,dst,3,1,Border.replicate);
            return;
        }
        ctx.reset();
        foreach(y;0..h)upload.pixels[size_t(y)*w..size_t(y+1)*w]=src.row(y)[];
        auto result=ctx.uploadPackedGray(upload).gaussianBlur.downloadPackedGray;
        dst.create(w,h);
        foreach(y;0..h)dst.row(y)[]=result.pixels[size_t(y)*w..size_t(y+1)*w];
    }
    private long measure(Context ctx,const Mat8 src,ref Mat8 dst){
        run(ctx,src,dst);
        long[5] time;
        foreach(ref t;time){
            StopWatch sw;sw.start();
            run(ctx,src,dst);
            sw.stop();t=sw.peek.total!"nsecs";
        }
        sort(time[]);
        return time[2];
    }
    void calibrate(const Mat8 src){
        enforce(cpu !is null && !src.empty && src.channels==1);
        if(gpu !is null){gpu.close();gpu=null;}
        selected=Backend.cpu;
        w=src.width;h=src.height;
        Mat8 reference,other;
        auto best=measure(null,src,reference);
        timings=[Trial(Backend.cpu,best)];
        if(devices.length)upload=Image(w,h);
        foreach(d;devices){
            if(d.backend==Backend.cpu)continue;
            Context candidate;
            scope(exit)if(candidate !is null)candidate.close();
            Trial t=Trial(d.backend);
            try{
                candidate=Context.open(d.backend,d.path);
                t.nanoseconds=measure(candidate,src,other);
                auto target=reference.pixels;
                foreach(i,p;other.pixels)t.maxError=max(t.maxError,abs(int(p)-target[i]));
                if(t.maxError<=1 && t.nanoseconds<best){
                    if(gpu !is null)gpu.close();
                    gpu=candidate;candidate=null;
                    best=t.nanoseconds;selected=d.backend;
                }
            }catch(Exception e){t.failure=e.msg;}
            timings~=t;
        }
    }
    void process(const Mat8 src,ref Mat8 dst){
        enforce(cpu !is null && !src.empty && src.channels==1);
        if(w!=src.width || h!=src.height)calibrate(src);
        try{run(gpu,src,dst);}
        catch(Exception e){
            if(gpu is null)throw e;
            timings~=Trial(selected,0,0,e.msg);
            gpu.close();gpu=null;selected=Backend.cpu;
            run(null,src,dst);
        }
    }
    void close(){
        if(gpu !is null){gpu.close();gpu=null;}
        if(cpu !is null){cpu.close();cpu=null;}
    }
}

/// Decoded grayscale frames. A cut or size change clears the temporal history.
final class GrayVideo {
    private AutoBlur engine;
    private Mat8 current,history;
    private int weight;
    private bool ready;
    this(DeviceLibrary[] devices=null,int historyWeight=64,uint threads=0){
        enforce(historyWeight>=0 && historyWeight<256);
        weight=historyWeight;
        engine=new AutoBlur(devices,threads);
    }
    Backend backend() const {return engine.backend;}
    const(Trial)[] trials() const {return engine.trials;}
    void reset(){ready=false;}
    void close(){engine.close();current=Mat8.init;history=Mat8.init;reset();}
    void push(const Mat8 src,ref Mat8 dst,bool cut=false){
        engine.process(src,current);
        if(cut || !ready || history.width!=src.width || history.height!=src.height){
            current.copyTo(history);
            ready=true;
        }else{
            auto pixels=current.pixels;
            foreach(i,ref p;history.pixels)
                p=cast(ubyte)((int(p)*weight+int(pixels[i])*(256-weight)+128)>>8);
        }
        history.copyTo(dst);
    }
}

unittest {
    import std.exception : assertThrown;
    auto video=new GrayVideo([DeviceLibrary(Backend.cuda,"missing-kiri-library.invalid")],64,1);
    scope(exit)video.close();
    auto frame=Mat8(11,8);
    Mat8 dst;
    frame.pixels[]=0;
    video.push(frame,dst);
    assert(video.backend==Backend.cpu && video.trials[1].failure.length);
    frame.pixels[]=200;
    video.push(frame,dst);
    assert(dst.pixels[0]==150);
    video.push(frame,dst,true);
    assert(dst.pixels[0]==200);
    frame=Mat8(7,9);
    frame.pixels[]=12;
    video.push(frame,frame);
    assert(frame.pixels[0]==12);
    video.close();
    assertThrown(video.push(frame,dst));
}
