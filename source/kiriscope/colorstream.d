module kiriscope.colorstream;

import kiriscope.mat : Mat8;
import kiriscope.compute : Context,Backend,VideoPipeline;
import kiriscope.cpu : CpuPipeline;
import kiriscope.imgproc : Border;
import kiriscope.stream : DeviceLibrary,Trial;
import kiriscope.dispatch : AutoExecutor,imageError;
import core.thread : Thread;
import core.sync.mutex : Mutex;
import core.sync.condition : Condition;
import std.exception : enforce;

private final class ColorDevice {
    DeviceLibrary device;
    Context ctx;
    VideoPipeline pipe;
    ColorVideo owner;
    this(DeviceLibrary d,ColorVideo stream){device=d;owner=stream;}
    void run(ref Mat8 dst){
        auto src=owner.input;
        if(ctx is null)ctx=Context.open(device.backend,device.path);
        if(pipe is null)pipe=ctx.video(src.width,src.height,src.channels);
        pipe.upload(src).blur().temporal(owner.weight,owner.cut).downloadTo(dst);
    }
    void close(){if(ctx !is null)ctx.close();ctx=null;pipe=null;}
}

/// RGB/RGBA channels are filtered independently. Use premultiplied data for compositing.
final class ColorVideo {
    private CpuPipeline cpu;
    private AutoExecutor!Mat8 selector;
    private ColorDevice[] devices;
    private Mat8 input,history,output;
    private int weight;
    private bool cut;
    this(DeviceLibrary[] candidates=null,int historyWeight=64,uint threads=0){
        enforce(historyWeight>=0 && historyWeight<256);
        weight=historyWeight;
        cpu=new CpuPipeline(threads);
        selector=new AutoExecutor!Mat8(&host,&imageError,1);
        foreach(d;candidates)if(d.backend!=Backend.cpu){
            auto device=new ColorDevice(d,this);
            devices~=device;
            selector.register(d.backend,&device.run);
        }
    }
    private void host(ref Mat8 dst){
        cpu.gaussianInto(input,dst,3,1,Border.replicate);
        if(!cut){
            auto last=history.pixels;
            foreach(i,ref p;dst.pixels)
                p=cast(ubyte)((last[i]*weight+p*(256-weight)+128)>>8);
        }
    }
    Backend backend() const {return selector.backend;}
    const(Trial)[] trials() const {return selector.trials;}
    void push(Mat8 src,ref Mat8 dst,bool reset=false){
        enforce(cpu !is null && !src.empty && (src.channels==3 || src.channels==4));
        bool changed=history.width!=src.width || history.height!=src.height ||
                     history.channels!=src.channels;
        if(changed){
            foreach(d;devices)d.close();
            selector.invalidate();
        }
        cut=changed || reset;
        input=src;
        scope(exit)input=Mat8.init;
        selector.process(output);
        // Retain a host copy so a device failure can resume on the next CPU call.
        auto previous=history;
        history=output;
        output=previous;
        history.copyTo(dst);
    }
    void close(){
        if(cpu is null)return;
        foreach(d;devices)d.close();
        cpu.close();cpu=null;
    }
}

/// Bounded FIFO. A single worker owns the GPU context and temporal state.
/// submit returns false on backpressure. receive waits for the oldest pending frame.
final class AsyncColorVideo {
    private struct Slot {
        Mat8 input,output;
        bool cut;
        Exception error;
    }
    private Slot[] slots;
    private Mutex guard;
    private Condition changed;
    private Thread worker;
    private size_t submitted,finished,received;
    private bool stopping;
    private Backend lastBackend;
    private Trial[] measured;
    Backend backend(){synchronized(guard){return lastBackend;}}
    Trial[] trials(){synchronized(guard){return measured.dup;}}
    private DeviceLibrary[] devices;
    private uint threads;
    private int weight;

    this(DeviceLibrary[] candidates=null,uint capacity=3,int historyWeight=64,uint threads=0){
        enforce(capacity>=1 && capacity<=64 && threads<=256 &&
                historyWeight>=0 && historyWeight<256);
        slots=new Slot[capacity];
        devices=candidates.dup;
        weight=historyWeight;this.threads=threads;
        guard=new Mutex();
        changed=new Condition(guard);
        worker=new Thread(&drain);
        worker.start();
    }
    bool submit(const Mat8 src,bool cut=false){
        enforce(!src.empty && (src.channels==3 || src.channels==4));
        synchronized(guard){
            enforce(!stopping);
            if(submitted-received==slots.length)return false;
            auto s=&slots[submitted%slots.length];
            src.copyTo(s.input);
            s.cut=cut;s.error=null;
            submitted++;
            changed.notifyAll();
            return true;
        }
    }
    bool receive(ref Mat8 dst){
        synchronized(guard){
            if(received==submitted)return false;
            while(received==finished)changed.wait();
            auto s=&slots[received%slots.length];
            received++;
            if(s.error !is null)throw s.error;
            s.output.copyTo(dst);
            return true;
        }
    }
    private void drain(){
        ColorVideo stream;
        scope(exit)if(stream !is null)stream.close();
        while(true){
            Slot* s;
            synchronized(guard){
                while(finished==submitted && !stopping)changed.wait();
                if(finished==submitted)return;
                s=&slots[finished%slots.length];
            }
            try{
                if(stream is null)stream=new ColorVideo(devices,weight,threads);
                stream.push(s.input,s.output,s.cut);
            }catch(Exception e){
                s.error=e;
                if(stream !is null)stream.close();
                stream=null;
            }
            synchronized(guard){
                if(stream !is null){
                    lastBackend=stream.backend;
                    measured=stream.trials.dup;
                }
                finished++;
                changed.notifyAll();
            }
        }
    }
    void close(){
        synchronized(guard){
            if(stopping)return;
            stopping=true;changed.notifyAll();
        }
        worker.join();
    }
}

unittest {
    auto pipe=new AsyncColorVideo(null,2,64,1);
    scope(exit)pipe.close();
    auto a=Mat8(9,7,3);
    a.pixels[]=0;
    enforce(pipe.submit(a));
    a.pixels[]=200;
    enforce(pipe.submit(a));
    assert(!pipe.submit(a));
    Mat8 dst;
    enforce(pipe.receive(dst));assert(dst.pixels[0]==0);
    enforce(pipe.receive(dst));assert(dst.pixels[0]==150);
    enforce(pipe.submit(a,true));
    auto b=Mat8(3,3,4);b.pixels[]=17;
    enforce(pipe.submit(b));
    pipe.close();
    enforce(pipe.receive(dst));assert(dst.pixels[0]==200);
    enforce(pipe.receive(dst));assert(dst.pixels[0]==17 && dst.channels==4);
    assert(!pipe.receive(dst));
}
