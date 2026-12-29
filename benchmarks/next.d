import kiriscope;
import kiriscope.compute : Backend;
import std.stdio,std.exception,std.datetime.stopwatch,std.math,std.algorithm;
import std.string : fromStringz;

extern(C) const(char)* versionNext();
extern(C) double compareNext(int,int,int,int,ubyte*,double*,double*,int*);
double median(double delegate() run){
    run();
    double[5] times;
    foreach(ref t;times)t=run();
    sort(times[]);
    return times[2];
}
double timed(void delegate() run){
    return median({
        StopWatch sw;sw.start();run();sw.stop();
        return sw.peek.total!"nsecs"/1e3;
    });
}

void main(){
    writeln(versionNext().fromStringz);
    auto log=File("build/next.csv","w");
    auto gpu=File("build/devices.csv","w");
    log.writeln("operation,width,height,frames,scalar_us,kiri_us,opencv1_us,max_abs,mae,kiri_matches,kiri_correct,cv_matches,cv_correct");
    gpu.writeln("width,height,backend,warm_median_us,max_abs,failed,selected");
    enum names=["linear","filter3","dilate5","erode5","fft","dct","orb","video"];
    auto devices=[DeviceLibrary(Backend.cuda,"build/kiri_cuda.dll"),
                  DeviceLibrary(Backend.vulkan,"build/kiri_vk.dll"),
                  DeviceLibrary(Backend.directX12,"build/kiri_dx12.dll")];
    foreach(index;0..12){
        int op=index<8?index:index%2?5:4;
        int w=op==4 || op==5?256:640,h=w==256?256:360;
        if(index==8 || index==9){w=320;h=180;}
        if(index>=10){w=257;h=127;}
        int n=w*h,frames=op==7?12:2;
        auto data=new ubyte[2*n*frames];
        uint seed=37;
        foreach(ref p;data[0..n]){seed=1664525*seed+1013904223;p=cast(ubyte)(seed>>24);}
        foreach(i;1..frames)foreach(y;0..h)foreach(x;0..w)
            data[i*n+y*w+x]=data[((y+h-i*4)%h)*w+(x+w-i*7)%w];
        auto src=Mat8.wrap(data[0..n],w,h);
        auto second=Mat8.wrap(data[n..2*n],w,h);
        auto plane=Mat64f(w,h);
        foreach(i,ref p;plane.pixels)p=data[i]/255.;
        auto refData=new double[2*n];
        int[6] stats;
        auto cv=median({
            auto t=compareNext(op,w,h,frames,data.ptr,plane.pixels.ptr,refData.ptr,stats.ptr);
            enforce(t>=0,names[op]);
            return t;
        });
        double us=0,scalar=0,err=0,total=0;
        size_t count;
        void check(double x,double y){
            auto diff=abs(x-y);enforce(isFinite(diff));
            err=max(err,diff);total+=diff;count++;
        }
        int matches,correct;
        if(op<4){
            double[] k=[0,-1,0,-1,5,-1,0,-1,0];
            Mat8 old;
            foreach(enabled;[false,true]){
                auto f=new VectorFilters(enabled);
                Mat8 dst;
                auto t=timed({
                    if(op==0)f.resizeInto(src,dst,w/2+1,h/2+1);
                    else if(op==1)f.filterInto(src,dst,k,3);
                    else f.morphInto(src,dst,2,op==2);
                });
                if(!enabled){old=dst;scalar=t;}
                else{
                    writeln(names[op]," AVX2 ",f.usesAVX2);
                    us=t;
                    enforce(old.pixels==dst.pixels);
                    foreach(i,v;dst.pixels)check(v,refData[i]);
                }
            }
        }else if(op==4){
            auto z=new SpectrumValue[n];
            us=timed({
                foreach(i,v;plane.pixels)z[i]=SpectrumValue(v,0);
                fft2InPlace(z,w,h);
            });
            foreach(i,v;z){check(v.re,refData[i*2]);check(v.im,refData[i*2+1]);}
        }else if(op==5){
            Mat64f dst;
            us=timed({dst=dct2(plane);});
            foreach(i,v;dst.pixels)check(v,refData[i]);
        }else if(op==6){
            OrbPoint[] a,b;
            BinaryMatch[] pairs;
            us=timed({
                a=detectOrb(src);b=detectOrb(second);
                pairs=matchOrb(a,b);
            });
            matches=cast(int)pairs.length;
            int accepted,hits;
            foreach(m;pairs){
                auto p=a[m.query],q=b[m.train];
                double x=q.x-p.x-7,y=q.y-p.y-4;
                if(x*x+y*y<=4)correct++;
                if(m.distance<=64){accepted++;if(x*x+y*y<=4)hits++;}
            }
            log.writefln("orb64,%s,%s,2,0,%.2f,%.2f,0,0,%s,%s,%s,%s",
                w,h,us,cv,accepted,hits,stats[4],stats[5]);
            writeln("ORB features ",a.length,"/",b.length," cv ",stats[0],"/",stats[1]);
            enforce(correct>0 && stats[3]>0);
        }else{
            auto video=new GrayVideo(devices,64,1);
            scope(exit)video.close();
            auto output=new Mat8[frames];
            us=timed({
                foreach(i;0..frames)
                    video.push(Mat8.wrap(data[i*n..(i+1)*n],w,h),output[i],i==0);
            });
            foreach(t;video.trials){
                writeln(t);
                gpu.writefln("640,360,%s,%.2f,%s,%s,%s",t.backend,t.nanoseconds/1e3,t.maxError,
                    t.failure.length!=0,t.backend==video.backend);
            }
            foreach(i,frame;output)foreach(j,v;frame.pixels)check(v,data[(frames+i)*n+j]);
            auto hd=Mat8(1920,1080);
            foreach(ref p;hd.pixels){seed=1664525*seed+1013904223;p=cast(ubyte)(seed>>24);}
            Mat8 frame;
            video.push(hd,frame);
            foreach(t;video.trials)
                gpu.writefln("1920,1080,%s,%.2f,%s,%s,%s",t.backend,t.nanoseconds/1e3,
                    t.maxError,t.failure.length!=0,t.backend==video.backend);
            auto expected=hd.gaussianBlur(3,1,Border.replicate);
            auto base=expected.pixels;
            foreach(j,v;frame.pixels)enforce(abs(int(v)-base[j])<=1);
        }
        log.writefln("%s,%s,%s,%s,%.2f,%.2f,%.2f,%.9g,%.9g,%s,%s,%s,%s",
            index==11?"dct_matrix_reference":names[op],w,h,op==7?frames:op==6?2:1,scalar,us,cv,err,count?total/count:0,
            matches,correct,stats[2],stats[3]);
        log.flush();
        enforce(err<=[1.,0,0,0,1e-8,1e-8,0,3][op],names[op]);
    }
    extended(devices);
}

void extended(DeviceLibrary[] devices){
    auto log=File("build/extended.csv","w");
    log.writeln("operation,width,height,channels,frames,backend,cpu_us,cuda_us,vulkan_us,dx12_us,kiri_us,async_us,cv1_us,max_abs,mae");
    enum w=640,h=360,n=w*h;
    int[6] stats;
    auto refData=new double[n];
    auto plane=new double[n];
    foreach(c;[1,3,4]){
        int frames=c==1?2:12;
        auto data=new ubyte[n*c*frames*2];
        uint seed=37;
        foreach(ref p;data[0..n*c*frames]){
            seed=1664525*seed+1013904223;p=cast(ubyte)(seed>>24);
        }
        auto inputs=new Mat8[frames],outputs=new Mat8[frames];
        foreach(i,ref src;inputs)src=Mat8.wrap(data[i*n*c..(i+1)*n*c],w,h,c);
        double oracle(int op){
            return median({
                auto t=compareNext(op,w,h,frames,data.ptr,plane.ptr,refData.ptr,stats.ptr);
                enforce(t>=0);return t;
            });
        }
        double[4] trials;
        void record(string name,Backend chosen,const(Trial)[] results,double us,double asyncUs,
                    double cv,double err,double mae){
            trials[]=0;
            foreach(t;results){
                if(t.failure.length)writeln(name," ",t.backend," ",t.failure);
                else trials[t.backend]=t.nanoseconds/1000.;
                writeln(name," ",t.backend," error ",t.maxError);
            }
            log.writefln("%s,%s,%s,%s,%s,%s,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%s,%.6f",
                name,w,h,c,c==1?1:frames,chosen,trials[0],trials[3],trials[1],trials[2],us,asyncUs,cv,err,mae);
            log.flush();
        }
        if(c==1){
            auto f=new AutoFilter("build/kiri_filters.dll",1);
            scope(exit)f.close();
            double[] kernel=[0,-1,0,-1,5,-1,0,-1,0];
            Mat8 dst;
            foreach(i,op;[0,1,2,3,10,11]){
                auto cv=oracle(op);
                auto kind=cast(FilterKind)i;
                auto us=timed({
                    f.process(inputs[0],dst,kind,op==11?127:op==10?3:2,w/2+1,h/2+1,
                              i==1?kernel:null,i==1?3:0);
                });
                double err=0,total=0;
                foreach(j,v;dst.pixels){
                    auto diff=abs(v-refData[j]);err=max(err,diff);total+=diff;
                }
                record(["resize","filter","dilate","erode","box","threshold"][i],
                    f.backend,f.trials,us,0,cv,err,total/dst.pixels.length);
                enforce(err<=(op==0?1:0));
            }
        }else{
            auto cv=oracle(c+5);
            auto sync=new ColorVideo(devices,64,1);
            scope(exit)sync.close();
            auto us=timed({
                foreach(i,src;inputs)sync.push(src,outputs[i],i==0);
            });
            auto pipe=new AsyncColorVideo(devices,3,64,1);
            scope(exit)pipe.close();
            auto queued=new Mat8[frames];
            auto asyncUs=timed({
                int next;
                foreach(i,src;inputs){
                    if(!pipe.submit(src,i==0)){
                        enforce(pipe.receive(queued[next++]));
                        enforce(pipe.submit(src,i==0));
                    }
                }
                while(next<frames)enforce(pipe.receive(queued[next++]));
            });
            foreach(i,result;[outputs,queued]){
                double err=0,total=0;
                foreach(j,frame;result)foreach(k,v;frame.pixels){
                    auto diff=abs(int(v)-data[(frames+j)*n*c+k]);err=max(err,diff);total+=diff;
                }
                record(i?"queued":"color",i?pipe.backend:sync.backend,i?pipe.trials:sync.trials,
                       us,asyncUs,cv,err,total/(n*c*frames));
                enforce(err<=3);
            }
        }
    }
}
