import kiriscope;
import kiriscope.compute : Context,Backend,ResidentLK,VideoPipeline;
import kiriscope.portable;
import std.stdio,std.exception,std.datetime.stopwatch,std.math,std.algorithm;
import std.file : read;
extern(C) double spectralRef(int,int,float*,float*,float*);
extern(C) double videoRef(int,int,ubyte*,ubyte*,ubyte*);
extern(C) double trackRef(int,int,ubyte*,ubyte*,int*);
double median(double delegate() run){
    double[7] samples;
    enforce(run()>=0);
    foreach(ref x;samples){x=run();enforce(x>=0);}
    sort(samples[]);return samples[3];
}
double timed(void delegate() fn){
    auto t=StopWatch(AutoStart.yes);fn();return t.peek.total!"nsecs"/1e3;
}
string lib(Backend b){
    return b==Backend.cuda?"build/kiri_cuda.dll":b==Backend.vulkan?"build/kiri_vk.dll":"build/kiri_dx12.dll";
}
void filters(T)(T g,string label,int w,int h,float[] input,float[] gold,int mode,ref File log){
    auto result=input.dup;
    auto us=median({
        g.stageSpectrum(input,w,h);
        double t=timed({
            g.residentFFT();
            if(mode==5){} // FFT round trip without gain
            else if(mode==4){
                g.frequencyFilter(.03f,true);
                g.frequencyFilter(.08f);
            }
            else if(mode==3)g.frequencyBand(.03f,.08f);
            else if(mode==2)g.frequencySharpen(.08f);
            else g.frequencyFilter(.08f,mode==1);
            g.residentFFT(true);
        });
        g.readSpectrum(result);return t;
    });
    double peak=0,sum=0;
    foreach(i,x;result){
        double d=abs(x-gold[i]);enforce(isFinite(d));peak=max(peak,d);sum+=d*d;
    }
    log.writefln("%s,%s,%s,%.2f,%.9g,%.9g",w,mode,label,us,peak,sqrt(sum/input.length));
    log.flush();enforce(peak<.0001);
}
void spectrum(bool fftOnly=false){
    auto log=File("build/frequency.csv","w");
    log.writeln("width,mode,backend,us,max_cv,rmse_cv");
    foreach(w;[640,3840]){
        int h=w*9/16,n=w*h;
        uint seed=23;
        auto input=new float[2*n],mask=input.dup,gold=input.dup;
        foreach(i;0..n){seed=seed*1664525+1013904223;input[i*2]=(seed>>8)/16777216.0f;input[i*2+1]=0;}
        foreach(mode;0..6){
            if(mode==4 || (fftOnly && mode!=5))continue;
            foreach(i;0..n){
                int x=i%w,y=i/w;
                double u=double(min(x,w-x))/w,v=double(min(y,h-y))/h;
                double gain=exp(-(u*u+v*v)*.5/(.08*.08));
                mask[2*i]=cast(float)(mode==5?1:mode==3?gain*(1-exp(-(u*u+v*v)*.5/(.03*.03))):mode==2?2-gain:mode?1-gain:gain);mask[2*i+1]=0;
            }
            auto cv=median({return spectralRef(w,h,input.ptr,mode==5?null:mask.ptr,gold.ptr);});
            log.writefln("%s,%s,opencv_cuda,%.2f,0,0",w,mode,cv);
            auto cu=new CudaVision("build/kiri_accel.dll");scope(exit)cu.close();
            filters(cu,"cuda",w,h,input,gold,mode,log);
            if(mode==3)filters(cu,"cuda",w,h,input,gold,4,log);
            foreach(b;[Backend.vulkan,Backend.directX12]){
                auto g=new PortableVision(b,lib(b));scope(exit)g.close();
                import std.conv : to;
                if(mode==5){
                    g.optimizeUHD=false;
                    g.radixFive=false;g.tripleTranspose=false;
                    filters(g,b.to!string~"_previous",w,h,input,gold,mode,log);
                    g.tripleTranspose=true;
                    if(w>3072){
                        g.radixFive=true;
                        filters(g,b.to!string~"_both",w,h,input,gold,mode,log);
                        g.radixFive=false;
                    }
                }
                filters(g,b.to!string,w,h,input,gold,mode,log);
                if(mode==3)filters(g,b.to!string,w,h,input,gold,4,log);
            }
        }
    }
}
void video(){
    enum w=1280,h=720;
    auto a=new ubyte[w*h*4],b=a.dup,gold=a.dup,result=a.dup;
    foreach(i,ref v;a){v=cast(ubyte)(i*71+i/13);b[i]=cast(ubyte)(i*17+i/29);}
    auto log=File("build/reuse.csv","w");
    log.writeln("backend,mode,us,bytes,allocations,max_cv,mae_cv");
    auto cv=median({return videoRef(w,h,a.ptr,b.ptr,gold.ptr);});
    log.writefln("opencv_cuda,,%.2f,,,0,0",cv);
    foreach(engine;[Backend.vulkan,Backend.directX12,Backend.cuda]){
        ubyte[] baseline;
        foreach(mode;0..3){
            bool recycle=mode!=0;
            auto ctx=Context.open(engine,lib(engine));scope(exit)ctx.close();
            ctx.recycleIntermediates=recycle;
            VideoPipeline[3] pipes;
            foreach(ref p;pipes)p=ctx.video(w,h,4);
            auto us=median({
                foreach(p;pipes)p.upload(a).temporal(64,true);
                return timed({
                    foreach(p;pipes){
                        auto f=p.upload(b).blur(1);
                        if(mode==2)f.temporalDownload(result);
                        else f.temporal(64).download(result);
                    }
                });
            });
            if(!recycle)baseline=result.dup;
            else enforce(result==baseline);
            int peak;long sum;
            foreach(i,v;result){auto d=abs(int(v)-gold[i]);peak=max(peak,d);sum+=d;}
            log.writefln("%s,%s,%.2f,%s,%s,%s,%.9g",engine,mode,us,ctx.stats.reservedBytes,ctx.stats.allocations,peak,double(sum)/gold.length);
            log.flush();enforce(peak<=2);
            foreach(p;pipes)p.close();
            ctx.trim();enforce(!ctx.stats.reservedBytes);
        }
    }
}
void tracks(){
    enum w=640,h=360,n=w*h;
    auto log=File("build/orb_flow.csv","w");
    log.writeln("clip,frame,backend,us,initial,accepted,correct");
    foreach(name;["bear","backpack","paragliding-launch"]){
        auto data=cast(ubyte[])read("build/"~name~".gray");
        foreach(frame;0..3){
            auto a=Mat8.wrap(data[2*frame*n..(2*frame+1)*n],w,h);
            auto b=Mat8(w,h);
            foreach(y;4..h)b.row(y)[7..$]=a.row(y-4)[0..$-7];
            int[3] stats;
            auto us=median({return trackRef(w,h,a.pixels.ptr,b.pixels.ptr,stats.ptr);});
            log.writefln("%s,%s,opencv_cuda,%.2f,%d,%d,%d",name,frame,us,stats[0],stats[1],stats[2]);
            log.flush();
            static foreach(engine;[Backend.vulkan,Backend.directX12,Backend.cuda]){{
                static if(engine==Backend.cuda)auto g=new CudaVision("build/kiri_accel.dll");
                else auto g=new PortableVision(engine,lib(engine));
                scope(exit)g.close();
                auto ctx=Context.open(engine,lib(engine));scope(exit)ctx.close();
                FlowResult[] expected;
                foreach(fused;[false,true]){
                    FlowResult[] results;
                    us=median({return timed({
                        ResidentLK track;
                        if(fused){
                            static if(engine==Backend.cuda)track=g.trackOrb(a,ctx);
                            else track=g.trackOrb(a);
                        }
                        else{
                            auto points=g.detectOrb(a);
                            auto xy=new Point[points.length];
                            foreach(i,p;points)xy[i]=Point(p.x,p.y);
                            track=new ResidentLK(ctx,w,h,xy);
                            track.start(a.pixels);
                        }
                        enforce(track !is null);
                        scope(exit)track.close();
                        track.advance(b.pixels);
                        results=new FlowResult[track.length];
                        track.download(results);
                    });});
                    auto pts=g.readPoints(0);
                    if(!fused)expected=results;
                    else enforce(results==expected,"LK handoff changed results");
                    int good,hits;
                    foreach(i,r;results)if(r.found){
                        good++;
                        double dx=r.position.x-pts[i].x-7,dy=r.position.y-pts[i].y-4;
                        if(dx*dx+dy*dy<=4)hits++;
                    }
                    log.writefln("%s,%s,%s%s,%.2f,%s,%s,%s",name,frame,engine,fused?"":"_host",us,pts.length,good,hits);
                    log.flush();enforce(hits>0);
                }
            }}
        }
    }
}
// Alternate the order on the same context, so slowdowns do not always
// affect one implementation first. Timed region excludes staging.
void pairedFFT(){
    enum w=3840,h=2160;
    auto input=new float[2*w*h],gold=input.dup;
    uint seed=23;
    foreach(i;0..w*h){
        seed=seed*1664525+1013904223;
        input[2*i]=(seed>>8)/16777216.0f;input[2*i+1]=0;
    }
    auto log=File("build/paired_fft.csv","w");
    log.writeln("backend,rep,previous_us,five_us,direct_us,direct_five_us,opencv_us");
    foreach(engine;[Backend.vulkan,Backend.directX12]){
        auto g=new PortableVision(engine,lib(engine));scope(exit)g.close();
        foreach(rep;0..22){
            double[5] t;
            foreach(k;0..5){
                int mode=(rep+k)%5;
                if(mode==4){
                    t[4]=spectralRef(w,h,input.ptr,null,gold.ptr);
                    enforce(t[4]>0);
                }else{
                    g.optimizeUHD=false;
                    g.radixFive=(mode&1)!=0;g.directFinalFive=(mode&2)!=0;
                    g.stageSpectrum(input,w,h);
                    t[mode]=timed({g.residentFFT();g.residentFFT(true);});
                }
            }
            if(rep>=2)log.writefln("%s,%d,%.2f,%.2f,%.2f,%.2f,%.2f",engine,rep-1,t[0],t[1],t[2],t[3],t[4]);
        }
    }
}
void main(string[] args){
    if(args.length>1 && args[1]=="paired"){pairedFFT();return;}
    spectrum(args.length>1 && args[1]=="fft");
    if(args.length==1){tracks();video();}
}
