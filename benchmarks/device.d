import kiriscope;
import kiriscope.compute : Backend;
import kiriscope.portable;
import std.file,std.stdio,std.exception,std.algorithm,std.math,std.datetime.stopwatch;
struct Pair {float x,y,u,v;}
extern(C) void* refBegin();
extern(C) void refEnd(void*);
extern(C) double refSpectrum(void*,int,int,int,float*,float*);
extern(C) double refOrb(void*,int,int,ubyte*,ubyte*,Pair*,int*);
extern(C) double refColor(void*,const(void)*,int,int,int,int,float*);

double median(double delegate() run){
    enforce(run()>=0);
    double[7] times;
    foreach(ref t;times){t=run();enforce(t>=0);}
    sort(times[]);return times[3];
}
double measure(void delegate() run){
    return median({
        StopWatch sw;sw.start();run();sw.stop();
        return sw.peek.total!"nsecs"/1e3;
    });
}
void main(){
    auto cv=refBegin();
    enforce(cv !is null);
    scope(exit)refEnd(cv);
    auto cu=new CudaVision("build/kiri_accel.dll");
    scope(exit)cu.close();
    auto vk=new PortableVision(Backend.vulkan,"build/kiri_vk.dll");
    scope(exit)vk.close();
    auto dx=new PortableVision(Backend.directX12,"build/kiri_dx12.dll");
    scope(exit)dx.close();
    auto log=File("build/device.csv","w");
    log.writeln("op,width,height,backend,us,max_vs_double,max_vs_cv");
    enum names=["opencv_cuda","cuda","vulkan","dx12","vulkan_point","dx12_point"];
    enum spectrumNames=["opencv_cuda","cuda","vulkan","dx12","cuda32","vulkan_global","dx12_global"];
    foreach(shape;[[256,256],[320,180],[640,360],[257,127]])foreach(cosine;[false,true]){
        int w=shape[0],h=shape[1],n=w*h;
        auto plane=Mat64f(w,h);
        auto z=new SpectrumValue[n];
        auto floats=new float[cosine?n:2*n];
        auto cvResult=new float[floats.length];
        uint seed=37;
        foreach(i,ref x;plane.pixels){
            seed=seed*1664525+1013904223;
            x=cast(float)((seed>>24)/255.);
            z[i]=SpectrumValue(x,0);
            if(cosine)floats[i]=cast(float)x;
            else{floats[2*i]=cast(float)x;floats[2*i+1]=0;}
        }
        auto target=new double[floats.length];
        if(cosine)target=dct2(plane).pixels;
        else{
            auto f=z.dup;fft2InPlace(f,w,h);
            foreach(i,p;f){target[2*i]=p.re;target[2*i+1]=p.im;}
        }
        foreach(index,name;spectrumNames){
            if(cosine && index==4)continue;
            double us;
            auto result=new double[target.length];
            if(!index){
                us=median({return refSpectrum(cv,w,h,cosine,floats.ptr,cvResult.ptr);});
                foreach(i,x;cvResult)result[i]=x;
            }else if(index==4){
                auto temp=floats.dup;
                us=measure({temp[]=floats[];cu.fft32InPlace(temp,w,h);});
                foreach(j,x;temp)result[j]=x;
            }else{
                auto g=(index==2||index==5)?vk:dx;
                if(index!=1)g.sharedMemory=index<5;
                auto input=z.dup;
                Mat64f dst;
                us=measure({
                    if(cosine)dst=index==1?cu.dct2(plane):g.dct2(plane);
                    else{
                        input[]=z[];
                        if(index==1)cu.fft2InPlace(input,w,h);
                        else g.fft2InPlace(input,w,h);
                    }
                });
                if(cosine)result=dst.pixels;
                else foreach(i,v;input){result[2*i]=v.re;result[2*i+1]=v.im;}
            }
            double err=0,delta=0;
            foreach(i,v;result){
                enforce(isFinite(v));
                err=max(err,abs(v-target[i]));delta=max(delta,abs(v-cvResult[i]));
            }
            log.writefln("%s,%s,%s,%s,%.2f,%.8g,%.8g",cosine?"dct":"fft",w,h,name,us,err,delta);
            log.flush();
            enforce(err<(cosine?0.01:0.25));
        }
    }
    auto orb=File("build/device_orb.csv","w");
    orb.writeln("clip,frame,kind,backend,us,matches,correct");
    enum w=640,h=360,n=w*h;
    foreach(clip;["bear","backpack","paragliding-launch"]){
        auto data=cast(ubyte[])std.file.read("build/"~clip~".gray");
        enforce(data.length==6*n);
        foreach(i;0..3)foreach(shift;[true,false]){
            int base=i*2*n;
            auto a=Mat8.wrap(data[base..base+n],w,h);
            auto b=Mat8.wrap(data[base+n..base+2*n],w,h);
            if(shift){
                b=Mat8(w,h);
                foreach(y;4..h)b.row(y)[7..$]=a.row(y-4)[0..$-7];
            }
            foreach(index,name;names){
                auto pairs=new Pair[4096];
                int count;
                double us;
                if(!index)us=median({return refOrb(cv,w,h,a.pixels.ptr,b.pixels.ptr,pairs.ptr,&count);});
                else{
                    OrbPoint[] p,q;
                    BinaryMatch[] m;
                    us=measure({
                        if(index==1){
                            cu.stageOrb(0,a);cu.stageOrb(1,b);cu.pairOrb();
                            m=cu.readMatches();p=cu.readPoints(0);q=cu.readPoints(1);
                        }else{
                            auto g=index%2==0?vk:dx;
                            g.cooperativeDescriptors=index<4;
                            g.stageOrb(0,a);g.stageOrb(1,b);g.pairOrb();
                            m=g.readMatches();p=g.readPoints(0);q=g.readPoints(1);
                        }
                    });
                    foreach(r;m){
                        auto x=p[r.query],y=q[r.train];
                        pairs[count++]=Pair(cast(float)x.x,cast(float)x.y,cast(float)y.x,cast(float)y.y);
                    }
                }
                int hits;
                if(shift)foreach(p;pairs[0..count]){
                    double ex=p.u-p.x-7,dy=p.v-p.y-4;
                    if(ex*ex+dy*dy<=4)hits++;
                }
                orb.writefln("%s,%s,%s,%s,%.2f,%s,%s",clip,4+i*8,shift?"shift":"natural",name,us,count,shift?hits:-1);
                orb.flush();
                enforce(!shift || hits>0);
            }
        }
    }
    foreach(target;[NvTarget.directX11,NvTarget.directX12])
    foreach(path;["smpte2084","arib-std-b67"]){
        auto bridge=new NvBridge("build/kiri_nv.dll","build/"~path~".mp4",target);
        scope(exit)bridge.close();
        NvFrame f;
        enforce(bridge.next(f));
        auto outCV=Mat32f(f.width,f.height,4);
        auto cvTime=median({return refColor(cv,f.luma,f.pitch,f.width,f.height,f.transfer,null);});
        auto kiriTime=measure({bridge.refresh();});
        double err=0,total=0;
        size_t frames;
        do{
            auto dst=bridge.download();
            enforce(refColor(cv,f.luma,f.pitch,f.width,f.height,f.transfer,outCV.pixels.ptr)>=0);
            auto refPixels=outCV.pixels;
            foreach(i,v;dst.pixels){
                auto diff=abs(v-refPixels[i]);enforce(isFinite(diff));
                err=max(err,diff);total+=diff;
            }
            frames++;
        }while(bridge.next(f));
        writeln(path," max ",err," mae ",total/(frames*outCV.pixels.length));
        auto label=target==NvTarget.directX11?"d3d11":"d3d12";
        log.writefln("%s,3840,2160,opencv_cuda_vs_%s,%.2f,,0",path,label,cvTime);
        log.writefln("%s,3840,2160,cuda_%s,%.2f,,%.8g",path,label,kiriTime,err);
        log.flush();enforce(frames==8 && err<0.001);
    }
}
