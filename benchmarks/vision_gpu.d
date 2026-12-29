import kiriscope;
import std.stdio,std.file,std.datetime.stopwatch,std.algorithm,std.exception,std.math,std.string;

struct Pair {float x,y,u,v;}
extern(C) const(char)* versionNext();
extern(C) double compareNext(int,int,int,int,ubyte*,double*,double*,int*);
extern(C) double realOrb(ubyte*,ubyte*,int,int,Pair*,int*);
extern(C) int flowCheck(ubyte*,ubyte*,int,int,Pair*,int,int*);
extern(C) double halfResize(ubyte*,int,int,ubyte*);

double median(double delegate() run){
    run();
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
    writeln(versionNext().fromStringz);
    version(Previous){
        auto times=File("build/baseline.csv","w");
        auto orb=File("build/baseline_orb.csv","w");
        enum methods=1;
    }else{
        auto times=File("build/vision_gpu.csv","w");
        auto orb=File("build/real_orb.csv","w");
        auto gpu=new CudaVision("build/kiri_accel.dll");
        scope(exit)gpu.close();
        enum methods=3;
    }
    times.writeln("op,w,h,cpu_us,cuda_us,cv1_us,cpu_max,cuda_max");
    int[6] stats;
    foreach(shape;[[256,256],[320,180],[640,360],[257,127]]){
        int w=shape[0],h=shape[1],n=w*h;
        auto src=Mat64f(w,h);
        uint seed=37;
        foreach(ref p;src.pixels){seed=1664525*seed+1013904223;p=(seed>>24)/255.;}
        auto z=new SpectrumValue[n];
        auto expected=new double[2*n];
        foreach(op;[4,5]){
            auto cv=median({return compareNext(op,w,h,2,cast(ubyte*)src.pixels.ptr,src.pixels.ptr,
                                                 expected.ptr,stats.ptr);});
            double[2] t,e;
            t[]=0;e[]=0;
            foreach(i;0..min(2,methods)){
                Mat64f result;
                t[i]=measure({
                    if(op==4){
                        foreach(j,x;src.pixels)z[j]=SpectrumValue(x,0);
                        if(!i)fft2InPlace(z,w,h);
                        else version(Previous){}else gpu.fft2InPlace(z,w,h);
                    }else{
                        if(!i)result=dct2(src);
                        else version(Previous){}else result=gpu.dct2(src);
                    }
                });
                if(op==4)foreach(j,v;z){
                    e[i]=max(e[i],abs(v.re-expected[2*j]),abs(v.im-expected[2*j+1]));
                }else foreach(j,v;result.pixels)e[i]=max(e[i],abs(v-expected[j]));
                enforce(e[i]<1e-7);
            }
            times.writefln("%s,%s,%s,%.2f,%.2f,%.2f,%.5g,%.5g",
                op==4?"fft":w==257?"dct_matrix_ref":"dct",w,h,t[0],t[1],cv,e[0],e[1]);
        }
    }
    enum w0=640,h0=360,n0=w0*h0;
    orb.writeln("clip,frame,mode,method,us,accepted,verified,correct");
    foreach(name;["bear","backpack","paragliding-launch"]){
        auto data=cast(ubyte[])std.file.read("build/"~name~".gray");
        enforce(data.length==6*n0);
        foreach(pair;0..3){
            int base=pair*2*n0;
            auto a=Mat8.wrap(data[base..base+n0],w0,h0);
            if(!pair && name=="bear"){
                auto f=new VectorFilters();
                Mat8 dst;
                foreach(op;[0,1]){
                    double[] k=[0,-1,0,-1,5,-1,0,-1,0];
                    auto bytes=new ubyte[n0];
                    auto expected=new double[n0];
                    auto cv=median({
                        if(!op)return halfResize(a.pixels.ptr,w0,h0,bytes.ptr);
                        return compareNext(1,w0,h0,2,a.pixels.ptr,expected.ptr,expected.ptr,stats.ptr);
                    });
                    auto t=measure({
                        if(!op)f.resizeInto(a,dst,w0/2,h0/2);
                        else f.filterInto(a,dst,k,3);
                    });
                    double err=0;
                    foreach(i,p;dst.pixels)err=max(err,abs(p-(op?expected[i]:double(bytes[i]))));
                    enforce(!err);
                    times.writefln("%s,640,360,%.2f,0,%.2f,%s,0",op?"sharpen":"half",t,cv,err);
                }
            }
            foreach(natural;[false,true]){
                auto b=Mat8.wrap(data[base+n0..base+2*n0],w0,h0);
                if(!natural){
                    b=Mat8(w0,h0);
                    foreach(y;4..h0)b.row(y)[7..$]=a.row(y-4)[0..$-7];
                }
                foreach(method;0..methods){
                    auto pairs=new Pair[4096];
                    int count;
                    double t;
                    if(method==2){
                        t=median({return realOrb(a.pixels.ptr,b.pixels.ptr,w0,h0,pairs.ptr,&count);});
                    }else{
                        OrbPoint[] p,q;
                        BinaryMatch[] m;
                        t=measure({
                            if(!method){
                                p=detectOrb(a);q=detectOrb(b);m=matchOrb(p,q,true,64);
                            }else version(Previous){}else{
                                p=gpu.detectOrb(a);q=gpu.detectOrb(b);m=gpu.matchOrb(p,q,true,64);
                            }
                        });
                        foreach(r;m){
                            auto x=p[r.query],y=q[r.train];
                            pairs[count++]=Pair(cast(float)x.x,cast(float)x.y,cast(float)y.x,cast(float)y.y);
                        }
                    }
                    int good,valid;
                    if(natural){
                        good=flowCheck(a.pixels.ptr,b.pixels.ptr,w0,h0,pairs.ptr,count,&valid);
                        enforce(good>=0);
                    }else{
                        valid=count;
                        foreach(r;pairs[0..count]){
                            double x=r.u-r.x-7,y=r.v-r.y-4;
                            if(x*x+y*y<=4)good++;
                        }
                    }
                    orb.writefln("%s,%s,%s,%s,%.2f,%s,%s,%s",name,4+8*pair,
                        natural?"adjacent":"shift",["d","cuda","opencv"][method],t,count,valid,good);
                    orb.flush();
                }
            }
        }
    }
}
