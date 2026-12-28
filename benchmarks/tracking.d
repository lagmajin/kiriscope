import kiriscope;
import kiriscope.compute;
import std.file : read,readText;
import std.stdio;
import std.string;
import std.conv;
import std.math;
import std.algorithm;
import std.datetime.stopwatch;
import std.exception;

extern(C) {
    const(char)* cvInit(int);
    void cvStep(Point*,Point*);
    void cvPair(int,ubyte*,ubyte*,Point*,int,Point*,ubyte*);
}
struct Metric {
    long[] ns;
    int accepted, correct, mismatch;
    double sum = 0, peak = 0;
    void report(string label) {
        ns.sort;
        writefln("%s,%d,%.2f,%.2f,%d,%d,%.7g,%d,%.7g",label,ns.length,
                 ns[$/2]/1000.,ns[($*95)/100]/1000.,accepted,correct,
                 sum/accepted,mismatch,peak);
    }
}
double dist(Point a,Point b) { return hypot(a.x-b.x,a.y-b.y); }
void main(string[] args) {
    enforce(args.length==3,"bench data-directory/ cuda-library");
    auto ctx=Context.open(Backend.cuda,args[2]);
    scope(exit) ctx.close();
    enum n=256;
    writeln("OpenCV ",cvInit(n).fromStringz);
    writeln("test,calls,median_us,p95_us,accepted,within4,mean_error,disagree_cpu,max_delta_cpu");
    string[] names=["cpu","cuda","opencv"];
    auto cpu=new Kalman2D[n],gpu=cpu.dup;
    auto z=new Point[n],outCV=z.dup;
    Metric[3] km;
    foreach(t;0..105) {
        foreach(i,ref p;z) p=t%20>=14 ? Point(double.nan,double.nan) :
            Point(i+t+sin(t+i*1.),i+2*t+cos(t+i*1.));
        auto sw=StopWatch(AutoStart.yes);
        foreach(i,ref k;cpu) {
            k.predict();
            if(isFinite(z[i].x)) k.correct(z[i]);
        }
        auto a=sw.peek.total!"nsecs";
        sw.reset();
        ctx.kalmanStep(gpu,z);
        auto b=sw.peek.total!"nsecs";
        sw.reset();
        cvStep(z.ptr,outCV.ptr);
        auto c=sw.peek.total!"nsecs";
        if(t<5)continue;
        foreach(m,dt;[a,b,c]) {
            km[m].ns~=dt;
            foreach(i;0..n) {
                auto p=[cpu[i].position,gpu[i].position,outCV[i]][m];
                auto e=dist(p,Point(i+t,i+2*t));
                km[m].peak=max(km[m].peak,dist(cpu[i].position,p));
                km[m].sum+=e;
                km[m].accepted++;
                km[m].correct+=e<=4;
            }
        }
    }
    foreach(m,ref r;km)r.report("kalman-"~names[m]);
    string base=args[1];
    Point[][6][29] gt;
    bool[][6][29] visible;
    foreach(line;readText(base~"tracks.csv").splitLines){
        auto r=line.split(",");
        int id=r[0].to!int,t=r[2].to!int;
        if(t>5)continue;
        gt[id][t]~=Point(r[3].to!double,r[4].to!double);
        visible[id][t]~=r[5]=="1";
    }
    int total;
    Metric[3][2] stats;
    foreach(id;0..29){
        auto data=cast(ubyte[])read(base~"tap-"~id.to!string~".gray");
        auto a=Image(256,256),b=Image(256,256);
        foreach(t;1..6){
            a.pixels[]=data[(t-1)*65536..t*65536];
            b.pixels[]=data[t*65536..(t+1)*65536];
            Point[] p;
            Point[] truth;
            foreach(j,v;gt[id][t-1])if(visible[id][t-1][j]&&visible[id][t][j]){
                p~=v;truth~=gt[id][t][j];
            }
            if(!p.length)continue;
            total+=p.length;
            foreach(flow;0..2) {
                Point[][3] pos;
                ubyte[][3] ok;
                foreach(m;0..3) {
                    auto q=pos[m]=new Point[p.length];
                    auto flags=ok[m]=new ubyte[p.length];
                    foreach(rep;0..(id==0&&t==1?4:1)) {
                        auto sw=StopWatch(AutoStart.yes);
                        if(m==2)cvPair(flow,a.pixels.ptr,b.pixels.ptr,p.ptr,cast(int)p.length,q.ptr,flags.ptr);
                        else if(flow) {
                            auto f=m==0?opticalFlow(a,b,p):ctx.opticalFlow(a,b,p);
                            foreach(i,v;f){q[i]=v.position;flags[i]=v.found;}
                        } else {
                            auto f=m==0?new TemplateMatch[p.length]:ctx.matchTemplates(a,b,p,p,16);
                            foreach(i,ref v;f){
                                if(m==0)v=matchTemplate(a,b,p[i],p[i],16);
                                q[i]=v.position;flags[i]=v.found;
                            }
                        }
                        auto dt=sw.peek.total!"nsecs";
                        if(id||t!=1||rep==3)stats[flow][m].ns~=dt;
                    }
                    foreach(i,v;truth){
                        auto r=&stats[flow][m];
                        r.mismatch+=flags[i]!=ok[0][i];
                        if(!flags[i])continue;
                        auto e=dist(q[i],v);
                        enforce(isFinite(e));
                        r.sum+=e;r.accepted++;r.correct+=e<=4;
                        if(ok[0][i])r.peak=max(r.peak,dist(q[i],pos[0][i]));
                    }
                }
            }
        }
    }
    enforce(total==2593);
    foreach(i,ref group;stats)foreach(m,ref r;group)
        r.report((i?"flow-":"ncc-")~names[m]);
}
