import kiriscope;
import std.math : abs;
import std.exception : enforce;
import std.stdio;

void main(){
    auto gpu=new CudaVision("build/kiri_accel.dll");
    scope(exit)gpu.close();
    {
        import std.exception : collectException;
        auto dc=new float[2*37*35];
        foreach(i,ref v;dc)v=(i%2)?0:1;
        gpu.stageSpectrum(dc,37,35);
        gpu.residentFFT();
        enforce(collectException(gpu.frequencyFilter(0)) !is null);
        enforce(collectException(gpu.frequencyBand(.1f,.1f)) !is null);
        gpu.frequencySharpen(.1f);
        gpu.frequencyBand(.03f,.1f);
        gpu.residentFFT(true);
        gpu.readSpectrum(dc);
        foreach(v;dc)enforce(abs(v)<1e-4);
    }
    foreach(w;[1,2,5,15,64,127,180,320]){
        int h=w==1?1:37;
        auto a=Mat64f(w,h);
        auto z=new SpectrumValue[w*h];
        foreach(i,ref p;a.pixels){p=double(i%19)/19;z[i]=SpectrumValue(p,p/3);}
        auto v=new float[2*w*h];
        foreach(i,x;z){v[2*i]=cast(float)x.re;v[2*i+1]=cast(float)x.im;}
        auto original=v.dup;
        gpu.stageSpectrum(v,w,h);
        gpu.residentFFT();
        gpu.fft32InPlace(v,w,h);
        gpu.fft32InPlace(v,w,h,true);
        foreach(j,x;v)enforce(abs(x-original[j])<0.00001);
        gpu.residentFFT(true);
        gpu.readSpectrum(v);
        foreach(j,x;v)enforce(abs(x-original[j])<0.00001);
        auto cpu=a.dct2(),dev=gpu.dct2(a),back=gpu.dct2(dev,true);
        auto f=z.dup,g=z.dup;
        fft2InPlace(f,w,h);
        gpu.fft2InPlace(g,w,h);
        foreach(i,p;g)enforce(abs(p.re-f[i].re)+abs(p.im-f[i].im)<1e-8);
        gpu.fft2InPlace(g,w,h,true);
        auto base=cpu.pixels,rt=back.pixels,src=a.pixels;
        foreach(i,p;dev.pixels){
            enforce(abs(p-base[i])<1e-9 && abs(rt[i]-src[i])<1e-9);
            enforce(abs(g[i].re-z[i].re)+abs(g[i].im-z[i].im)<1e-9);
        }
    }
    auto a=Mat8(323,193).roi(1,1,319,189);
    uint r=56;
    foreach(y;0..a.height)foreach(ref v;a.row(y)){r=1664525*r+1013904223;v=cast(ubyte)(r>>24);}
    auto p=detectOrb(a),q=gpu.detectOrb(a);
    enforce(p.length==q.length && p.length>100);
    {
        import kiriscope.compute : Backend,Context;
        import kiriscope.anchorflow : CudaAnchorFlow;
        auto ctx=Context.open(Backend.cuda,"build/kiri_cuda.dll");
        scope(exit)ctx.close();
        enforce(gpu.trackOrb(Mat8(64,64),ctx) is null);
        auto t=gpu.trackOrb(a,ctx);
        scope(exit)t.close();
        enforce(t.length==p.length);
        auto next=Mat8(a.width,a.height);
        a.copyTo(next);
        auto results=new FlowResult[t.length];
        auto anchored=new CudaAnchorFlow(ctx,"build/kiri_accel.dll",a);
        scope(exit)anchored.close();
        auto blank=Mat8(a.width,a.height);
        foreach(i;0..3){
            anchored.advance(blank,results);
            foreach(hit;results)enforce(!hit.found);
        }
        anchored.advance(next,results);
        size_t recovered;
        foreach(j,hit;results)if(hit.found && abs(hit.position.x-p[j].x)<.1 && abs(hit.position.y-p[j].y)<.1)recovered++;
        enforce(recovered>p.length/2);
        foreach(i;0..2){
            t.advance(next.pixels);
            t.download(results);
            size_t good;
            foreach(j,hit;results)if(hit.found && abs(hit.position.x-p[j].x)<.1 && abs(hit.position.y-p[j].y)<.1)good++;
            enforce(good>p.length/2);
        }
    }
    int diff;
    foreach(i,x;p){
        enforce(x.x==q[i].x && x.y==q[i].y && x.score==q[i].score);
        if(x.bits!=q[i].bits)diff++;
    }
    writeln("different descriptors ",diff,"/",p.length);
    enforce(diff<=2);
    foreach(mutual;[false,true])
        enforce(matchOrb(p,q,mutual)==gpu.matchOrb(p,q,mutual));
    gpu.stageOrb(0,a);
    gpu.stageOrb(1,a,333);
    gpu.pairOrb();
    auto matches=gpu.readMatches();
    enforce(matches.length>100 && matches==matchOrb(gpu.readPoints(0),gpu.readPoints(1),true,64));
    auto empty=Mat8(96,96);
    gpu.stageOrb(1,empty);
    gpu.pairOrb();
    enforce(!gpu.readMatches().length);
    {
        import std.exception : collectException;
        foreach(c;[3,4]){
            auto queue=new CudaVideoQueue("build/kiri_cuda.dll",37,23,c);
            scope(exit)queue.close();
            auto frame=new ubyte[37*23*c],dst=frame.dup;
            enforce(collectException(queue.receive(dst)) !is null);
            frame[]=200;queue.submit(frame);
            frame[]=0;queue.submit(frame,128);
            enforce(queue.pending==2 && collectException(queue.submit(frame)) !is null);
            if(!queue.receive(dst,false))enforce(queue.receive(dst));
            foreach(v;dst)enforce(v==200);
            queue.submit(frame,128,true);
            queue.receive(dst);
            foreach(v;dst)enforce(v==100);
            queue.receive(dst);
            foreach(v;dst)enforce(v==0);
            enforce(!queue.pending);
            auto batch=new CudaPinnedBatch("build/kiri_cuda.dll",frame.length,3);
            scope(exit)batch.close();
            batch.input[]=0;
            batch.input[0..frame.length]=200;
            queue.process(batch,128,true);
            foreach(i,v;batch.output)enforce(v==[200,100,50][i/frame.length]);
            queue.process(batch,128);
            enforce(batch.output[0]==125);
            queue.submit(frame);
        }
    }
    writeln("accelerator passed");
}
