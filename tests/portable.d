import kiriscope;
import kiriscope.portable;
import kiriscope.compute : Backend;
import std.exception : enforce,collectException;
import std.math : abs;
import std.stdio;
void main(){
    foreach(b;[Backend.vulkan,Backend.directX12]){
        auto g=new PortableVision(b,b==Backend.vulkan?"build/kiri_vk.dll":"build/kiri_dx12.dll");
        scope(exit)g.close();
        writeln(b);
        foreach(n;[1080,2160,3840,4096]){
            auto input=new float[2*n];
            foreach(i,ref v;input)v=(i%31)/31.0f;
            auto z=input.dup;
            g.fft32InPlace(z,n,1);
            g.fft32InPlace(z,n,1,true);
            foreach(i,v;z)enforce(abs(v-input[i])<1e-4);
        }
        foreach(w;[1,5,16,39,127,320]){
            int h=w==1?1:15;
            auto a=Mat64f(w,h);
            auto z=new SpectrumValue[w*h];
            foreach(i,ref x;a.pixels){x=(i%47)/47.;z[i]=SpectrumValue(x,x/5);}
            auto original=z.dup,cpu=z.dup;
            fft2InPlace(cpu,w,h);
            g.fft2InPlace(z,w,h);
            foreach(i,v;z)enforce(abs(v.re-cpu[i].re)+abs(v.im-cpu[i].im)<0.005,"FFT");
            g.fft2InPlace(z,w,h,true);
            auto d=g.dct2(a),expected=dct2(a),t=g.dct2(d,true);
            foreach(i,v;z){
                enforce(abs(v.re-original[i].re)+abs(v.im-original[i].im)<1e-4,"inverse");
                enforce(abs(d.pixels[i]-expected.pixels[i])<1e-4,"DCT");
                enforce(abs(t.pixels[i]-a.pixels[i])<1e-4,"IDCT");
            }
        }
        // Non-square, incomplete transpose tile and a mixed-radix column.
        auto grid=new float[2*257*1080];
        foreach(i,ref v;grid)v=(i%53)/53.0f;
        auto originalGrid=grid.dup;
        g.fft32InPlace(grid,257,1080);
        g.fft32InPlace(grid,257,1080,true);
        foreach(i,v;grid)enforce(abs(v-originalGrid[i])<1e-4);
        auto resident=originalGrid.dup;
        g.stageSpectrum(resident,257,1080);
        g.residentFFT();
        enforce(collectException(g.readSpectrum(resident[1..$])) !is null);
        g.fft32InPlace(grid,257,1080);
        g.residentFFT(true);
        g.readSpectrum(resident);
        foreach(i,v;resident)enforce(abs(v-originalGrid[i])<1e-4);
        g.stageSpectrum(resident[0..2],1,1);
        g.residentFFT();
        g.readSpectrum(resident[0..2]);
        auto src=Mat8(321,211);
        uint seed=1;
        foreach(ref p;src.pixels){seed=1664525*seed+1013904223;p=cast(ubyte)(seed>>24);}
        auto a=detectOrb(src),p=g.detectOrb(src);
        enforce(a.length==p.length && p.length>100);
        int diff;int[4] diffs;
        foreach(i,v;p){
            enforce(abs(a[i].x-v.x)<0.001 && abs(a[i].y-v.y)<0.001 && a[i].score==v.score,"ranking");
            if(a[i].bits!=v.bits){diff++;diffs[v.level]++;}
        }
        writeln("descriptor differences ",diff,"/",p.length);
        writeln(diffs);enforce(diff<20);
        enforce(g.matchOrb(a,p)==matchOrb(a,p));
        g.stageOrb(1,src,333);
        g.pairOrb();
        auto pairs=g.readMatches();
        enforce(pairs.length>100 && pairs==matchOrb(p,g.readPoints(1),true,64));
        foreach(size;[17,500,4096]){
            g.parallelSelection=false;
            auto serial=g.detectOrb(src,size);
            g.parallelSelection=true;
            enforce(g.detectOrb(src,size)==serial,"parallel ranks changed");
            g.fusedPyramid=false;
            enforce(g.detectOrb(src,size)==serial,"fused Gaussian mismatch");
            g.fusedPyramid=true;
            g.cooperativeDescriptors=false;
            enforce(g.detectOrb(src,size)==serial,"descriptor mismatch");
            g.cooperativeDescriptors=true;
        }
        auto empty=Mat8(321,211);
        g.stageOrb(1,empty);g.pairOrb();
        enforce(!g.readMatches.length);
        g.stageOrb(0,Mat8(1,1));
        enforce(!g.readPoints(0).length);
    }
}
