import kiriscope;
import std.math : abs,pow,exp,isFinite;
import std.algorithm : max,clamp;
import std.stdio;
import std.exception : enforce;
import std.exception : collectException;
double decode(double x,int transfer){
    x=clamp(x,0.,1.);
    if(transfer==18)return x<=.5?x*x/3:(exp((x-.55991073)/.17883277)+.28466892)/12;
    double p=pow(x,32./2523);
    return pow(max(0.,p-3424./4096)/(2413./128-2392./128*p),16384./2610);
}
void main(string[] args){
    auto orb=new CudaVision("build/kiri_accel.dll");
    scope(exit)orb.close();
    if(args.length>1){
        auto video=new NvBridge("build/kiri_nv.dll",args[1]);
        scope(exit)video.close();
        NvFrame f;
        foreach(i;0..2){
            enforce(video.next(f) && f.bits==8 && f.luma && f.texture);
            orb.stageDeviceOrb(i,f.luma,f.pitch,f.width,f.height);
            enforce(orb.readPoints(i).length>0);
        }
        orb.pairOrb();
        writeln("direct NVDEC matches ",orb.readMatches.length);
    }
    foreach(target;[NvTarget.directX11,NvTarget.directX12])foreach(transfer;[16,18]){
        auto file=transfer==16?"build/smpte2084.mp4":"build/arib-std-b67.mp4";
        auto video=new NvBridge("build/kiri_nv.dll",file,target);
        scope(exit)video.close();
        NvFrame f;
        int count;
        double worst=0;
        long pts=long.min;
        while(video.next(f)){
            if(!count)writeln(target," ",f.width,"x",f.height," transfer ",f.transfer);
            enforce(f.primaries==9 && f.matrix==9 && f.transfer==transfer && f.bits==10 &&
                    f.width==3840 && f.height==2160 && f.microseconds>pts && !f.fullRange);
            pts=f.microseconds;
            auto image=video.download();
            foreach(y;0..3)foreach(x;0..16){
                double Y=((x+count)%16)*58/876.,U=(y-1)*64/896.,V=(1-y)*48/896.;
                double R=Y+1.4746*V,B=Y+1.8814*U,G=(Y-.2627*R-.0593*B)/.678;
                auto row=image.row(y*720+360);
                int j=4*(x*240+120);
                foreach(k,v;[R,G,B]){
                    enforce(isFinite(row[j+k]));
                    worst=max(worst,abs(row[j+k]-decode(v,transfer)));
                }
                enforce(row[j+3]==1);
            }
            count++;
        }
        writeln("frames ",count," max ",worst);
        enforce(count==8 && worst<0.0002);
        if(target!=NvTarget.directX12)continue;
        foreach(mode;[DisplayMode.sourceLinear,DisplayMode.rec709]){
            import std.file : read;
            ubyte[] reference;
            foreach(route;[target,NvTarget.encodeOnly]){
                auto encoder=new NvBridge("build/kiri_nv.dll",file,route);
                scope(exit)encoder.close();
                enforce(collectException(encoder.beginEncode(60,1)) !is null);
                enforce(collectException(encoder.setDisplay(DisplaySettings(mode,500,200))) !is null);
                encoder.setDisplay(DisplaySettings(mode));
                auto path="build/check.hevc";
                auto output=File(path,"wb");
                foreach(i;0..8){
                    enforce(encoder.next(f));
                    if(!i){
                        if(route==NvTarget.encodeOnly){
                            enforce(!f.texture && f.luma);
                            enforce(collectException(encoder.download()) !is null);
                        }
                        encoder.beginEncode(60,1,18,transfer==18?3:1);
                        enforce(collectException(encoder.setDisplay(DisplaySettings.init)) !is null);
                    }
                    if(mode==DisplayMode.rec709){
                        int capacity=transfer==18?3:1;
                        if(i>=capacity)output.rawWrite(encoder.collectEncode());
                        encoder.queueEncode(i%2==0);
                        if(i+1>=capacity)enforce(collectException(encoder.queueEncode()) !is null);
                        enforce(collectException(encoder.finishEncode()) !is null);
                        if(i==7)foreach(j;0..capacity)output.rawWrite(encoder.collectEncode());
                    }else output.rawWrite(encoder.encodeFrame());
                }
                encoder.finishEncode();
                output.close();
                auto check=new NvBridge("build/kiri_nv.dll",path,target);
                scope(exit)check.close();
                int decoded;
                while(check.next(f)){
                    enforce(f.bits==10 && f.transfer==(mode==DisplayMode.rec709?1:transfer));
                    enforce(f.primaries==(mode==DisplayMode.rec709?1:9));
                    decoded++;
                }
                enforce(decoded==8);
                if(route==target)reference=cast(ubyte[])read(path);
                else enforce(reference==cast(ubyte[])read(path),"HEVC mismatch");
            }
        }
    }
}
