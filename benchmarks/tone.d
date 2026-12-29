import kiriscope;
import std.stdio,std.exception,std.algorithm,std.math,std.datetime.stopwatch;
extern(C) void* refBegin();
extern(C) int refCube(void*,int,float*,float*);
extern(C) void refMatrix(const(float)*);
extern(C) void refEnd(void*);
extern(C) double refColor(void*,const(void)*,int,int,int,int,float*);
void main(string[] args){
    auto cv=refBegin();
    enforce(cv !is null);
    scope(exit)refEnd(cv);
    auto b=new NvBridge("build/kiri_nv.dll",args[1],NvTarget.directX12);
    scope(exit)b.close();
    bool matrix=args.length>2 && args[2]=="aces";
    b.setDisplay(DisplaySettings(matrix?DisplayMode.linear709:DisplayMode.rec709));
    if(matrix){
        auto profiles=new ColorProfiles("build/kiri_profiles.dll");
        scope(exit)profiles.close();
        auto cube=ColorCube.identity();
        profiles.ocio(cube.rgb,"ocio://default","Linear Rec.709 (sRGB)","ACEScg");
        b.setCube(cube);
        float[] basis=[1f,0f,0f,0f,1f,0f,0f,0f,1f];
        profiles.ocio(basis,"ocio://default","Linear Rec.709 (sRGB)","ACEScg");
        refMatrix(basis.ptr);
    }
    bool icc=args.length==5 && (args[2]=="icc" || args[2]=="adaptive" || args[2]=="auto" || (args[2]=="lab" || args[2]=="de00"));
    if(icc){
        auto profiles=new ColorProfiles("build/kiri_profiles.dll");
        scope(exit)profiles.close();
        ColorCube cube;
        if(args[2]=="auto" || (args[2]=="lab" || args[2]=="de00")){
            auto calibration=new NvBridge("build/kiri_nv.dll",args[1],NvTarget.directX12);
            scope(exit)calibration.close();
            calibration.setDisplay(DisplaySettings(DisplayMode.sRGB));
            NvFrame first;enforce(calibration.next(first));
            auto img=calibration.download();
            float[] rgb;
            for(int j=3;j<first.width*first.height;j+=211)rgb~=img.pixels[j*4..j*4+3];
            auto score=args[2]=="de00"?new CudaCubeEvaluator("build/kiri_accel.dll",true):null;
            scope(exit)if(score !is null)score.close();
            auto choice=(args[2]=="lab" || args[2]=="de00")?
                profiles.selectICC(args[3],args[4],.05,.6,129,RenderingIntent.relative,rgb,args[2]=="de00"?CubeMetric.de00DisplayP3:CubeMetric.labDisplayP3,true,score):
                profiles.selectICC(args[3],args[4],.00015,.003,129,RenderingIntent.relative,rgb);
            enforce(choice.accepted,"No LUT meets both sample error limits");
            cube=choice.cube;
        }else if(args[2]=="adaptive")cube=profiles.adaptiveICC(args[3],args[4]);
        else{
            cube=ColorCube.identity(129);
            profiles.icc(cube.rgb,args[3],args[4]);
        }
        b.setDisplay(DisplaySettings(DisplayMode.sRGB));
        b.setCube(cube);
        enforce(refCube(cv,cube.edge,cube.rgb.ptr,cube.remap.ptr)==0);
    }
    NvFrame f;
    writeln("frame,kiri_us,opencv_cuda_us,mae_rgb,max_rgb");
    foreach(i;0..144){
        enforce(b.next(f) && f.transfer==16 && f.primaries==9 && f.bits==10 && !f.fullRange);
        if(i!=0 && i!=72 && i!=143)continue;
        double[8] a,c;
        foreach(j;0..8){
            auto timer=StopWatch(AutoStart.yes);
            b.refresh();
            a[j]=timer.peek.total!"nsecs"/1000.;
            c[j]=refColor(cv,f.luma,f.pitch,f.width,f.height,icc?316:matrix?216:116,null);
            enforce(c[j]>=0);
        }
        sort(a[1..$]);sort(c[1..$]);
        auto img=b.download();
        auto other=Mat32f(f.width,f.height,4);
        enforce(refColor(cv,f.luma,f.pitch,f.width,f.height,icc?316:matrix?216:116,other.pixels.ptr)>=0);
        double err=0,total=0;
        foreach(k,v;img.pixels){
            if(k%4==3)continue;
            double diff=abs(v-other.pixels[k]);
            enforce(isFinite(diff));
            total+=diff;err=max(err,diff);
        }
        writefln("%d,%.2f,%.2f,%.9g,%.9g",i,a[4],c[4],total/(3*f.width*f.height),err);
        enforce(err<(icc?.01:.002));
    }
}
