import kiriscope;
import std.stdio,std.algorithm,std.math,std.exception,std.datetime.stopwatch;
void main(string[] args){
    auto profiles=new ColorProfiles("build/kiri_profiles.dll");
    scope(exit)profiles.close();
    auto cube=ColorCube.identity(33);
    auto original=cube.rgb.dup;
    profiles.icc(cube.rgb,args[1],args[1]);
    double diff=0;
    foreach(i,x;cube.rgb)diff=max(diff,abs(x-original[i]));
    writeln("ICC identity max ",diff);
    enforce(diff==0);
    cube.rgb[]=original[];
    enum config="ocio://default";
    enum src="Linear Rec.709 (sRGB)";
    enum dst="ACEScg";
    profiles.ocio(cube.rgb,config,src,dst);
    auto b=new NvBridge("build/kiri_nv.dll",args[2],NvTarget.directX12);
    scope(exit)b.close();
    b.setDisplay(DisplaySettings(DisplayMode.linear709));
    NvFrame f;enforce(b.next(f));
    auto frame=b.download();
    float[] samples;
    for(int i=0;i<f.width*f.height;i+=97)samples~=frame.pixels[i*4..i*4+3];
    profiles.ocio(samples,config,src,dst);
    b.setCube(cube);
    double[9] times;
    foreach(ref t;times){
        auto timer=StopWatch(AutoStart.yes);
        b.refresh();t=timer.peek.total!"nsecs"/1000.;
    }
    sort(times[]);
    auto result=b.download();
    double peak=0,total=0;
    foreach(i,v;samples){
        double e=abs(result.pixels[(i/3)*97*4+i%3]-v);
        enforce(isFinite(e));peak=max(peak,e);total+=e;
    }
    writeln("OCIO GPU us ",times[4]," max ",peak," MAE ",total/samples.length);
    enforce(peak<0.001);
    b.setCube();
    enforce(b.download().pixels==frame.pixels);
    b.setDisplay(DisplaySettings(DisplayMode.sRGB));
    auto report=File("build/icc.csv","w");
    report.writeln("frame,edge,adaptive,us,max_rgb,mae_rgb");
    foreach(i;0..144){
        if(i)enforce(b.next(f));
        if(i!=0 && i!=72 && i!=143)continue;
        b.setCube();
        frame=b.download();
        samples.length=0;
        for(int j=0;j<f.width*f.height;j+=97)samples~=frame.pixels[j*4..j*4+3];
        profiles.icc(samples,args[1],args[3]);
        foreach(size;[65,81,97,129])foreach(adaptive;[false,true]){
            if(adaptive && size==129)continue;
            if(adaptive)cube=profiles.adaptiveICC(args[1],args[3],size);
            else{
                cube=ColorCube.identity(size);
                profiles.icc(cube.rgb,args[1],args[3]);
            }
            b.setCube(cube);
            foreach(ref t;times){
                auto timer=StopWatch(AutoStart.yes);
                b.refresh();t=timer.peek.total!"nsecs"/1000.;
            }
            sort(times[]);
            result=b.download();peak=0;total=0;
            foreach(j,v;samples){
                double e=abs(result.pixels[(j/3)*97*4+j%3]-v);
                enforce(isFinite(e));peak=max(peak,e);total+=e;
            }
            report.writefln("%s,%s,%s,%.2f,%.9g,%.9g",i,size,adaptive,times[4],peak,total/samples.length);
            report.flush();
            enforce(peak<0.01 && total/samples.length<0.001);
        }
    }
}
