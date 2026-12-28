import kiriscope;
import std.stdio,std.exception,std.datetime.stopwatch,std.math,std.algorithm;
import std.string : fromStringz;

extern(C) const(char)* referenceVersion();
extern(C) double reference(int,ubyte*,int,int,int,int,double*,size_t);

enum names=["rgb-gray","resize","gaussian7","box7","sobelX","dilate5","open5",
            "warpAffine","equalize","integral","distance","components","threshold","median3","adaptive","canny"];
enum limits=[0.0,1,1,0,0,0,0,0,1,0,0.00001,0,0,0,0,255];

void measure(T)(int op, Mat8 input, Mat!T delegate() run, File log){
    double[5] cv,kiri;
    auto output=run();
    auto expected=new double[output.pixels.length];
    double oracle(){
        auto t=reference(op,input.row(0).ptr,input.width,input.height,input.channels,
                         cast(int)input.stride,expected.ptr,expected.length);
        enforce(t>=0,names[op]);
        return t;
    }
    oracle();
    foreach(i;0..5){
        if(i%2==0)cv[i]=oracle();
        StopWatch sw;sw.start();
        output=run();
        sw.stop();
        kiri[i]=sw.peek.total!"nsecs"/1000.;
        if(i%2)cv[i]=oracle();
    }
    sort(cv[]);sort(kiri[]);
    double worst=0,sum=0;
    size_t changed;
    foreach(i,v;output.pixels){
        auto d=abs(double(v)-expected[i]);
        enforce(isFinite(d));
        sum+=d;worst=max(worst,d);
        if(d>0)changed++;
    }
    log.writefln("%s,%d,%d,%d,%s,%.3f,%.3f,%.9f,%.9f,%d",referenceVersion().fromStringz,
        input.width,input.height,input.channels,names[op],cv[2],kiri[2],sum/expected.length,worst,changed);
    log.flush();
    enforce(worst<=limits[op],names[op]);
    if(op==15)enforce(changed<=expected.length/100,"Canny: more than 1% disagreement");
}

void main(){
    referenceVersion(); // Set the OpenCV thread count before the first warmup.
    auto log=File("build/foundation.csv","w");
    log.writeln("opencv,width,height,channels,op,opencvUs,kiriUs,mae,maxAbs,changed");
    uint seed=42;
    foreach(w;[17,257,640]){
        int h=w==17?13:w==257?191:360;
        auto rgb=Mat8(w+5,h+2,3).roi(2,1,w,h);
        foreach(y;0..h)foreach(ref p;rgb.row(y)){
            seed=1664525*seed+1013904223;p=cast(ubyte)(seed>>24);
        }
        auto gray=rgb.cvtColor(ColorConversion.rgbToGray);
        auto mask=gray.binaryMask(155);
        double[6] shift=[1,0,2.5,0,1,-1.25];
        measure(0,rgb,()=>rgb.cvtColor(ColorConversion.rgbToGray),log);
        measure(1,rgb,()=>rgb.resize(w/2+1,h/2+1),log);
        measure(2,gray,()=>gray.gaussianBlur(3,1),log);
        measure(3,gray,()=>gray.boxBlur(3,3),log);
        measure(4,gray,()=>gray.sobel(),log);
        measure(5,gray,()=>gray.morphology(Morphology.dilate,2,2),log);
        measure(6,gray,()=>gray.morphology(Morphology.open,2,2),log);
        measure(7,gray,()=>gray.warpAffine(shift,w,h),log);
        measure(8,gray,()=>gray.equalizeHist(),log);
        measure(9,gray,()=>gray.integralImage(),log);
        measure(10,mask,()=>mask.distanceTransform(),log);
        measure(11,mask,()=>mask.connectedComponents().labels,log);
        measure(12,gray,()=>gray.binaryMask(127),log);
        measure(13,gray,()=>gray.medianBlur(1),log);
        measure(14,gray,()=>gray.adaptiveMeanThreshold(3,3),log);
        measure(15,gray,()=>gray.canny(80,160),log);
    }
}
