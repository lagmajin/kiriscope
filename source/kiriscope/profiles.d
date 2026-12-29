module kiriscope.profiles;
import kiriscope.accelerate : NativePlugin;
import std.algorithm : canFind;
import std.exception : enforce;
import std.math : isFinite;
import std.path : absolutePath;
import std.string : toStringz,fromStringz;
import std.utf : toUTF16z;

enum RenderingIntent : uint { perceptual, relative, saturation, absolute }

struct ColorCube {
    int edge;
    float[] rgb;
    float[] remap; // optional 3 x 129 input coordinates in lattice units
    static ColorCube identity(int size=33){
        enforce(size>=2 && size<=129);
        auto cube=ColorCube(size,new float[3*size*size*size]);
        size_t i;
        foreach(z;0..size)foreach(y;0..size)foreach(x;0..size)
            foreach(c;[x,y,z])cube.rgb[i++]=float(c)/(size-1);
        return cube;
    }
    void validate() const {
        enforce(edge>=2 && edge<=129 && rgb.length==3*edge*edge*edge);
        foreach(x;rgb)enforce(isFinite(x));
        if(remap.length){
            enforce(remap.length==387);
            foreach(axis;0..3){
                auto row=remap[129*axis..129*(axis+1)];
                enforce(row[0]==0 && row[128]==edge-1);
                foreach(i;1..129)enforce(row[i]>row[i-1]);
            }
        }
    }
}

/// The caller specifies the destination encoding. Both Lab modes use D65.
enum CubeMetric { rgb, labSRGB, labDisplayP3, de00SRGB, de00DisplayP3 }

private double[3] lab(const(float)[] rgb,CubeMetric metric){
    import std.math : cbrt,pow;
    static double decode(double x){
        return x<=0.04045?x/12.92:pow((x+0.055)/1.055,2.4);
    }
    static double f(double v){
        return v>216.0/24389?cbrt(v):(841.0/108)*v+4.0/29;
    }
    double r=decode(rgb[0]),g=decode(rgb[1]),b=decode(rgb[2]);
    double x,y,z;
    if(metric==CubeMetric.labDisplayP3 || metric==CubeMetric.de00DisplayP3){
        x=.486570949*r+.265667693*g+.198217285*b;
        y=.228974564*r+.691738522*g+.079286914*b;
        z=.045113382*g+1.043944369*b;
    }else{
        x=.412390799*r+.357584339*g+.180480788*b;
        y=.212639006*r+.715168679*g+.072192315*b;
        z=.019330819*r+.119194780*g+.950532152*b;
    }
    double fx=f(x/.950455927),fy=f(y),fz=f(z/1.089057751);
    return [116*fy-16,500*(fx-fy),200*(fy-fz)];
}

double deltaE76(const(float)[] a,const(float)[] b,CubeMetric metric){
    import std.math : sqrt;
    enforce(a.length==3 && b.length==3 &&
        (metric==CubeMetric.labSRGB || metric==CubeMetric.labDisplayP3));
    auto x=lab(a,metric),y=lab(b,metric);
    double sum=0;
    foreach(i;0..3)sum+=(x[i]-y[i])*(x[i]-y[i]);
    return sqrt(sum);
}

/// CIEDE2000 on Lab triples, kL=kC=kH=1. Hue angles in degrees.
double deltaE2000Lab(double[3] x,double[3] y){
    import std.math : PI,atan2,cos,sin,sqrt,abs,exp;
    enum rad=PI/180.0;
    static double ratio(double c){
        double v=(c/25)^^7;
        return sqrt(v/(1+v));
    }
    static double hue(double a,double b){
        if(a==0 && b==0)return 0;
        double h=atan2(b,a)/rad;
        return h<0?h+360:h;
    }
    double c1=sqrt(x[1]^^2+x[2]^^2),c2=sqrt(y[1]^^2+y[2]^^2);
    double scale=1+.5*(1-ratio((c1+c2)/2));
    double a=x[1]*scale,b=y[1]*scale;
    c1=sqrt(a*a+x[2]^^2);c2=sqrt(b*b+y[2]^^2);
    double h1=hue(a,x[2]),h2=hue(b,y[2]),dh=h2-h1,h=h1+h2;
    if(c1*c2==0)dh=0;
    else{
        if(abs(dh)>180){
            dh+=dh>0?-360:360;
            h+=h<360?360:-360;
        }
        h/=2;
    }
    double l=(x[0]+y[0])/2-50,c=(c1+c2)/2;
    double t=1-.17*cos((h-30)*rad)+.24*cos(2*h*rad)+.32*cos((3*h+6)*rad)-.20*cos((4*h-63)*rad);
    double dl=(y[0]-x[0])/(1+.015*l*l/sqrt(20+l*l));
    double dc=(c2-c1)/(1+.045*c);
    double dH=2*sqrt(c1*c2)*sin(dh*rad/2)/(1+.015*c*t);
    double rt=-2*ratio(c)*sin(60*rad*exp(-((h-275)/25)^^2));
    return sqrt(dl*dl+dc*dc+dH*dH+rt*dc*dH);
}

double perceptualError(const(float)[] a,const(float)[] b,CubeMetric metric){
    if(metric!=CubeMetric.de00SRGB && metric!=CubeMetric.de00DisplayP3)
        return deltaE76(a,b,metric);
    enforce(a.length==3 && b.length==3);
    return deltaE2000Lab(lab(a,metric),lab(b,metric));
}

unittest{
    import std.math : abs;
    // Sharma, Wu and Dalal, supplementary test pairs.
    assert(abs(deltaE2000Lab([50.,2.6772,-79.7751],[50.,0.,-82.7485])-2.0425)<.00005);
    assert(abs(deltaE2000Lab([50.,0.,0.],[50.,-1.,2.])-2.3669)<.00005);
    assert(abs(deltaE2000Lab([50.,2.49,-.001],[50.,-2.49,.0011])-7.2195)<.00005);
    assert(deltaE2000Lab([50.,0.,0.],[50.,0.,0.])==0);
}

struct CubeChoice {
    ColorCube cube;
    double meanError,peakError;
    bool accepted;
    CubeMetric metric;
}

/// Optional CUDA scoring workspace for ICC selection. One per concurrent caller.
final class CudaCubeEvaluator {
    private alias Open=extern(C) void* function();
    private alias Release=extern(C) void function(void*);
    private alias Score=extern(C) int function(void*,const(float)*,const(float)*,int,
        const(float)*,const(float)*,int,int,double*);
    private NativePlugin dll;
    private void* state;
    private Score score;
    private Release release;
    private double[] partial;
    private bool tune;
    private struct Key {
        size_t samples;
        int edge;
        CubeMetric metric;
        double meanLimit,peakLimit;
        bool adaptive,prune;
    }
    private struct Plan {bool cuda;uint uses;long cost;}
    private Plan[Key] plans;
    private bool closed;
    size_t cpuCalls,gpuCalls,calibrations;
    string fallbackReason;
    /// With autoSelect the device is optional. Timings are local to this workspace.
    this(string library,bool autoSelect=false){
        tune=autoSelect;
        try{open(library);}
        catch(Exception e){
            if(!tune)throw e;
            fallbackReason=e.msg;
        }
    }
    private void open(string library){
        dll=new NativePlugin(library);
        scope(failure)dll.close();
        release=dll.symbol!Release("kiri_de00_close");
        score=dll.symbol!Score("kiri_de00");
        state=dll.symbol!Open("kiri_de00_open")();
        enforce(state !is null);
    }
    /// Estimate cold CPU cost from a prefix. Zero requests full calibration.
    uint calibrationSamples=512;
    void resetTimings(){plans=null;}
    void close(){
        closed=true;
        plans=null;
        if(!state)return;
        release(state);state=null;dll.close();
    }
    private void choose(const ref ColorCube c,const(float)[] probes,const(float)[] truth,
                        ref CubeChoice result,CubeMetric metric,double meanLimit,double peakLimit,bool prune){
        import std.datetime.stopwatch : StopWatch,AutoStart;
        import std.math : abs;
        enforce(!closed,"Closed LUT evaluator");
        auto key=Key(probes.length,c.edge,metric,meanLimit,peakLimit,c.remap.length!=0,prune);
        auto plan=key in plans;
        bool trial=state && (!plan || plan.uses>=32);
        auto timer=StopWatch(AutoStart.yes);
        long cpuNs;
        size_t prefix=size_t(calibrationSamples)*3;
        bool estimate=trial && !plan && prefix && probes.length/4>=prefix;
        if(estimate){
            // Estimate time only. A prefix can never establish acceptance.
            CubeChoice sample;
            evaluateCube(c,probes[0..prefix],truth[0..prefix],sample,metric,meanLimit,peakLimit,false,null);
            cpuCalls++;
            cpuNs=cast(long)(timer.peek.total!"nsecs"*(double(probes.length)/prefix));
        }
        if(!estimate && (trial || !state || !plan.cuda)){
            evaluateCube(c,probes,truth,result,metric,meanLimit,peakLimit,prune,null);
            cpuCalls++;
            cpuNs=timer.peek.total!"nsecs";
            if(!trial){
                if(plan)plan.uses++;
                return;
            }
        }
        CubeChoice device;
        auto gpuTimer=StopWatch(AutoStart.yes);
        try{measure(c,probes,truth,device,metric);}
        catch(Exception e){
            fallbackReason=e.msg;
            release(state);state=null;dll.close();plans=null;
            if(!trial || estimate){
                evaluateCube(c,probes,truth,result,metric,meanLimit,peakLimit,prune,null);
                cpuCalls++;
            }
            return;
        }
        long gpuNs=gpuTimer.peek.total!"nsecs";
        bool closeCall=abs(device.meanError-meanLimit)<=1e-6 || abs(device.peakError-peakLimit)<=1e-6;
        if(trial){
            calibrations++;
            if(estimate){
                bool preferGPU=!closeCall && gpuNs<cpuNs*.95;
                if(plans.length>=256)plans=null;
                plans[key]=Plan(preferGPU,0,gpuNs);
                if(preferGPU){result=device;gpuCalls++;}
                else{
                    evaluateCube(c,probes,truth,result,metric,meanLimit,peakLimit,prune,null);
                    cpuCalls++;
                }
                return;
            }
            bool same=(result.meanError<=meanLimit && result.peakError<=peakLimit)==
                      (device.meanError<=meanLimit && device.peakError<=peakLimit);
            if(plans.length>=256)plans=null;
            plans[key]=Plan(same && !closeCall && gpuNs<cpuNs*.95,0,gpuNs);
            return; // CPU result for the calibration call
        }
        ++plan.uses;
        if(gpuNs>plan.cost*3)plan.uses=32;
        if(closeCall){
            evaluateCube(c,probes,truth,result,metric,meanLimit,peakLimit,false,null);
            cpuCalls++;
        }else{
            result=device;
            gpuCalls++;
        }
    }
    private void measure(const ref ColorCube c,const(float)[] probes,const(float)[] truth,
                         ref CubeChoice result,CubeMetric metric){
        import std.algorithm : max;
        int count=cast(int)(probes.length/3);
        int blocks=(count+255)/256;
        if(partial.length<2*blocks)partial.length=2*blocks;
        enforce(state && !score(state,c.rgb.ptr,c.remap.length?c.remap.ptr:null,c.edge,
            probes.ptr,truth.ptr,count,metric==CubeMetric.de00DisplayP3,partial.ptr),"CUDA CIEDE2000 failed");
        double sum=0,peak=0;
        foreach(i;0..blocks){
            sum+=partial[2*i];peak=max(peak,partial[2*i+1]);
        }
        enforce(isFinite(sum) && isFinite(peak));
        result.metric=metric;result.meanError=sum/count;result.peakError=peak;
    }
}

private int[4] tetra(const ref ColorCube c,const(float)[] probes,size_t p,ref float[3] f){
    import std.algorithm : swap,min;
    int n=c.edge;
    int[3] stride=[1,n,n*n];
    int start;
    foreach(a;0..3){
        float v=probes[p+a]*(n-1);
        if(c.remap.length){
            float u=probes[p+a]*128;
            int k=min(127,cast(int)u);
            auto m=c.remap[129*a..$];
            v=m[k]+(u-k)*(m[k+1]-m[k]);
        }
        int i=min(n-2,cast(int)v);
        start+=stride[a]*i;f[a]=v-i;
    }
    foreach(i;[0,1,0])if(f[i]<f[i+1]){
        swap(f[i],f[i+1]);swap(stride[i],stride[i+1]);
    }
    int b=start+stride[0],d=b+stride[1];
    return [start,b,d,d+stride[2]];
}

// CPU mirror of the four-vertex interpolation used by applyCube.
private void evaluateCube(const ref ColorCube c,const(float)[] probes,
                          const(float)[] truth,ref CubeChoice choice,CubeMetric metric,
                          double meanLimit,double peakLimit,bool prune,CudaCubeEvaluator gpu){
    import std.algorithm : swap,min,max;
    import std.math : abs;
    if(gpu !is null){
        if(gpu.tune){
            gpu.choose(c,probes,truth,choice,metric,meanLimit,peakLimit,prune);
            return;
        }
        gpu.measure(c,probes,truth,choice,metric);
        // Recheck close calls with the original accumulation order.
        if(abs(choice.meanError-meanLimit)>1e-6 && abs(choice.peakError-peakLimit)>1e-6)return;
        prune=false;
    }
    int n=c.edge;
    double total=0,peak=0;
    choice.metric=metric;
    double denominator=metric==CubeMetric.rgb?probes.length:probes.length/3;
    for(size_t p=0;p<probes.length;p+=3){
        float[3] f;
        auto ids=tetra(c,probes,p,f);
        int start=ids[0],b=ids[1],d=ids[2];
        float[3] predicted;
        foreach(j;0..3){
            float v=c.rgb[3*start+j]*(1-f[0])+c.rgb[3*b+j]*(f[0]-f[1])+
                    c.rgb[3*d+j]*(f[1]-f[2])+c.rgb[3*ids[3]+j]*f[2];
            predicted[j]=v;
            if(metric==CubeMetric.rgb){
                auto diff=abs(v-truth[p+j]);
                total+=diff;peak=max(peak,diff);
            }
        }
        if(metric!=CubeMetric.rgb){
            auto diff=perceptualError(predicted[],truth[p..p+3],metric);
            total+=diff;peak=max(peak,diff);
            // Errors are nonnegative. Divide exactly as for the final mean so
            // equality at the limit is never rejected by a rounded product.
            if(prune && (peak>peakLimit || total/denominator>meanLimit)){
                choice.meanError=total/denominator;
                choice.peakError=peak;
                return;
            }
        }
    }
    choice.meanError=total/(metric==CubeMetric.rgb?probes.length:probes.length/3);
    choice.peakError=peak;
}

/// Bake one or more transforms by applying them in order to ColorCube.identity().rgb.
final class ColorProfiles {
    private NativePlugin dll;
    private alias ICC=extern(C) int function(const(wchar)*,const(wchar)*,uint,float*,int,char*);
    private alias OCIO=extern(C) int function(const(char)*,const(char)*,const(char)*,float*,int,char*);
    this(string path){dll=new NativePlugin(path);}
    void close(){if(dll)dll.close();dll=null;}
    private void checkInput(float[] rgb,string[] names...){
        enforce(dll !is null && rgb.length && rgb.length%3==0 && rgb.length<=int.max);
        foreach(v;rgb)enforce(isFinite(v));
        foreach(name;names)enforce(name.length && !name.canFind(char(0)));
    }
    /// Windows ICM uses normalized unsigned 16-bit RGB.
    void icc(float[] rgb,string src,string dst,RenderingIntent intent=RenderingIntent.relative){
        checkInput(rgb,src,dst);
        char[512] error;
        enforce(!dll.symbol!ICC("kiri_icc")(src.absolutePath.toUTF16z,dst.absolutePath.toUTF16z,
            intent,rgb.ptr,cast(int)(rgb.length/3),error.ptr),error.ptr.fromStringz.idup);
    }
    /// Probe each axis at 129 positions. Split the interval with the
    /// largest midpoint error across a 9 x 9 grid of the other two axes.
    ColorCube adaptiveICC(string src,string dst,int size=65,
                          RenderingIntent intent=RenderingIntent.relative){
        float[] table;
        return adaptiveGrid(src,dst,size,intent,true,table);
    }
    private ColorCube adaptiveGrid(string src,string dst,int size,RenderingIntent intent,bool bake,ref float[] table){
        import std.math : abs;
        import std.algorithm : max;
        enforce(size>=2 && size<=129);
        enum stride=9*9*3;
        // The response along each axis is independent of the grid size.
        if(!table.length){
            auto probes=new float[3*129*stride];
            foreach(axis;0..3)foreach(i;0..129)foreach(j;0..81){
                int off=(axis*129+i)*stride+3*j;
                probes[off+axis]=i/128.0f;
                probes[off+(axis+1)%3]=(j%9)/8.0f;
                probes[off+(axis+2)%3]=(j/9)/8.0f;
            }
            icc(probes,src,dst,intent);
            table=probes;
        }
        auto probes=table;
        auto result=ColorCube.identity(size);
        result.remap=new float[387];
        int[129][3] knots;
        foreach(axis;0..3){
            auto k=knots[axis][];
            k[1]=128;
            float error(int lo,int hi){
                if(hi-lo<=1)return -1;
                auto p=probes[axis*129*stride..$];
                float peak=0;
                foreach(j;0..stride){
                    auto mid=p[(lo+hi)/2*stride+j];
                    peak=max(peak,abs(mid-0.5f*(p[lo*stride+j]+p[hi*stride+j])));
                }
                return peak+1e-6f*(hi-lo);
            }
            float[129] scores;
            scores[0]=error(0,128);
            foreach(count;2..size){
                int best;
                foreach(j;1..count-1)if(scores[j]>scores[best])best=j;
                for(int j=count;j>best+1;j--){k[j]=k[j-1];scores[j]=scores[j-1];}
                k[best+1]=(k[best]+k[best+2])/2;
                foreach(j;best..best+2)scores[j]=error(k[j],k[j+1]);
            }
            foreach(j;0..size-1)foreach(i;k[j]..k[j+1]+1)
                result.remap[129*axis+i]=j+float(i-k[j])/(k[j+1]-k[j]);
        }
        int idx;
        foreach(z;0..size)foreach(y;0..size)foreach(x;0..size){
            result.rgb[idx++]=knots[0][x]/128.0f;
            result.rgb[idx++]=knots[1][y]/128.0f;
            result.rgb[idx++]=knots[2][z]/128.0f;
        }
        if(bake)icc(result.rgb,src,dst,intent);
        result.validate();
        return result;
    }
    /// Screen large candidates using exactly the four vertices per probe.
    /// Never return a partially transformed cube. Adaptive grids use CPU scoring here.
    bool sparseScreen=true;
    bool reuseProbes=true;
    /// Share one Windows ICM transform for the reference colors and first cube.
    bool batchFirst=true;
    private void screen(ref ColorCube c,const(float)[] probes,string src,string dst,RenderingIntent intent){
        auto seen=reuseProbes?new bool[c.rgb.length/3]:null;
        auto offsets=new int[probes.length/3*4];
        auto batch=new float[offsets.length*3];
        size_t count;
        for(size_t p=0;p<probes.length;p+=3){
            float[3] weights;
            foreach(i;tetra(c,probes,p,weights)){
                if(seen.length){
                    if(seen[i])continue;
                    seen[i]=true;
                }
                offsets[count]=3*i;
                batch[count*3..count*3+3]=c.rgb[3*i..3*i+3];
                ++count;
            }
        }
        icc(batch[0..3*count],src,dst,intent);
        foreach(i,j;offsets[0..count])c.rgb[j..j+3]=batch[3*i..3*i+3];
    }
    /// First passing candidate by storage size. Error bounds apply to the probes only.
    /// Failure returns no cube and the last measured errors.
    CubeChoice selectICC(string src,string dst,double meanLimit,double peakLimit,
                         int maxEdge=129,RenderingIntent intent=RenderingIntent.relative,
                         const(float)[] sampleRGB=null,CubeMetric metric=CubeMetric.rgb,bool earlyReject=true,
                         CudaCubeEvaluator gpu=null){
        enforce(gpu is null || metric==CubeMetric.de00SRGB || metric==CubeMetric.de00DisplayP3);
        enforce(isFinite(meanLimit) && meanLimit>=0 && isFinite(peakLimit) && peakLimit>=0);
        enforce(maxEdge>=17 && maxEdge<=129);
        auto probes=new float[8192*3];
        uint seed=713;
        foreach(i,ref v;probes){
            seed=1664525*seed+1013904223;
            float x=(seed>>8)/16777216.0f;
            v=i<probes.length/2?x:x*x;
        }
        foreach(i;0..8)foreach(j;0..3)probes[3*i+j]=(i>>j)&1;
        enforce(sampleRGB.length%3==0 && sampleRGB.length<=int.max);
        foreach(x;sampleRGB)enforce(x>=0 && x<=1);
        float[] truth,sampleTruth;
        ColorCube first;
        if(batchFirst && sampleRGB.length<=3*65536 &&
           (metric==CubeMetric.de00SRGB || metric==CubeMetric.de00DisplayP3)){
            first=ColorCube.identity(17);
            auto batch=new float[probes.length+sampleRGB.length+first.rgb.length];
            size_t split=probes.length+sampleRGB.length;
            truth=batch[0..probes.length];
            sampleTruth=batch[probes.length..split];
            truth[]=probes[];sampleTruth[]=sampleRGB[];
            batch[split..$]=first.rgb[];
            icc(batch,src,dst,intent);
            first.rgb[]=batch[split..$];
        }else{
            truth=probes.dup;
            icc(truth,src,dst,intent);
            sampleTruth=sampleRGB.dup;
            if(sampleTruth.length)icc(sampleTruth,src,dst,intent);
        }
        CubeChoice result;
        float[] axes;
        foreach(edge;[17,33,49,65,81,97,129]){
            int n=edge>maxEdge?maxEdge:edge;
            foreach(adaptive;[false,true]){
                if(adaptive && n==129)continue;
                ColorCube c;
                if(!reuseProbes)axes=null;
                if(sparseScreen && earlyReject && n>=81 && sampleRGB.length<=3*65536 &&
                   (metric==CubeMetric.de00SRGB || metric==CubeMetric.de00DisplayP3)){
                    c=adaptive?adaptiveGrid(src,dst,n,intent,false,axes):ColorCube.identity(n);
                    // Gather both sets before overwriting any input coordinates.
                    auto combined=probes~sampleRGB;
                    screen(c,combined,src,dst,intent);
                    bool last=n==maxEdge && (adaptive || n==129);
                    // Uniform coordinates need no multiply-add for remapping.
                    auto scorer=adaptive?null:gpu;
                    evaluateCube(c,probes,truth,result,metric,meanLimit,peakLimit,!last,scorer);
                    if(sampleRGB.length && result.meanError<=meanLimit && result.peakError<=peakLimit){
                        import std.algorithm : max;
                        CubeChoice measured;
                        evaluateCube(c,sampleRGB,sampleTruth,measured,metric,meanLimit,peakLimit,!last,scorer);
                        result.meanError=max(result.meanError,measured.meanError);
                        result.peakError=max(result.peakError,measured.peakError);
                    }
                    if(result.meanError>meanLimit || result.peakError>peakLimit)continue;
                }
                if(!adaptive && n==17 && first.rgb.length)c=first;
                else if(adaptive)c=adaptiveGrid(src,dst,n,intent,true,axes);
                else{
                    c=ColorCube.identity(n);
                    icc(c.rgb,src,dst,intent);
                }
                // Keep full diagnostics for the final candidate on failure.
                bool prune=earlyReject && (metric==CubeMetric.de00SRGB || metric==CubeMetric.de00DisplayP3)
                    && (n!=maxEdge || (!adaptive && n!=129));
                evaluateCube(c,probes,truth,result,metric,meanLimit,peakLimit,prune,gpu);
                if(sampleRGB.length && result.meanError<=meanLimit && result.peakError<=peakLimit){
                    import std.algorithm : max;
                    CubeChoice actual;
                    evaluateCube(c,sampleRGB,sampleTruth,actual,metric,meanLimit,peakLimit,prune,gpu);
                    result.meanError=max(result.meanError,actual.meanError);
                    result.peakError=max(result.peakError,actual.peakError);
                }
                if(result.meanError<=meanLimit && result.peakError<=peakLimit){
                    result.cube=c;result.accepted=true;return result;
                }
            }
            if(n==maxEdge)break;
        }
        return result;
    }
    void ocio(float[] rgb,string config,string src,string dst){
        checkInput(rgb,config,src,dst);
        char[512] error;
        enforce(!dll.symbol!OCIO("kiri_ocio")(config.toStringz,src.toStringz,dst.toStringz,
            rgb.ptr,cast(int)(rgb.length/3),error.ptr),error.ptr.fromStringz.idup);
    }
}

unittest {
    auto c=ColorCube.identity(2);
    c.validate();
    assert(c.rgb[3..6]==[1f,0f,0f] && c.rgb[12..15]==[0f,0f,1f]);
}
unittest {
    import std.math : abs;
    float[3] black=[0f,0f,0f],white=[1f,1f,1f],red=[1f,0f,0f];
    foreach(m;[CubeMetric.labSRGB,CubeMetric.labDisplayP3]){
        assert(abs(deltaE76(black[],white[],m)-100)<1e-5);
        assert(deltaE76(red[],red[],m)==0);
    }
    assert(abs(lab(red[],CubeMetric.labSRGB)[0]-53.2371)<.001);
    assert(abs(lab(red[],CubeMetric.labDisplayP3)[0]-54.9666)<.001);
}
