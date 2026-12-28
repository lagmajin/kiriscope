module kiriscope.sequence;
import std.algorithm : clamp, min, max;
import std.math : isFinite, sqrt, round;
import std.exception : enforce;

/// Matching scores are cosine similarities, not probabilities.
double descriptorCosine(const(float)[] a, const(float)[] b) {
    enforce(a.length && a.length == b.length, "Descriptor size mismatch");
    double aa=0, bb=0, ab=0;
    foreach (i, x; a) {
        double u=x, v=b[i];
        aa+=u*u; bb+=v*v; ab+=u*v;
    }
    enforce(aa>0 && bb>0 && isFinite(aa+bb), "Invalid descriptor");
    return clamp(ab/sqrt(aa*bb), -1.0, 1.0);
}

/// Calibrate only from the two stored views. The candidate cannot lower its own threshold.
double reidThreshold(const(float)[] first, const(float)[] recent,
                     double margin, double floorScore, double ceiling) {
    enforce(isFinite(margin) && margin>=0 && floorScore>=-1 &&
            floorScore<=ceiling && ceiling<=1, "Invalid similarity limits");
    return clamp(descriptorCosine(first,recent)-margin, floorScore, ceiling);
}

/// Internal model scale, independent of the final output dimensions.
float matteScale(uint width, uint height, uint longSide) {
    enforce(width && height && longSide, "Invalid matte size");
    return min(1f, float(longSide)/max(width,height));
}

unittest {
    import std.exception : assertThrown;
    float[] x=[1f,0f], y=[0f,2f];
    assert(descriptorCosine(x,y)==0);
    assert(reidThreshold(x,x,.05,.5,.9)==.9);
    assert(reidThreshold(x,y,.05,.5,.9)==.5);
    assertThrown(descriptorCosine(x,[0f,0f]));
    assertThrown(descriptorCosine(x,[1f]));
    assertThrown(reidThreshold(x,y,.1,.9,.1));
    assert(matteScale(3840,2160,960)==.25f);
    assert(matteScale(240,320,512)==1);
}

/// Horizontal 2.5D warp. White is near. The validity mask excludes synthesized pixels.
struct ParallaxFrame {
    ubyte[] rgb;
    ubyte[] valid;
    size_t holes;
    ubyte[] fillDepth;
}

ParallaxFrame parallaxRGB(const(ubyte)[] rgb, const(ubyte)[] depth,
                          uint width, uint height, double shift, double pivot=.5) {
    enforce(width && height && width<=int.max && height<=size_t.max/width/3 &&
            depth.length==size_t(width)*height && rgb.length==depth.length*3,
            "Invalid RGB or depth dimensions");
    enforce(isFinite(shift) && pivot>=0 && pivot<=1 && shift>=-double(width) &&
            shift<=double(width), "Invalid parallax");
    ParallaxFrame result;
    result.fillDepth=new ubyte[depth.length];
    result.rgb=new ubyte[rgb.length];
    result.valid=new ubyte[depth.length];
    auto source=new int[width];
    foreach(y;0..height) {
        size_t base=size_t(y)*width;
        source[]=-1;
        foreach(x;0..width) {
            auto z=depth[base+x];
            long target=cast(long)x+cast(long)round(shift*(z/255.-pivot));
            if(target<0 || target>=width) continue;
            auto old=source[target];
            if(old<0 || z>depth[base+old]) source[target]=cast(int)x;
        }
        // Fill each gap from the farther endpoint, leaving validity unchanged.
        int left=-1;
        for(int x=0;x<width;) {
            if(source[x]>=0) {
                result.valid[base+x]=255;
                left=source[x++];
                continue;
            }
            int start=x;
            while(x<width && source[x]<0) ++x;
            int right=x<width?source[x]:-1;
            int fill=left;
            if(left<0 || (right>=0 && depth[base+right]<depth[base+left])) fill=right;
            result.holes+=x-start;
            source[start..x]=fill;
        }
        foreach(x,k;source) {
            size_t dest=(base+x)*3, src=(base+(k<0?x:cast(size_t)k))*3;
            result.fillDepth[base+x]=depth[src/3];
            result.rgb[dest..dest+3]=rgb[src..src+3];
        }
    }
    return result;
}

unittest {
    import std.exception : assertThrown;
    ubyte[] pixels=[1,1,1,2,2,2,3,3,3], z=[255,0,0];
    auto identity=parallaxRGB(pixels,z,3,1,0);
    assert(identity.rgb==pixels && identity.holes==0);
    auto moved=parallaxRGB(pixels,z,3,1,1,0);
    assert(moved.holes==1 && moved.valid[0]==0 && moved.rgb[3]==1);
    auto empty=parallaxRGB(pixels,[cast(ubyte)255,255,255],3,1,3,0);
    assert(empty.holes==3 && empty.rgb==pixels);
    assertThrown(parallaxRGB(pixels,z,2,1,1));
}

/// Rank a candidate using the two strongest stored views and an independent descriptor.
/// Inputs are cosine similarities. Tune the weight on separate material.
double reidConsensus(double best, double second, double appearance, double weight=.25) {
    enforce(best>=-1 && best<=1 && second>=-1 && second<=best &&
            appearance>=-1 && appearance<=1 && weight>=0 && weight<=1,
            "Invalid similarity or mixing weight");
    return (1-weight)*(best+second)/2+weight*appearance;
}

unittest {
    import std.exception : assertThrown;
    assert(reidConsensus(1,.5,.25,.5)==.5);
    assertThrown(reidConsensus(.5,1,0));
    assertThrown(reidConsensus(1,0,double.nan));
}

/// Non-owning handles for synchronous recurrent inference. Commit only after success.
struct MatteBanks(T, size_t count=4) {
    T[count][2] buffers;
    private size_t next;
    private bool ready;
    T[count] inputs(T zero) {
        T[count] values;
        if(ready) values=buffers[1-next]; else values[]=zero;
        return values;
    }
    ref T[count] outputs() { return buffers[next]; }
    void commit(){ next=1-next;ready=true; }
    void reset(){ next=0;ready=false; }
}

unittest {
    MatteBanks!int b;
    b.buffers[0][]=1;
    b.buffers[1][]=2;
    assert(b.inputs(0)[0]==0 && b.outputs()[0]==1);
    b.commit();
    assert(b.inputs(0)[0]==1 && b.outputs()[0]==2);
    b.commit();
    assert(b.inputs(0)[0]==2);
    b.reset();
    assert(b.inputs(0)[0]==0);
}

/// Recover only unprojected pixels from registered, same-size auxiliary views.
/// A white validity byte still means the original view provided the pixel.
size_t recoverBackground(ref ParallaxFrame target, const(ubyte)[] auxRGB,
                         const(ubyte)[] auxDepth, uint width, uint height,
                         double shift, double pivot=.5, ubyte tolerance=16, int maxEdgeError=-1,
                         ubyte[] recovered=null) {
    enforce(!recovered.length||recovered.length==target.valid.length,"Invalid recovery map");
    enforce(target.valid.length==auxDepth.length && target.rgb.length==auxRGB.length,
            "Mismatched background dimensions");
    auto other=parallaxRGB(auxRGB,auxDepth,width,height,shift,pivot);
    enforce(target.fillDepth.length==auxDepth.length,"Missing target depth");
    enforce(maxEdgeError>=-1 && maxEdgeError<=255,"Invalid edge limit");
    size_t replaced;
    foreach(i,valid;target.valid) {
        if(valid || !other.valid[i])continue;
        // Depth must be consistent with the farther boundary of this hole.
        if(other.fillDepth[i]>int(target.fillDepth[i])+tolerance)continue;
        if(maxEdgeError>=0){
            bool consistent=false;
            foreach(direction;[-1,1]){
                long j=cast(long)i;
                foreach(step;0..32){
                    j+=direction;
                    if(j<0||j/width!=i/width)break;
                    if(!target.valid[j])continue;
                    if(other.valid[j]&&target.fillDepth[j]<=int(target.fillDepth[i])+tolerance){
                        int error;
                        foreach(c;0..3){
                            int diff=int(target.rgb[j*3+c])-other.rgb[j*3+c];
                            error+=diff<0?-diff:diff;
                        }
                        consistent=error<=maxEdgeError*3;
                    }
                    break;
                }
                if(consistent)break;
            }
            if(!consistent)continue;
        }
        target.rgb[i*3..i*3+3]=other.rgb[i*3..i*3+3];
        if(recovered.length)recovered[i]=255;
        ++replaced;
    }
    return replaced;
}

unittest {
    ubyte[] src=[5,5,5, 9,9,9, 7,7,7], depths=[0,255,0];
    auto p=parallaxRGB(src,depths,3,1,1,0);
    ubyte[] plate=[1,1,1, 2,2,2, 3,3,3], far=[0,0,0];
    assert(recoverBackground(p,plate,far,3,1,1,0)==1);
    assert(p.rgb[0]==5 && p.rgb[3]==2 && p.rgb[6]==9 && p.valid[1]==0);
}

/// Integer patch alignment around a predicted location in two gray8 frames.
/// Costs are mean absolute differences in code values. A missing match has infinite cost.
struct PatchMatch {
    int x,y;
    double error=double.infinity;
    double alternative=double.infinity;
}

PatchMatch matchLocal(const(ubyte)[] reference, const(ubyte)[] target,
                      int width,int height,int x,int y,int px,int py,
                      int radius=5,int search=4) {
    enforce(width>0 && height>0 && reference.length==size_t(width)*height &&
            target.length==reference.length && radius>=0 && radius<=128 &&
            search>=0 && search<=128,"Invalid patch geometry");
    PatchMatch result;
    if(x<radius || x>=width-radius || y<radius || y>=height-radius ||
       px<0 || px>=width || py<0 || py>=height)return result;
    int size=2*radius+1;
    int left=max(radius,px-search),right=cast(int)min(width-radius-1,long(px)+search);
    int top=max(radius,py-search),bottom=cast(int)min(height-radius-1,long(py)+search);
    int[] costs;
    double best=double.infinity;
    foreach(v;top..bottom+1)foreach(u;left..right+1){
        int cost;
        foreach(row;0..size){
            auto a=size_t(y-radius+row)*width+x-radius;
            auto b=size_t(v-radius+row)*width+u-radius;
            foreach(col;0..size){
                int diff=int(reference[a+col])-target[b+col];
                cost+=diff<0?-diff:diff;
            }
        }
        costs~=cost;
        int dx=u-px,dy=v-py;
        double rank=cost+0.000001*(dx*dx+dy*dy);
        if(rank<best){
            best=rank;
            result.x=u;result.y=v;
            result.error=cost/double(size*size);
        }
    }
    size_t index;
    foreach(v;top..bottom+1)foreach(u;left..right+1){
        auto cost=costs[index++];
        if(u<result.x-1 || u>result.x+1 || v<result.y-1 || v>result.y+1)
            result.alternative=min(result.alternative,cost/double(size*size));
    }
    return result;
}

unittest {
    ubyte[] a=new ubyte[121],b=a.dup;
    a[5*11+5]=255;b[4*11+7]=255;
    auto m=matchLocal(a,b,11,11,5,5,5,5,2,3);
    assert(m.x==7&&m.y==4&&m.error==0&&m.alternative>0);
    assert(!isFinite(matchLocal(a,b,11,11,0,0,0,0).error));
}

/// Offline decision for an invisible prediction followed by two visible observations.
bool confirmReturn(PatchMatch backward, PatchMatch forward, double x, double y,
                   double nextX, double nextY, bool nextVisible, bool secondVisible) {
    import std.math : hypot;
    return nextVisible && secondVisible && backward.error<=32 && forward.error<=32 &&
        isFinite(backward.alternative) && backward.alternative>=backward.error+3 &&
        hypot(backward.x-x,backward.y-y)<=3 && hypot(forward.x-nextX,forward.y-nextY)<=1.5;
}

unittest {
    auto m=PatchMatch(8,8,4,9);
    assert(confirmReturn(m,m,8,8,8,8,true,true));
    assert(!confirmReturn(m,m,8,8,8,8,true,false));
    assert(!confirmReturn(m,m,0,8,8,8,true,true));
    m.alternative=5;
    assert(!confirmReturn(m,m,8,8,8,8,true,true));
}

/// Refine a registered auxiliary projection per horizontal gap using visible
/// pixels on its farther side. Keep the input fill if evidence is weak.
size_t refineGaps(ref ParallaxFrame target, ref const ParallaxFrame aux,
                  int width, int height, int search=8, ubyte[] recovered=null) {
    enforce(!recovered.length||recovered.length==target.valid.length,"Invalid recovery map");
    import std.math : abs;
    enforce(width>0 && height>0 && width<=int.max-256 && height<=int.max-256 &&
            search>0 && search<=32, "Invalid gap search");
    foreach(ref p;[target,aux])
        enforce(p.valid.length==size_t(width)*height && p.rgb.length==3*p.valid.length &&
                p.fillDepth.length==p.valid.length,"Invalid projection");
    size_t changed;
    foreach(y;0..height){
        size_t row=size_t(y)*width;
        for(int x=0;x<width;){
            if(target.valid[row+x]){++x;continue;}
            int l=x;
            while(x<width&&!target.valid[row+x])++x;
            int r=x;
            if(l==0||r==width)continue;
            int edge=target.fillDepth[row+l-1]<=target.fillDepth[row+r]?l-1:r;
            int z=target.fillDepth[row+edge];
            size_t[] refs;
            foreach(v;max(0,y-3)..min(height,y+4))
                foreach(u;max(0,edge-5)..min(width,edge+6)){
                    auto i=size_t(v)*width+u;
                    if(target.valid[i]&&abs(int(target.fillDepth[i])-z)<=16)refs~=i;
                }
            if(refs.length<15)continue;
            double best=double.infinity,base=double.infinity;
            int dx,dy;
            foreach(v;-search..search+1)foreach(u;-search..search+1){
                int cost;
                foreach(i;refs){
                    int a=cast(int)(i%width)+u,b=cast(int)(i/width)+v;
                    if(a<0||a>=width||b<0||b>=height){cost+=60;continue;}
                    auto j=size_t(b)*width+a;
                    if(!aux.valid[j]||abs(int(aux.fillDepth[j])-z)>24){cost+=60;continue;}
                    foreach(c;0..3)cost+=min(40,abs(int(target.rgb[3*i+c])-aux.rgb[3*j+c]));
                }
                double score=cost/(3.*refs.length)+.25*(abs(u)+abs(v));
                if(!u&&!v)base=score;
                if(score<best){best=score;dx=u;dy=v;}
            }
            if(best>12||best+2>=base)continue;
            foreach(u;l..r){
                int a=u+dx,b=y+dy;
                if(a<0||a>=width||b<0||b>=height)continue;
                auto i=row+u,j=size_t(b)*width+a;
                if(!aux.valid[j]||abs(int(aux.fillDepth[j])-z)>16)continue;
                target.rgb[3*i..3*i+3]=aux.rgb[3*j..3*j+3];
                if(recovered.length)recovered[i]=255;
                ++changed;
            }
        }
    }
    return changed;
}

unittest {
    // Two independently moving textured strips need opposite residual shifts.
    enum width=48,height=24;
    auto depth=new ubyte[width*height];
    auto rgb=new ubyte[3*depth.length];
    auto moved=rgb.dup;
    foreach(y;0..height)foreach(x;0..width){
        int i=y*width+x;
        ubyte code=cast(ubyte)((x*71+y*19+x*y*13)%251);
        rgb[3*i..3*i+3]=code;
        int j=x+(y<12?3:-3);
        if(j>=0&&j<width)moved[3*(y*width+j)..3*(y*width+j)+3]=code;
    }
    auto a=parallaxRGB(rgb,depth,width,height,0);
    auto b=parallaxRGB(moved,depth,width,height,0);
    foreach(y;[5,18])foreach(x;22..25){
        int i=y*width+x;
        a.valid[i]=0;a.rgb[3*i..3*i+3]=0;
    }
    assert(refineGaps(a,b,width,height)==6);
    assert(a.rgb==rgb);
    assert(a.valid[5*width+22]==0);
    auto stable=parallaxRGB(rgb,depth,width,height,0);
    assert(!refineGaps(stable,b,width,height));
}

/// Reuse only previously synthesized samples at compatible projected depths.
/// The caller supplies the old and current shifts of a fixed reference view.
size_t stabilizeGaps(ref ParallaxFrame current,ref const ParallaxFrame prior,
                     int width,double previousShift,double shift,double pivot=.5,bool stationaryOnly=false){
    import std.math : abs;
    enforce(width>0&&isFinite(previousShift)&&isFinite(shift)&&abs(previousShift)<=width&&
        abs(shift)<=width&&pivot>=0&&pivot<=1,"Invalid shift");
    auto n=current.valid.length;
    enforce(n%width==0 && current.fillDepth.length==n && prior.valid.length==n &&
        prior.fillDepth.length==n&&current.rgb.length==3*n&&prior.rgb.length==3*n&&
        current.rgb.ptr!=prior.rgb.ptr,"Invalid history");
    size_t reused;
    foreach(i,valid;current.valid){
        if(valid)continue;
        double d=current.fillDepth[i]/255.-pivot;
        long offset=cast(long)round(previousShift*d)-cast(long)round(shift*d);
        if(stationaryOnly&&offset!=0)continue;
        long x=cast(long)(i%width)+offset;
        if(x<0||x>=width)continue;
        auto j=i/width*width+x;
        if(prior.valid[j]||abs(int(current.fillDepth[i])-prior.fillDepth[j])>12)continue;
        int diff;
        foreach(c;0..3)diff+=abs(int(current.rgb[i*3+c])-prior.rgb[j*3+c]);
        if(diff>96)continue;
        foreach(c;0..3)current.rgb[i*3+c]=cast(ubyte)((int(current.rgb[i*3+c])+prior.rgb[j*3+c]+1)/2);
        ++reused;
    }
    return reused;
}

/// Copy an inferred RGB8 image only into the missing pixels.
void applyGapRGB(ref ParallaxFrame frame,const(ubyte)[] prediction,double weight=1){
    enforce(weight>=0&&weight<=1,"Invalid inpaint weight");
    enforce(frame.rgb.length==prediction.length&&frame.rgb.length==3*frame.valid.length,
            "Invalid inpaint dimensions");
    foreach(i,v;frame.valid)if(!v)foreach(c;0..3){
        auto k=3*i+c;
        frame.rgb[k]=cast(ubyte)round((1-weight)*frame.rgb[k]+weight*prediction[k]);
    }
}
unittest {
    ubyte[] rgb=[10,10,10, 20,20,20],z=[0,0];
    auto a=parallaxRGB(rgb,z,2,1,0),b=parallaxRGB(rgb,z,2,1,0);
    a.valid[0]=0;b.valid[0]=0;
    a.rgb[]=30;
    assert(stabilizeGaps(b,a,2,0,0)==1&&b.rgb[0]==20&&b.rgb[3]==20);
    applyGapRGB(b,a.rgb,.5);
    assert(b.rgb[0]==25&&b.rgb[3]==20);
    applyGapRGB(b,a.rgb);
    assert(b.rgb[0]==30&&b.rgb[3]==20);
}


/// Combine direct visibility and independently recovered samples for a model's keep mask.
ubyte[] inpaintKeep(const(ubyte)[] valid,const(ubyte)[] recovered){
    enforce(valid.length==recovered.length,"Invalid support");
    auto keep=new ubyte[valid.length];
    foreach(i,ref v;keep)v=(valid[i]||recovered[i])?255:0;
    return keep;
}
unittest {
    ubyte[] v=[255,0,0],r=[0,255,0];
    assert(inpaintKeep(v,r)==[255,255,0]);
}

/// Symmetric temporal clamp. Only process holes persisting at the same pixel.
/// Keep changes when neighboring colors disagree. Uses one frame of lookahead.
size_t clampGapFlicker(ubyte[] rgb,const(ubyte)[] previous,const(ubyte)[] following,
    const(ubyte)[] valid,const(ubyte)[] oldValid,const(ubyte)[] nextValid,
    int tolerance=12){
    import std.math : abs;
    enforce(tolerance>=0&&tolerance<=255&&valid.length==oldValid.length&&
        valid.length==nextValid.length&&rgb.length==3*valid.length&&
        previous.length==rgb.length&&following.length==rgb.length,"Invalid RGB history");
    size_t changed;
    foreach(i,v;valid){
        if(v||oldValid[i]||nextValid[i])continue;
        int difference;
        foreach(c;0..3)difference+=abs(int(previous[i*3+c])-following[i*3+c]);
        if(difference>3*tolerance)continue;
        bool edited;
        foreach(c;0..3){
            auto j=i*3+c;
            auto a=previous[j],b=following[j];
            auto value=clamp(rgb[j],min(a,b),max(a,b));
            edited|=value!=rgb[j];
            rgb[j]=value;
        }
        changed+=edited;
    }
    return changed;
}
unittest {
    ubyte[] rgb=[120,120,120,80,80,80],a=[2,2,2,0,0,0],b=[3,3,3,0,0,0],mask=[0,255];
    assert(clampGapFlicker(rgb,a,b,mask,mask,mask)==1);
    assert(rgb==[3,3,3,80,80,80]);
}

// Normalized depths, with motion consistency checked by the caller.
float adaptiveDepth(float current, float history, float localRange) pure nothrow @safe @nogc
{
    import std.math : abs;
    if (abs(current - history) >= .08f) return current;
    float weight = .75f / (1 + 24 * localRange);
    return current + weight * (history - current);
}

unittest
{
    assert(adaptiveDepth(.5f, .7f, 0) == .5f);
    assert(adaptiveDepth(.5f, .55f, .2f) < adaptiveDepth(.5f, .55f, 0));
}

/// Use stronger history for small residuals only. Caller rejects unreliable warps.
float boundaryDepth(float current,float history,float localRange) pure nothrow @safe @nogc {
    import std.math : abs;
    if(abs(current-history)<.025f)return current+.7f*(history-current);
    return adaptiveDepth(current,history,localRange);
}
unittest {
    assert(boundaryDepth(.5f,.51f,.5f)>adaptiveDepth(.5f,.51f,.5f));
    assert(boundaryDepth(.5f,.65f,.5f)==.5f);
}

/// Limit history near depth discontinuities to sub-threshold residuals.
float resetDepth(float current,float history,float localRange) pure nothrow @safe @nogc {
    import std.math : abs;
    if(localRange>=.08f&&abs(current-history)>=.01f)return current;
    return boundaryDepth(current,history,localRange);
}
unittest {
    assert(resetDepth(.5f,.52f,.1f)==.5f);
    assert(resetDepth(.5f,.505f,.1f)>.5f);
}

/// Adjust local evidence by the change in appearance similarity since initialization.
double relativeReid(double local,double recent,double initial,double gain=.25){
    import std.algorithm : clamp;
    enforce(local>=-1&&local<=1&&recent>=-1&&recent<=1&&initial>=-1&&initial<=1&&gain>=0&&gain<=1,"Invalid score");
    return clamp(local+gain*(recent-initial),-1.,1.);
}
unittest {
    assert(relativeReid(.8,.5,.5)==.8);
    assert(relativeReid(.9,1,0)==1);
    assert(relativeReid(.8,.4,.6)<.8);
}

/// Small residuals get strong history, large discontinuities reset.
float balancedDepth(float current,float history,float localRange,float cutoff=.016f) pure nothrow @safe @nogc {
    import std.math : abs;
    if(localRange>=.08f&&abs(current-history)>=cutoff)return current;
    return boundaryDepth(current,history,localRange);
}
unittest {
    assert(balancedDepth(.5f,.512f,.1f)>.5f);
    assert(balancedDepth(.5f,.52f,.1f)==.5f);
}

/// Mix local similarity with the average of two appearance crops.
double cropConsensus(double local,double portrait,double square,double weight=.25){
    enforce(portrait>=-1&&portrait<=1&&square>=-1&&square<=1,"Invalid crop similarity");
    return reidConsensus(local,local,(portrait+square)*.5,weight);
}
unittest {
    assert(cropConsensus(1,.25,.75)==.875);
}

/// Confidence from forward/backward mismatch in pixels and 8-bit luma error.
float confidentDepth(float current,float history,float localRange,float mismatch,float luma){
    import std.algorithm : clamp;
    float trust=clamp(1-mismatch/1.5f,0f,1f)*clamp(1-luma/16f,0f,1f);
    float filtered=balancedDepth(current,history,localRange,.01f+.012f*trust);
    return current+trust*(filtered-current);
}
unittest {
    assert(confidentDepth(.5f,.51f,.1f,0,0)>.5f);
    assert(confidentDepth(.5f,.51f,.1f,1.5f,0)==.5f);
}

/// Average the center square of a row-major token grid without a CLS token.
float[] centerTokens(const(float)[] tokens,int side,int span){
    enforce(side>0&&span>0&&span<=side&&(side-span)%2==0&&tokens.length>0&&
        tokens.length%(long(side)*side)==0,"Invalid token grid");
    auto channels=tokens.length/side/side;
    auto mean=new float[channels];mean[]=0;
    int start=(side-span)/2;
    foreach(y;start..start+span)foreach(x;start..start+span)
        foreach(c,ref v;mean)v+=tokens[(size_t(y)*side+x)*channels+c];
    foreach(ref v;mean)v/=float(span)*span;
    return mean;
}
unittest {
    float[] tokens=[1,2,3,4,5,6,7,8,9];
    assert(centerTokens(tokens,3,1)==[5f]);
    assert(centerTokens(tokens,3,3)==[5f]);
}

/// Empirical probability of unchanged foreground membership after warping.
struct HistoryModel {
    private uint[64] total,stable;
    /// Pool observations before applying the prior.
    void merge(ref const HistoryModel other){
        foreach(i;0..64)enforce(other.total[i]<=uint.max-total[i],"History overflow");
        foreach(i;0..64){total[i]+=other.total[i];stable[i]+=other.stable[i];}
    }
    private static int bin(float residual,float mismatch,int luma){
        import std.algorithm : min;
        import std.math : abs;
        return (cast(int)min(3f,abs(residual)*100)*4+cast(int)min(3f,abs(mismatch)*2))*4+
            min(3,abs(luma)/4);
    }
    void observe(float residual,float mismatch,int luma,bool same){
        int i=bin(residual,mismatch,luma);
        ++total[i];stable[i]+=same;
    }
    float confidence(float residual,float mismatch,int luma)const{
        int i=bin(residual,mismatch,luma);
        return (stable[i]+1f)/(total[i]+2f);
    }
}
unittest {
    HistoryModel m;
    assert(m.confidence(0,0,0)==.5f);
    HistoryModel source;
    source.observe(0,0,0,true);
    m.merge(source);
    assert(m.confidence(0,0,0)>.5f&&m.confidence(.05f,0,0)==.5f);
}

/// gap excludes the current candidate and the last visible reference.
double gapScore(double local,double semantic,int gap,int limit=5){
    enforce(gap>=0&&limit>0&&local>=-1&&local<=1&&semantic>=-1&&semantic<=1,"Invalid gap or score");
    return gap>=limit?local:(local+semantic)*.5;
}
unittest {
    assert(gapScore(.8,.4,5)==.8);
    assert(gapScore(.8,.4,4)<.7);
}


/// Reduce semantic weight as the gap grows or DINO views disagree.
double adaptiveReid(double local,double center,double cls,double globalScore,int gap,
                    bool useAge=true,bool useAgreement=true){
    import std.math : abs;
    enforce(gap>=0,"Invalid gap");
    foreach(s;[local,center,cls,globalScore])enforce(s>=-1&&s<=1,"Invalid similarity");
    double weight=.5;
    if(useAge)weight/=1+gap/5.;
    if(useAgreement)weight/=1+5*(abs(center-cls)+abs(center-globalScore));
    return local+weight*(center-local);
}
unittest {
    assert(adaptiveReid(.25,.75,.75,.75,0)==.5);
    assert(adaptiveReid(.25,.75,.75,.75,5)<.5);
    assert(adaptiveReid(.25,.75,.1,.75,0)<.5);
}

/// Condition a history estimate on local depth range and shrink sparse bins toward the pooled estimate.
struct EdgeHistory {
    private HistoryModel[3] bands;
    private static int band(float width){return width<.15f?0:width<.3f?1:2;}
    void observe(float width,float residual,float fb,int lum,bool same){
        bands[band(width)].observe(residual,fb,lum,same);
    }
    void merge(ref const EdgeHistory other){
        foreach(i;0..3)bands[i].merge(other.bands[i]);
    }
    float probability(float width,float residual,float fb,int lum,float prior)const{
        enforce(prior>=0&&prior<=1,"Invalid probability");
        auto i=HistoryModel.bin(residual,fb,lum);
        auto b=band(width);
        return (bands[b].stable[i]+32*prior)/(bands[b].total[i]+32f);
    }
}
unittest {
    EdgeHistory m;
    assert(m.probability(.1f,0,0,0,.75f)==.75f);
    m.observe(.1f,0,0,0,false);
    assert(m.probability(.1f,0,0,0,.75f)<.75f);
    assert(m.probability(.4f,0,0,0,.75f)==.75f);
}

/// Calibrate similarity scores without fine-tuning the feature extractor.
struct ReturnCalibrator {
    alias Features=double[4];
    private double[5] weights=0;
    double predict(Features x)const{
        import std.math : exp;
        double z=weights[4];
        foreach(i,v;x)z+=weights[i]*v;
        return 1/(1+exp(-z));
    }
    /// Refit only the intercept on representative training examples.
    void adjustPrior(const(Features)[] x,const(bool)[] y){
        enforce(x.length&&x.length==y.length,"Invalid calibration set");
        foreach(iter;0..100){
            double delta=0;
            foreach(i,row;x)delta+=predict(row)-(y[i]?1:0);
            weights[4]-=delta/x.length;
        }
    }
    void fit(const(Features)[] samples,const(bool)[] labels){
        enforce(samples.length&&samples.length==labels.length,"Invalid training set");
        weights[]=0;
        foreach(iter;0..300){
            double[5] grad=0;
            foreach(j,x;samples){
                double delta=predict(x)-(labels[j]?1:0);
                foreach(i,v;x)grad[i]+=delta*v;
                grad[4]+=delta;
            }
            foreach(i,ref w;weights)w-=.25*(grad[i]/samples.length+(i==4?0:.01*w));
        }
    }
}
unittest {
    ReturnCalibrator m;
    ReturnCalibrator.Features[] x=[[-1.,0,0,0],[1.,0,0,0]];
    m.fit(x,[false,true]);
    m.adjustPrior(x,[false,true]);
    assert(m.predict(x[0])<.5&&m.predict(x[1])>.5);
}

/// Increase history only for small residuals after a reliable warp.
float quietDepth(float current,float history,float filtered,float width,bool includeEdges=false){
    import std.math : abs;
    if((width>=.08f&&!includeEdges)||abs(current-history)>=.012f)return filtered;
    return filtered+.5f*(history-filtered);
}
unittest {
    assert(quietDepth(.5f,.51f,.506f,0)>.506f);
    assert(quietDepth(.5f,.51f,.506f,.2f)==.506f);
    assert(quietDepth(.5f,.6f,.5f,0)==.5f);
}

/// Select a score cutoff by F-beta on labeled calibration samples only.
double returnCutoff(const(double)[] scores,const(bool)[] labels,double beta=.5){
    enforce(scores.length&&scores.length==labels.length&&beta>0&&beta<=1,"Invalid calibration");
    int positives;
    foreach(i,s;scores){
        enforce(s>=-1&&s<=1,"Invalid score");
        positives+=labels[i];
    }
    double best=0,cutoff=double.infinity;
    foreach(c;50..101){
        double threshold=c*.01;
        int n,hits;
        foreach(i,s;scores)if(s>=threshold){++n;hits+=labels[i];}
        if(!hits)continue;
        double value=(1+beta*beta)*hits/(beta*beta*positives+n);
        if(value>=best){best=value;cutoff=threshold;}
    }
    return cutoff;
}
unittest {
    assert(returnCutoff([.9,.6,.7],[true,false,false])==.9);
    assert(returnCutoff([.8],[false])>1);
}

/// Stabilize only motion-compensated edges with small depth residuals.
float motionDepth(float current,float history,float filtered,float speed,float fb,float luma){
    import std.math : abs;
    if(speed<1||fb>.75f||luma>8||abs(current-history)>.025f)return filtered;
    return filtered+.45f*(history-filtered);
}
unittest {
    assert(motionDepth(.5f,.52f,.51f,2,0,0)>.51f);
    assert(motionDepth(.5f,.52f,.51f,2,1,0)==.51f);
}

/// Limit the lag of moving depth edges and discard history inconsistent with the raw warp.
float suppressTrail(float current,float filtered,float rawWarp,float limit=.003f){
    import std.math : abs;
    import std.algorithm : clamp;
    enforce(limit>=0,"Invalid trail limit");
    if(abs(current-rawWarp)>.02f)return current;
    return current+clamp(filtered-current,-limit,limit);
}
unittest {
    assert(suppressTrail(.5f,.51f,.6f)==.5f);
    assert(suppressTrail(.5f,.51f,.51f)<.504f);
}

/// Smooth stable regions, cap moving-edge history and reject inconsistent warps.
float jointDepth(float current,float history,float rawWarp,float filtered,
                 float width,float speed,float cap=.004f){
    import std.math : abs;
    if(width<.08f)return quietDepth(current,history,filtered,width);
    if(speed<1)return filtered;
    if(abs(rawWarp-current)>.02f)return current;
    return suppressTrail(current,quietDepth(current,history,filtered,width,true),rawWarp,cap);
}
unittest {
    assert(jointDepth(.5f,.6f,.6f,.55f,.1f,3)==.5f);
    assert(jointDepth(.5f,.51f,.51f,.505f,.1f,3)<=.504f);
}

/// Reject unstable moving edges before smoothing. Depth is normalized, flow in pixels.
float guardedJointDepth(float current,float history,float rawWarp,float filtered,
                        float width,float speed,float roundTrip,float threshold=.01f){
    import std.math : abs;
    enforce(threshold>=0&&roundTrip>=0,"Invalid boundary parameters");
    if(width>=.08f&&speed>=1&&(roundTrip>.5f||abs(current-rawWarp)>threshold))
        return current;
    return jointDepth(current,history,rawWarp,filtered,width,speed,.003f);
}
unittest {
    assert(guardedJointDepth(.5f,.51f,.5f,.51f,.1f,2,.6f)==.5f);
    assert(guardedJointDepth(.5f,.51f,.515f,.51f,.1f,2,0)==.5f);
}

/// Motion along the depth gradient crosses the edge. Tangential motion does not.
float directionalDepth(float current,float history,float raw,float filtered,float width,
                       float gx,float gy,float vx,float vy,float fb,float limit=.5f){
    import std.math : abs,hypot;
    enforce(limit>=0,"Invalid normal speed");
    float speed=cast(float)hypot(vx,vy);
    auto grad=hypot(gx,gy);
    if(width>=.08f&&speed>=1&&grad>.001&&abs(vx*gx+vy*gy)<=limit*grad&&fb<=.5f)
        return jointDepth(current,history,raw,filtered,width,speed,.006f);
    return guardedJointDepth(current,history,raw,filtered,width,speed,fb);
}
unittest {
    assert(directionalDepth(.5f,.52f,.515f,.51f,.2f,1,0,2,0,0)==.5f);
    assert(directionalDepth(.5f,.52f,.515f,.51f,.2f,1,0,0,2,0)>.5f);
}

/// Modulate the motion-compensated correction at moving edges only.
float trustedCorrection(float current,float proposed,float confidence,float floor=.8f){
    enforce(confidence>=0&&confidence<=1&&floor>=0&&floor<1,"Invalid history confidence");
    return current+(proposed-current)*max(0f,(confidence-floor)/(1-floor));
}
unittest {
    assert(trustedCorrection(.5f,.51f,.6f)==.5f);
    assert(trustedCorrection(.5f,.51f,1)==.51f);
}

/// Dampen small reversals on aligned flat regions. The caller rejects unreliable warps.
float dampReversal(float current,float previousRaw,float history,float filtered,float width,float gain=.5f){
    import std.math : abs;
    enforce(gain>=0&&gain<=1,"Invalid stabilization gain");
    if(width>=.08f||abs(current-history)>.02f||abs(current-previousRaw)>.02f||
       (current-previousRaw)*(previousRaw-history)>=0)return filtered;
    return filtered+gain*(history-filtered);
}
unittest {
    assert(dampReversal(.50f,.51f,.505f,.50f,0)>.50f);
    assert(dampReversal(.52f,.51f,.505f,.52f,0)==.52f);
    assert(dampReversal(.50f,.51f,.505f,.50f,.1f)==.50f);
}

/// Use reversal damping only where the warp is stable. Suppress memory on motion.
float motionSafeDepth(float current,float previousRaw,float history,float filtered,float width,
                      float speed,float roundTrip,float motionLimit=1){
    import std.math : abs;
    enforce(speed>=0&&roundTrip>=0&&motionLimit>0,"Invalid flow");
    if(roundTrip>.5f||speed>=motionLimit||abs(current-previousRaw)>.02f)return current;
    return dampReversal(current,previousRaw,history,filtered,width,.75f);
}
unittest {
    assert(motionSafeDepth(.5f,.51f,.505f,.504f,0,2,0)==.5f);
    assert(motionSafeDepth(.5f,.51f,.505f,.504f,0,0,0)>.504f);
}

/// Keep established filtering on large changes, relax only small stable reversals.
float selectiveDepth(float current,float previousRaw,float history,float filtered,float width,
                     float speed,float roundTrip,float limit=.01f){
    import std.math : abs;
    enforce(speed>=0&&roundTrip>=0&&limit>=0,"Invalid flow or depth limit");
    if(speed>=1||roundTrip>.5f){
        if(abs(current-previousRaw)>limit&&abs(current-filtered)<.01f)return current;
        return filtered;
    }
    return dampReversal(current,previousRaw,history,filtered,width,.75f);
}
unittest {
    assert(selectiveDepth(.5f,.55f,.55f,.505f,0,2,0)==.5f);
    assert(selectiveDepth(.5f,.51f,.505f,.504f,0,0,0)>.504f);
}

/// Reduce existing corrections in motion, add low-amplitude damping away from it.
float balancedMotionDepth(float current,float raw,float history,float filtered,float width,
                          float speed,float roundTrip,float retain=.9f){
    enforce(retain>=0&&retain<=1&&speed>=0&&roundTrip>=0,"Invalid motion weighting");
    if(speed>=1||roundTrip>.5f)return current+retain*(filtered-current);
    return dampReversal(current,raw,history,filtered,width,.75f);
}
unittest {
    assert(balancedMotionDepth(.5f,.51f,.51f,.51f,0,2,0,.5f)==.505f);
}

/// Reliability accumulated along the backward flow; reject occlusion immediately.
float temporalTrust(float prior,float residual,float roundTrip,float grayDelta){
    import std.math : abs;
    enforce(prior>=0&&prior<=1&&roundTrip>=0&&grayDelta>=0,"Invalid confidence inputs");
    if(abs(residual)>.025f||roundTrip>.75f||grayDelta>12)return 0;
    float evidence=(1-abs(residual)/.025f)*(1-roundTrip/.75f)*(1-grayDelta/12);
    return .7f*prior+.3f*evidence;
}
float temporalBlend(float current,float history,float filtered,float width,float confidence,float gain){
    import std.math : abs;
    enforce(confidence>=0&&confidence<=1&&gain>=0&&gain<=1,"Invalid confidence or gain");
    if(width>=.08f||abs(history-current)>.02f)return filtered;
    return filtered+gain*confidence*(history-filtered);
}
unittest {
    assert(temporalTrust(1,.1f,0,0)==0);
    assert(temporalTrust(0,0,0,0)==.3f);
    assert(temporalBlend(.5f,.51f,.5f,.1f,1,1)==.5f);
}

/// Fixed camera: estimate an additive depth offset from stable background samples.
float backgroundOffset(const(float)[] reference,const(float)[] current,const(ubyte)[] rgb0,const(ubyte)[] rgb){
    import std.math : abs;
    import std.algorithm : sort;
    enforce(reference.length==current.length&&rgb0.length==rgb.length&&rgb.length==3*current.length,"Invalid anchor frame");
    float[] shifts;
    for(size_t i=0;i<current.length;i+=7){
        int delta;
        foreach(c;0..3)delta+=abs(int(rgb[3*i+c])-rgb0[3*i+c]);
        if(delta<=12)shifts~=current[i]-reference[i];
    }
    if(shifts.length<64)return 0;
    shifts.sort;
    return clamp(shifts[$/2],-.1f,.1f);
}
float anchoredDepth(float raw,float history,float offset,int colorChange,float gain){
    import std.math : abs;
    enforce(gain>=0&&gain<=1&&colorChange>=0,"Invalid history controls");
    float v=clamp(raw-offset,0f,1f);
    if(colorChange>18||abs(v-history)>.06f)return v;
    return v+gain*(history-v);
}
unittest {
    assert(anchoredDepth(.5f,.51f,0,30,.8f)==.5f);
    assert(anchoredDepth(.5f,.51f,0,0,.8f)>.5f);
    float[490] a,b;a[]=0;b[]= .05f;
    ubyte[1470] rgb;
    assert(backgroundOffset(a,b,rgb,rgb)==.05f);
}

/// Match the current frame to the previous one with a robust translation estimate.
struct CameraStep { int dx,dy; float mismatch; bool cut; }
CameraStep cameraStep(const(ubyte)[] prev,const(ubyte)[] now,int w,int radius=12,float limit=.45f){
    import std.math : abs;
    enforce(w>0&&now.length==prev.length&&now.length%w==0&&now.length<int.max&&
            radius>=0&&radius<=64&&w>2*radius&&now.length/w>2*radius&&limit>=0&&limit<=1,"Invalid camera input");
    int h=cast(int)now.length/w;
    CameraStep result;
    double best=double.max;
    foreach(dy;-radius..radius+1)foreach(dx;-radius..radius+1){
        long error,count,failed;
        for(int y=radius;y<h-radius;y+=8)for(int x=radius;x<w-radius;x+=8){
            int i=y*w+x;
            int delta=abs(int(now[i])-prev[i+dy*w+dx]);
            error+=min(delta,40);
            failed+=delta>32;
            ++count;
        }
        double score=double(error)/count+.001*(abs(dx)+abs(dy));
        if(score<best){
            best=score;
            float fraction=float(failed)/count;
            result=CameraStep(dx,dy,fraction,fraction>limit);
        }
    }
    return result;
}
unittest {
    ubyte[1024] a,b;b[]=255;
    assert(cameraStep(a,b,32).cut);
    auto p=cameraStep(a,a,32);
    assert(!p.cut&&p.dx==0&&p.dy==0);
}

/// Map output pixel coordinates to a previous frame about the image center.
struct CameraSimilarity {
    double angle=0,scale=1,dx=0,dy=0;
    double[2] sample(double x,double y,int w,int h) const {
        import std.math : sin,cos;
        double a=scale*cos(angle),b=scale*sin(angle);
        double u=x-w*.5,v=y-h*.5;
        return [a*u-b*v+dx+w*.5,b*u+a*v+dy+h*.5];
    }
}
CameraSimilarity fitCamera(const(ubyte)[] prev,const(ubyte)[] cur,int w){
    import std.math : round,cos,sin,abs,PI;
    enforce(w>=64&&cur.length==prev.length&&cur.length<int.max&&cur.length%w==0&&cur.length/w>=64,"Invalid camera frames");
    int h=cast(int)cur.length/w;
    CameraSimilarity best;
    double cost=double.max;
    foreach(pass;0..3){
        auto center=best;
        int span=pass==0?2:1;
        double step=[1.,.5,.25][pass];
        foreach(r;-span..span+1)foreach(z;-span..span+1)foreach(i;-span..span+1)foreach(j;-span..span+1){
            auto p=CameraSimilarity(center.angle+r*step*PI/90,center.scale+.03*z*step,
                                    center.dx+4*i*step,center.dy+4*j*step);
            double a=p.scale*cos(p.angle),b=p.scale*sin(p.angle);
            long sum,count;
            for(int y=12;y<h-12;y+=9)for(int x=12;x<w-12;x+=9){
                double u=x-w*.5,v=y-h*.5;
                int px=cast(int)round(a*u-b*v+p.dx+w*.5),py=cast(int)round(b*u+a*v+p.dy+h*.5);
                if(px>=0&&px<w&&py>=0&&py<h){
                    sum+=min(abs(int(cur[y*w+x])-prev[py*w+px]),40);++count;
                }
            }
            double error=double(sum)/count+.001*(abs(p.dx)+abs(p.dy)+abs(p.angle)+abs(p.scale-1));
            if(error<cost){cost=error;best=p;}
        }
    }
    return best;
}

/// Sustained changes of mean and contrast for ramps to or from black.
struct FadeState {
    private double priorMean=0,priorSpread=0;
    private int streak,sign;
    private bool ready;
    bool update(const(ubyte)[] frame){
        import std.math : sqrt,abs;
        enforce(frame.length>0,"Empty frame");
        double sum=0,sq=0;
        foreach(v;frame){sum+=v;sq+=double(v)*v;}
        double mean=sum/frame.length,spread=sqrt(max(0.,sq/frame.length-mean*mean));
        double d=mean-priorMean;
        int dir=d>0?1:-1;
        bool candidate=ready&&abs(d)>2&&abs(d)<32&&abs(spread-priorSpread)>.6;
        streak=candidate?(dir==sign?min(100,streak+1):1):0;
        sign=dir;priorMean=mean;priorSpread=spread;ready=true;
        return streak>=3;
    }
}
unittest {
    FadeState f;
    assert(!f.update([0,200])&&!f.update([0,180])&&!f.update([0,160]));
    assert(f.update([0,140])&&!f.update([0,140]));
}

/// Repeated aligned changes of similar amplitude indicate a linear dissolve.
struct DissolveState {
    private short[] delta;
    private int run;
    bool update(const(ubyte)[] previous,const(ubyte)[] current){
        import std.math : abs;
        enforce(previous.length&&previous.length==current.length,"Invalid dissolve pair");
        if(delta.length!=current.length){delta=new short[current.length];run=0;}
        long energy,error;
        foreach(i,v;current){
            int d=int(v)-previous[i];
            energy+=abs(d);error+=abs(d-delta[i]);delta[i]=cast(short)d;
        }
        run=energy>current.length*2&&error<energy*.35?min(100,run+1):0;
        return run>=2;
    }
}
unittest {
    DissolveState d;
    assert(!d.update([10,40],[20,30]));
    assert(!d.update([20,30],[30,20]));
    assert(d.update([30,20],[40,10]));
}
struct ProjectiveCamera {
    double[8] p=[1.,0,0,0,1,0,0,0];
    double[2] sample(double x,double y,int w,int h) const {
        double u=x-w*.5,v=y-h*.5,d=1+p[6]*u+p[7]*v;
        return [w*.5+(p[0]*u+p[1]*v+p[2])/d,h*.5+(p[3]*u+p[4]*v+p[5])/d];
    }
}
ProjectiveCamera refinePerspective(const(ubyte)[] prev,const(ubyte)[] cur,int w,CameraSimilarity seed){
    import std.math : sin,cos,abs;
    enforce(w>=64&&prev.length==cur.length&&cur.length<int.max&&cur.length%w==0&&cur.length/w>=64);
    int h=cast(int)cur.length/w;
    double a=seed.scale*cos(seed.angle),b=seed.scale*sin(seed.angle);
    auto best=ProjectiveCamera([a,-b,seed.dx,b,a,seed.dy,0.,0.]);
    double cost(ProjectiveCamera m){
        double sum=0;
        for(int y=12;y<h-12;y+=9)for(int x=12;x<w-12;x+=9){
            auto q=m.sample(x,y,w,h);
            if(!(q[0]>=0&&q[1]>=0&&q[0]<w-1&&q[1]<h-1)){sum+=40;continue;}
            int i=cast(int)(q[0])+w*cast(int)(q[1]);
            double u=q[0]-cast(int)(q[0]),v=q[1]-cast(int)(q[1]);
            auto z=(1-v)*((1-u)*prev[i]+u*prev[i+1])+v*((1-u)*prev[i+w]+u*prev[i+w+1]);
            sum+=min(40.,abs(cur[y*w+x]-z));
        }
        return sum;
    }
    double score=cost(best),s=max(w,h);
    foreach(step;[4.,2.,1.,.5,.25,.125])foreach(pass;0..3)foreach(j;0..8){
        auto center=best;
        foreach(sign;[-1,1]){
            auto m=center;
            m.p[j]+=sign*step*(j>=6?8/(s*s):j%3==2?1.:2./s);
            if(abs(m.p[6])*w+abs(m.p[7])*h>1)continue;
            double e=cost(m);
            if(e<score){score=e;best=m;}
        }
    }
    return best;
}
unittest{
    ProjectiveCamera m;
    m.p[6]=.001;
    assert(m.sample(160,60,120,120)[0]<151);
    ubyte[4096] a;
    assert(refinePerspective(a,a,64,CameraSimilarity.init).p==ProjectiveCamera.init.p);
}
/// Search local residual motion around the projective prediction, excluding center.
int[2] parallaxMatch(const(ubyte)[] prev,const(ubyte)[] cur,int w,int x,int y,int u,int v,bool prune=false){
    import std.math : abs;
    enforce(w>=15&&cur.length==prev.length&&cur.length%w==0&&cur.length<int.max);
    int h=cast(int)cur.length/w;
    int[2] best=[u,v];
    if(x<3||y<3||x>=w-3||y>=h-3||u<7||v<7||u>=w-7||v>=h-7)return best;
    int score=int.max;
    if(prune){
        score=0;
        foreach(b;-3..4)foreach(a;-3..4)if(a||b)
            score+=min(40,abs(int(cur[(y+b)*w+x+a])-prev[(v+b)*w+u+a]));
    }
    foreach(j;-4..5)candidate: foreach(i;-4..5){
        int e=12*(abs(i)+abs(j));
        if(prune&&e>score)continue;
        foreach(b;-3..4){
            foreach(a;-3..4)if(a||b)
                e+=min(40,abs(int(cur[(y+b)*w+x+a])-prev[(v+j+b)*w+u+i+a]));
            if(prune&&e>score)continue candidate;
        }
        if(e<score||(prune&&e==score&&best==[u,v]&&(j<0||(!j&&i<0)))){best=[u+i,v+j];score=e;}
    }
    return best;
}
unittest{
    ubyte[400] a,b;
    foreach(i,ref p;a)p=cast(ubyte)(i*37);
    b[0..398]=a[2..400];
    assert(parallaxMatch(a,b,20,10,10,10,10)==[12,10]);
    assert(parallaxMatch(a,b,20,10,10,10,10,true)==[12,10]);
}
/// Rows are x,y,u,v. The last two fields are replaced by matched coordinates.
alias ParallaxKernel = extern(C) int function(const(ubyte)*,const(ubyte)*,int,int,int*,int);
void gpuParallax(ParallaxKernel kernel,const(ubyte)[] prev,const(ubyte)[] cur,int w,int[4][] rows){
    enforce(kernel !is null&&w>=15&&prev.length==cur.length&&cur.length%w==0&&cur.length<int.max&&cur.length/w>=15&&rows.length<int.max);
    if(rows.length)enforce(kernel(prev.ptr,cur.ptr,w,cast(int)(cur.length/w),rows[0].ptr,cast(int)rows.length)==0,"CUDA parallax failed");
}
unittest{
    import std.exception : assertThrown;
    assertThrown(gpuParallax(null,null,null,0,null));
}
alias ResidentKernel = extern(C) int function(const(ubyte)*,int,int,int,int*,int);
void residentCuda(ResidentKernel kernel,const(ubyte)[] frames,int w,int h,int[4][] rows){
    enforce(kernel !is null&&w>=15&&h>=15);
    size_t n=size_t(w)*h;
    enforce(n<=int.max&&frames.length%n==0&&frames.length/n>=2&&frames.length/n<=int.max);
    int length=cast(int)(frames.length/n);
    enforce(rows.length&&rows.length<=int.max&&rows.length%(length-1)==0);
    enforce(kernel(frames.ptr,w,h,length,rows[0].ptr,cast(int)rows.length)==0,"CUDA resident search failed");
}
unittest{
    import std.exception : assertThrown;
    assertThrown(residentCuda(null,null,0,0,null));
}
alias StreamKernel=extern(C) int function(void**,const(ubyte)*,int,int,int*,int);
struct CudaPatchStream {
    @disable this(this);
    StreamKernel kernel;
    private void* state;
    bool push(const(ubyte)[] pixels,int width,int[4][] rows){
        enforce(kernel !is null&&width>=15&&pixels.length%width==0&&pixels.length<int.max&&rows.length&&rows.length<int.max);
        int result=kernel(&state,pixels.ptr,width,cast(int)(pixels.length/width),rows[0].ptr,cast(int)rows.length);
        enforce(result>=0,"CUDA stream failure");
        return result==1;
    }
    void close(){if(state)kernel(&state,null,0,0,null,0);}
}

/// Forward tracking with optional host snapshots. Close before changing clip.
struct CudaFollowStream {
    @disable this(this);
    StreamKernel kernel;
    private void* state;
    private int count;
    bool push(const(ubyte)[] frame,int width,int[4][] snapshot=null){
        enforce(kernel !is null&&width>=15&&frame.length>=15L*width&&
            frame.length<int.max&&frame.length%width==0);
        if(!state){
            enforce(snapshot.length>0&&snapshot.length<int.max);
            count=cast(int)snapshot.length;
        }
        enforce(!snapshot.length||snapshot.length==count);
        int result=kernel(&state,frame.ptr,width,cast(int)(frame.length/width),
            snapshot.length?snapshot[0].ptr:null,count);
        enforce(result>=0,"CUDA tracking failure");
        return result==1;
    }
    void close(){if(state)kernel(&state,null,0,0,null,0);}
}
unittest{
    import std.exception : assertThrown;
    CudaFollowStream s;
    assertThrown(s.push(null,15));
}

/// Device-resident float32 feature planes. The caller owns the CUDA stream.
alias TileKernel=extern(C) int function(const(float)*,float*,int,int,int,int,int,int,void*);
struct FeatureTiles {
    int planes,length,inner,parts,halo;
    int elements(bool tiled)const{
        enforce(planes>0&&length>0&&inner>0&&parts>0&&length%parts==0&&halo>=0);
        long extent=length+2L*parts*halo;
        enforce(extent<=int.max/planes/inner);
        return cast(int)(planes*(tiled?extent:length)*inner);
    }
    void launch(TileKernel kernel,const(float)* src,float* dst,bool join,void* stream=null)const{
        elements(true);
        enforce(kernel !is null&&src !is null&&dst !is null&&src!=dst);
        enforce(kernel(src,dst,planes,length,inner,parts,halo,join,stream)==0,"CUDA tile mapping failed");
    }
}
unittest{
    import std.exception : assertThrown;
    auto layout=FeatureTiles(4,96,10,2,1);
    assert(layout.elements(true)==4000&&layout.elements(false)==3840);
    assertThrown(FeatureTiles(4,95,10,2,1).elements(true));
}

/// Offline review with one frame of latency. Keep the current predicted position.
bool reviewVisibility(float visibility,float nextVisibility,float dx,float dy,float radius){
    enforce(radius>=0&&isFinite(radius));
    return visibility>.5f||(radius>0&&nextVisibility>.5f&&dx*dx+dy*dy<=radius*radius);
}
unittest{
    assert(reviewVisibility(0,1,3,4,5));
    assert(!reviewVisibility(0,1,3,4,4));
    assert(!reviewVisibility(0,0,0,0,4));
}

/// Mean absolute intensity difference on a 7x7 patch, with replicated edges.
double recoveryDifference(const(ubyte)[] before,const(ubyte)[] after,int w,
                          float x,float y,float u,float v){
    import std.math : abs;
    enforce(w>0&&before.length&&before.length==after.length&&before.length%w==0&&before.length<int.max);
    if(!isFinite(x)||!isFinite(y)||!isFinite(u)||!isFinite(v))return double.infinity;
    int h=cast(int)before.length/w;
    int index(float a,float b,int dx,int dy){
        return clamp(cast(int)round(clamp(b,0f,float(h-1)))+dy,0,h-1)*w+
               clamp(cast(int)round(clamp(a,0f,float(w-1)))+dx,0,w-1);
    }
    int sum;
    foreach(j;-3..4)foreach(i;-3..4)
        sum+=abs(int(before[index(x,y,i,j)])-int(after[index(u,v,i,j)]));
    return sum/49.;
}
unittest{
    ubyte[] a=[7],b=[1];
    assert(recoveryDifference(a,b,1,0,0,0,0)==6);
}

/// Reject isolated visibility spikes or require appearance agreement on return.
bool confirmReappearance(bool wasVisible,bool nowVisible,bool nextVisible,
                         double difference,double limit,bool allowSimilar=false){
    enforce(limit>=0);
    return nowVisible&&(wasVisible||(allowSimilar?(nextVisible||difference<=limit):(nextVisible&&difference<=limit)));
}
unittest{
    assert(!confirmReappearance(false,true,false,0,255));
    assert(!confirmReappearance(false,true,true,22,20));
    assert(confirmReappearance(true,true,false,99,0));
}


/// True when the only visible frame in a full centered window is its center.
bool isolatedReturn(const(float)[] data,size_t index,size_t stride,int radius){
    enforce(index<data.length&&stride>0&&radius>0);
    if(index/stride<radius||(data.length-1-index)/stride<radius)return false;
    foreach(j;1..radius+1)if(data[index-j*stride]>.5f||data[index+j*stride]>.5f)return false;
    return data[index]>.5f;
}
unittest{
    float[] a=[1,0,1,0,0];
    assert(isolatedReturn(a,2,1,1)&&!isolatedReturn(a,2,1,2));
    assert(!isolatedReturn(a,0,1,1));
}
