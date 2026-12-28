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
                         double shift, double pivot=.5, ubyte tolerance=16, int maxEdgeError=-1) {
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
