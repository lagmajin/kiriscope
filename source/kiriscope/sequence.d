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
}

ParallaxFrame parallaxRGB(const(ubyte)[] rgb, const(ubyte)[] depth,
                          uint width, uint height, double shift, double pivot=.5) {
    enforce(width && height && width<=int.max && height<=size_t.max/width/3 &&
            depth.length==size_t(width)*height && rgb.length==depth.length*3,
            "Invalid RGB or depth dimensions");
    enforce(isFinite(shift) && pivot>=0 && pivot<=1 && shift>=-double(width) &&
            shift<=double(width), "Invalid parallax");
    ParallaxFrame result;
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
