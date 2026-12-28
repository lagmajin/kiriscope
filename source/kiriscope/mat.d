module kiriscope.mat;

import std.exception : enforce;
import std.traits : isFloatingPoint;
import std.math : round, isNaN, sqrt;
import std.algorithm : min, max;

enum isPixel(T) = is(T == ubyte) || is(T == ushort) || is(T == short)
    || is(T == int) || is(T == float) || is(T == double);

/// Floating outputs keep their range. Integer outputs saturate after nearest rounding.
T pixelCast(T)(double v) if (isPixel!T) {
    static if (isFloatingPoint!T) return cast(T)v;
    else {
        if (isNaN(v)) return 0;
        if (v <= T.min) return T.min;
        if (v >= T.max) return T.max;
        return cast(T)round(v);
    }
}

/// Interleaved row-major storage. Shape uses pixels, stride uses scalar elements.
/// Struct assignment shares pixels. clone() always detaches.
struct Mat(T) if (isPixel!T) {
    alias Element = T;
    private T[] storage;
    private int w, h, c;
    private size_t step;

    private static size_t checkedRow(int width, int height, int channels) {
        enforce(width > 0 && height > 0 && channels >= 1 && channels <= 4,
                "Expected a positive image with 1 to 4 channels");
        enforce(width <= int.max / channels, "Row is too wide");
        auto n = size_t(width) * channels;
        enforce(n <= size_t.max / T.sizeof / height, "Image size overflow");
        return n;
    }

    this(int width, int height, int channels = 1) {
        create(width,height,channels);
    }

    /// Reuses a matching destination, including a subimage or external view.
    void create(int width, int height, int channels = 1) {
        auto n = checkedRow(width,height,channels);
        if (width == w && height == h && channels == c) return;
        storage = new T[n * height];
        w = width; h = height; c = channels; step = n;
    }

    /// The caller must keep non-GC memory alive for the lifetime of every view.
    static Mat wrap(T[] buffer, int width, int height, int channels = 1, size_t stride = 0) {
        auto n = checkedRow(width,height,channels);
        if (!stride) stride = n;
        enforce(stride >= n && buffer.length >= n &&
                (height == 1 || stride <= (buffer.length - n) / (height - 1)),
                "Invalid stride or short buffer");
        Mat v;
        v.storage = buffer[0 .. stride * (height - 1) + n];
        v.w = width; v.h = height; v.c = channels; v.step = stride;
        return v;
    }

    @property int width() const { return w; }
    @property int height() const { return h; }
    @property int channels() const { return c; }
    @property size_t stride() const { return step; }
    @property bool empty() const { return !storage.length; }
    @property bool continuous() const { return !empty && (h == 1 || step == w*c); }
    inout(T)[] row(int y) inout {
        enforce(y >= 0 && y < h, "Row outside image");
        return storage[step*y .. step*y+w*c];
    }
    inout(T)[] pixels() inout {
        enforce(continuous, "Non-contiguous image: use row or clone");
        return storage;
    }
    ref inout(T) opIndex(int y, int x, int channel=0) inout {
        enforce(x >= 0 && x < w && channel >= 0 && channel < c, "Invalid pixel index");
        return row(y)[x*c+channel];
    }
    Mat roi(int x,int y,int width,int height) {
        enforce(x>=0 && y>=0 && width>0 && height>0 && width<=w-x && height<=h-y,
                "ROI outside image");
        return wrap(storage[step*y+x*c .. $],width,height,c,step);
    }
    void fill(T value) {
        enforce(!empty);
        foreach (y; 0..h) row(y)[] = value;
    }
    Mat clone() const {
        auto dst = Mat(w,h,c);
        foreach (y; 0..h) dst.row(y)[] = row(y)[];
        return dst;
    }
    bool overlaps(const Mat other) const {
        if (empty || other.empty) return false;
        auto a=cast(size_t)storage.ptr, b=cast(size_t)other.storage.ptr;
        return a<=b ? b-a < storage.length*T.sizeof : a-b < other.storage.length*T.sizeof;
    }
    void copyTo(ref Mat dst) const {
        enforce(!empty);
        if (overlaps(dst)) {
            auto tmp=clone();
            tmp.copyTo(dst);
            return;
        }
        dst.create(w,h,c);
        foreach (y;0..h) dst.row(y)[] = row(y)[];
    }
    void copyTo(ref Mat dst, const Mat!ubyte mask) const {
        enforce(!empty && mask.width==w && mask.height==h && mask.channels==1);
        auto source=overlaps(dst)?clone():this;
        static if (is(T==ubyte)) auto selection=mask.overlaps(dst)?mask.clone():mask;
        else auto selection=mask;
        dst.create(w,h,c);
        foreach(y;0..h){
            auto a=source.row(y), b=dst.row(y), m=selection.row(y);
            foreach(x;0..w) if(m[x]) b[x*c..x*c+c]=a[x*c..x*c+c];
        }
    }
    Mat!U convertTo(U)(double scale=1, double offset=0) const if (isPixel!U) {
        auto dst=Mat!U(w,h,c);
        foreach(y;0..h){
            auto b=dst.row(y);
            foreach(i,v;row(y)) b[i]=pixelCast!U(double(v)*scale+offset);
        }
        return dst;
    }
}

alias Mat8 = Mat!ubyte;
alias Mat16 = Mat!ushort;
alias Mat32f = Mat!float;
alias Mat64f = Mat!double;

void requireSame(T,U)(const Mat!T a,const Mat!U b) {
    enforce(!a.empty && a.width==b.width && a.height==b.height && a.channels==b.channels,
            "Incompatible image shapes");
}

Mat!T[] splitChannels(T)(const Mat!T src) {
    enforce(!src.empty);
    auto channels=new Mat!T[src.channels];
    foreach(k,ref dst;channels){
        dst.create(src.width,src.height);
        foreach(y;0..src.height){
            auto a=src.row(y), b=dst.row(y);
            foreach(x;0..src.width)b[x]=a[x*src.channels+k];
        }
    }
    return channels;
}

Mat!T mergeChannels(T)(const(Mat!T)[] src) {
    enforce(src.length && src.length<=4 && src[0].channels==1);
    auto dst=Mat!T(src[0].width,src[0].height,cast(int)src.length);
    foreach(k,m;src){
        requireSame(src[0],m);
        foreach(y;0..m.height){
            auto b=dst.row(y);
            foreach(x,p;m.row(y))b[x*src.length+k]=p;
        }
    }
    return dst;
}

struct ChannelStats {
    double minimum, maximum, mean, deviation;
    size_t count;
}

ChannelStats[] statistics(T)(const Mat!T src, const Mat8 mask=Mat8.init) {
    enforce(!src.empty && (mask.empty || (mask.width==src.width &&
            mask.height==src.height && mask.channels==1)));
    auto result=new ChannelStats[src.channels];
    foreach(ref s;result) s.mean=s.deviation=0;
    foreach(y;0..src.height){
        auto row=src.row(y);
        foreach(x;0..src.width){
            if(!mask.empty && !mask[y,x])continue;
            foreach(k,ref s;result){
                double v=row[x*src.channels+k];
                if(!s.count)s.minimum=s.maximum=v;
                s.minimum=min(s.minimum,v);s.maximum=max(s.maximum,v);
                auto delta=v-s.mean;
                s.count++;
                s.mean+=delta/s.count;
                s.deviation+=delta*(v-s.mean);
            }
        }
    }
    foreach(ref s;result)if(s.count)s.deviation=sqrt(s.deviation/s.count);
    return result;
}

size_t[256] histogram(const Mat8 src,int channel=0) {
    enforce(channel>=0 && channel<src.channels);
    size_t[256] bins;
    foreach(y;0..src.height){
        auto r=src.row(y);
        foreach(x;0..src.width)bins[r[x*src.channels+channel]]++;
    }
    return bins;
}

unittest {
    import std.exception : assertThrown;
    auto raw=new ubyte[21];
    auto a=Mat8.wrap(raw,3,2,3,12);
    a.fill(20);
    assert(!a.continuous && raw[9]==0 && raw[20]==20);
    auto b=a.roi(1,0,2,2);
    b[1,0,2]=91;
    assert(a[1,1,2]==91 && b.clone().continuous);
    assertThrown(b.pixels);
    assertThrown(a.roi(-1,0,1,1));
    assertThrown(Mat8.wrap(raw,3,2,3,size_t.max));
    assertThrown(Mat64f(int.max,int.max,1));
    auto m=b.convertTo!float(0.5).convertTo!ubyte(2);
    assert(mergeChannels(m.splitChannels()).pixels==b.clone().pixels);
    auto mask=Mat8(2,2);mask[1,0]=1;
    Mat8 d;
    b.copyTo(d,mask);
    assert(d[1,0,2]==91 && d[0,0]==0);
    assert(b.statistics(mask)[2].mean==91 && b.histogram(2)[91]==1);
    auto line=Mat8(5,1);
    line.pixels[]=[1,2,3,4,5];
    auto tail=line.roi(1,0,4,1);
    line.roi(0,0,4,1).copyTo(tail);
    assert(line.pixels==[1,1,2,3,4]);
    assert(pixelCast!ubyte(-1)==0 && pixelCast!ushort(70000)==65535);
}
