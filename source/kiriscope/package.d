module kiriscope;

public import kiriscope.mat;
public import kiriscope.cpu;
public import kiriscope.vectorops;
public import kiriscope.spectral;
public import kiriscope.features;
public import kiriscope.accelerate;
public import kiriscope.decode;
public import kiriscope.profiles;
public import kiriscope.imgproc;
public import kiriscope.geometry;
public import kiriscope.regions;

public import kiriscope.tracking;
public import kiriscope.sequence;
public import kiriscope.memory;
public import kiriscope.keying;
public import kiriscope.maskarchive;
public import kiriscope.layers;
public import kiriscope.studio;
public import kiriscope.studiofx;
public import kiriscope.stream;
public import kiriscope.portable;
public import kiriscope.dispatch;
public import kiriscope.colorstream;
public import kiriscope.plane;

import std.algorithm : min, max, clamp;
import std.exception : enforce;
import std.math : sqrt, round, exp, ceil;
import std.string : toStringz, fromStringz;

/// Interleaved 8-bit gray or RGB pixels in row-major order.
struct Image {
    private uint w, h, c;
    private ubyte[] data;

    this(uint width, uint height, uint channels = 1) {
        enforce(width && height && (channels == 1 || channels == 3),
                "Expected positive dimensions and 1 or 3 channels");
        enforce(width <= size_t.max / height / channels, "Image too large");
        w = width;
        h = height;
        c = channels;
        data = new ubyte[cast(size_t) w * h * c];
    }

    @property uint width() const { return w; }
    @property uint height() const { return h; }
    @property uint channels() const { return c; }
    @property ubyte[] pixels() { return data; }
    @property const(ubyte)[] pixels() const { return data; }

    private void check() const { enforce(data.length, "Empty image"); }

    /// Mutable zero-copy view, retaining the original backing array.
    Mat8 asMat() {
        enforce(w<=int.max && h<=int.max);
        return Mat8.wrap(data,cast(int)w,cast(int)h,cast(int)c);
    }

    Image gray() const {
        check();
        auto dst = Image(w, h);
        if (c == 1) dst.data[] = data[];
        else foreach (i, ref p; dst.data) {
            auto j = i * 3;
            p = cast(ubyte)((299 * data[j] + 587 * data[j+1] + 114 * data[j+2] + 500) / 1000);
        }
        return dst;
    }

    Image threshold(ubyte level) const {
        auto dst = gray();
        foreach (ref p; dst.data) p = p > level ? 255 : 0;
        return dst;
    }

    ubyte otsuLevel() const {
        auto src = gray();
        size_t[256] hist;
        double sum = 0;
        foreach (p; src.data) {
            hist[p]++;
            sum += p;
        }
        double left = 0, partial = 0, best = 0;
        ubyte level;
        foreach (i, count; hist) {
            left += count;
            partial += cast(double)i * count;
            double right = src.data.length - left;
            if (!left || !right) continue;
            double delta = partial / left - (sum - partial) / right;
            double score = left * right * delta * delta;
            if (score > best) {
                best = score;
                level = cast(ubyte)i;
            }
        }
        return level;
    }

    private size_t index(long x, long y, uint channel = 0) const {
        auto row = cast(size_t)clamp(y, 0L, cast(long)h - 1);
        auto col = cast(size_t)clamp(x, 0L, cast(long)w - 1);
        return (row * w + col) * c + channel;
    }

    Image resize(uint width, uint height) const {
        check();
        auto dst = Image(width, height, c);
        foreach (y; 0 .. height) foreach (x; 0 .. width) {
            double u = max(0.0, (x + 0.5) * w / width - 0.5);
            double v = max(0.0, (y + 0.5) * h / height - 0.5);
            long i = cast(long)u, j = cast(long)v;
            double a = u - i, b = v - j;
            foreach (k; 0 .. c) {
                double top = (1-a)*data[index(i,j,k)] + a*data[index(i+1,j,k)];
                double bottom = (1-a)*data[index(i,j+1,k)] + a*data[index(i+1,j+1,k)];
                dst.data[dst.index(x,y,k)] = cast(ubyte)round((1-b)*top + b*bottom);
            }
        }
        return dst;
    }

    Image blur(double sigma = 1) const {
        check();
        enforce(sigma > 0 && sigma <= 100, "Expected 0 < sigma <= 100");
        int r = cast(int)ceil(3 * sigma);
        auto kernel = new double[2*r+1];
        double sum = 0;
        foreach (i; -r .. r+1) {
            double t = i / sigma;
            kernel[i+r] = exp(-0.5*t*t);
            sum += kernel[i+r];
        }
        foreach (ref weight; kernel) weight /= sum;
        auto tmp = new double[data.length];
        auto dst = Image(w,h,c);
        foreach (vertical; [false, true])
            foreach (y; 0L .. cast(long)h) foreach (x; 0L .. cast(long)w)
                foreach (k; 0 .. c) {
                    double value = 0;
                    foreach (i; -r .. r+1)
                        value += kernel[i+r] * (vertical ? tmp[index(x,y+i,k)] : data[index(x+i,y,k)]);
                    if (vertical) dst.data[index(x,y,k)] = cast(ubyte)round(value);
                    else tmp[index(x,y,k)] = value;
                }
        return dst;
    }

    /// Saturated Sobel magnitude with replicated borders.
    Image edges() const {
        auto src = gray();
        auto dst = Image(w,h);
        foreach (y; 0L .. cast(long)h) foreach (x; 0L .. cast(long)w) {
            int dx, dy;
            foreach (i; -1 .. 2) {
                int weight = i == 0 ? 2 : 1;
                dx += weight * (src.data[src.index(x+1,y+i)] - src.data[src.index(x-1,y+i)]);
                dy += weight * (src.data[src.index(x+i,y+1)] - src.data[src.index(x+i,y-1)]);
            }
            dst.data[dst.index(x,y)] = cast(ubyte)min(255.0, round(sqrt(cast(double)(dx*dx+dy*dy))));
        }
        return dst;
    }

    void savePNG(string path) const {
        check();
        Png png;
        png.width = w;
        png.height = h;
        png.format = c == 3 ? 2 : 0;
        scope(exit) png_image_free(&png);
        enforce(png_image_write_to_file(&png, path.toStringz, 0, data.ptr, 0, null), png.error());
    }
}

Image loadPNG(string path) {
    Png png;
    scope(exit) png_image_free(&png);
    enforce(png_image_begin_read_from_file(&png, path.toStringz), png.error());
    png.format = 2; // PNG_FORMAT_RGB
    auto dst = Image(png.width, png.height, 3);
    ubyte[3] black;
    enforce(png_image_finish_read(&png, black.ptr, dst.data.ptr, 0, null), png.error());
    return dst;
}

Image toImage(const Mat8 src) {
    enforce(src.channels==1 || src.channels==3,"Convert to gray or RGB first");
    auto dst=Image(src.width,src.height,src.channels);
    auto v=dst.asMat();
    src.copyTo(v);
    return dst;
}

/// Read PNG as gray, gray-alpha, RGB or RGBA. Default keeps alpha.
Mat8 readPNG(string path,int channels=4) {
    enforce(channels>=1 && channels<=4);
    Png png;
    scope(exit) png_image_free(&png);
    enforce(png_image_begin_read_from_file(&png,path.toStringz),png.error());
    enforce(png.width<=int.max && png.height<=int.max);
    png.format=channels-1;
    auto dst=Mat8(cast(int)png.width,cast(int)png.height,channels);
    ubyte[3] black;
    enforce(png_image_finish_read(&png,black.ptr,dst.pixels.ptr,0,null),png.error());
    return dst;
}

void writePNG(const Mat8 src,string path) {
    enforce(!src.empty && src.stride<=int.max);
    Png png;
    scope(exit) png_image_free(&png);
    png.width=src.width;png.height=src.height;png.format=src.channels-1;
    enforce(png_image_write_to_file(&png,path.toStringz,0,src.row(0).ptr,
            cast(int)src.stride,null),png.error());
}

// libpng 1.6 simplified API (png_image, version 1).
private struct Png {
    void* opaque;
    uint ver = 1, width, height, format, flags, entries, status;
    char[64] message;
    string error() { return message.ptr.fromStringz.idup; }
}

private extern(C) {
    int png_image_begin_read_from_file(Png*, const(char)*);
    int png_image_finish_read(Png*, const(ubyte)*, void*, int, void*);
    int png_image_write_to_file(Png*, const(char)*, int, const(void)*, int, const(void)*);
    void png_image_free(Png*);
}

unittest {
    auto a = Image(3,1,3);
    a.pixels[] = [255,0,0, 0,255,0, 0,0,255];
    assert(a.gray.pixels == [76,150,29]);
    assert(a.resize(3,1).pixels == a.pixels);
}

unittest {
    auto a = Image(2,1);
    a.pixels[] = [20,220];
    assert(a.resize(3,1).pixels == [20,120,220]);
    assert(a.otsuLevel == 20);
    assert(a.threshold(a.otsuLevel).pixels == [0,255]);
}

unittest {
    auto a = Image(3,1);
    a.pixels[] = [20,10,0];
    assert(a.edges.pixels == [40,80,40]);
    assert(a.blur.pixels == [16,10,4]);
    auto b = Image(1,1);
    b.pixels[0] = 99;
    assert(b.blur.pixels == [99]);
    assert(b.edges.pixels == [0]);
}

unittest {
    import std.exception : assertThrown;
    assertThrown(Image(0,1));
    assertThrown(Image(1,1,2));
    assertThrown(Image(1,1).blur(0));
    assertThrown(Image.init.gray());
}

unittest {
    import std.file : tempDir, remove;
    import std.path : buildPath;
    import std.uuid : randomUUID;
    auto path = buildPath(tempDir, randomUUID().toString ~ ".png");
    auto a = Image(2,1,3);
    a.pixels[] = [255,0,0, 10,20,30];
    a.savePNG(path);
    scope(exit) remove(path);
    assert(loadPNG(path).pixels == a.pixels);
    a.gray.savePNG(path);
    assert(loadPNG(path).pixels == [76,76,76,18,18,18]);
}

unittest {
    import std.file : tempDir,remove;
    import std.path : buildPath;
    import std.uuid : randomUUID;
    auto a=Image(5,3,3);
    a.asMat[1,2,0]=143;
    assert(a.pixels[21]==143);
    assert(a.asMat.toImage.pixels==a.pixels);
    foreach(c;1..5){
        auto v=Mat8(11,6,c).roi(2,1,7,4);
        foreach(y;0..4)foreach(i,ref p;v.row(y))p=cast(ubyte)(y*49+i*7);
        auto path=buildPath(tempDir,randomUUID().toString~".png");
        v.writePNG(path);
        scope(exit)remove(path);
        assert(readPNG(path,c).pixels==v.clone().pixels);
    }
}
