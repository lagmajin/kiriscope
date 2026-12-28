module kiriscope.tracking;

import kiriscope : Image;
import std.algorithm : min, max, clamp;
import std.exception : enforce;
import std.math : isFinite, sqrt, abs, ceil, round, hypot;

struct Point {
    double x = 0, y = 0;
    private bool valid() const { return isFinite(x) && isFinite(y); }
}

/// Unit frame interval and unit acceleration/measurement variance.
/// The independent axes share the same position/velocity covariance.
struct Kalman2D {
    private Point p, v;
    private double a = 1, b = 0, c = 9;

    this(Point initial, Point velocity = Point.init) {
        enforce(initial.valid && velocity.valid, "Invalid initial state");
        p = initial;
        v = velocity;
    }

    @property Point position() const { return p; }
    @property Point velocity() const { return v; }
    @property double sigma() const { return sqrt(a); }

    /// Call once per frame, including during occlusion.
    Point predict() {
        p.x += v.x;
        p.y += v.y;
        a += 2*b + c + 0.25;
        b += c + 0.5;
        c += 1;
        return p;
    }

    /// Call only on a confirmed observation.
    Point correct(Point z) {
        enforce(z.valid, "Invalid observation");
        double k = a/(a+1), l = b/(a+1);
        v.x += l*(z.x-p.x);
        v.y += l*(z.y-p.y);
        p.x += k*(z.x-p.x);
        p.y += k*(z.y-p.y);
        c -= l*b;
        a = k;
        b = l;
        return p;
    }

    int searchRadius() const {
        return cast(int)clamp(ceil(12+3*sigma), 16.0, 64.0);
    }
}

unittest {
    import std.exception : assertThrown;
    auto k = Kalman2D(Point(5,8), Point(2,-1));
    assert(k.predict() == Point(7,7));
    assert(k.searchRadius == 22);
    assert(abs(k.correct(Point(8,7)).x - (7+10.25/11.25)) < 1e-10);
    assert(k.searchRadius == 16);
    foreach(i; 0..20) k.predict();
    assert(k.searchRadius == 64);
    assertThrown(k.correct(Point(double.nan,1)));
}

struct TemplateMatch {
    Point position;
    double score, runnerUp;
    bool found;
}

private void validate(const Image image) {
    enforce(image.width && image.height && image.width <= int.max && image.height <= int.max,
            "Invalid tracking image");
}

/// Zero-mean normalized correlation of a square patch. Both centers are
/// rounded to pixels. Only complete patches are tested, including at borders.
TemplateMatch matchTemplate(const Image previous, const Image current,
                            Point anchor, Point center, int radius = 48, int half = 10,
                            double threshold = 0.8, double margin = 0.08) {
    enforce(anchor.valid && center.valid && radius >= 0 && half >= 1 &&
            threshold >= -1 && threshold <= 1 && margin >= 0 && margin <= 2,
            "Invalid template parameters");
    validate(previous);
    validate(current);
    const Image a = previous.channels == 1 ? previous : previous.gray();
    const Image b = current.channels == 1 ? current : current.gray();
    TemplateMatch result;
    bool fits(Point p, const Image image, int pad) {
        return p.x >= pad && p.y >= pad && p.x <= image.width-1.0-pad &&
               p.y <= image.height-1.0-pad;
    }
    auto refPoint = Point(round(anchor.x),round(anchor.y));
    if (!fits(refPoint,a,half)) return result;
    int ax = cast(int)refPoint.x, ay = cast(int)refPoint.y;
    double l = max(double(half),round(center.x)-radius);
    double r = min(b.width-1.0-half,round(center.x)+radius);
    double t = max(double(half),round(center.y)-radius);
    double d = min(b.height-1.0-half,round(center.y)+radius);
    if (l > r || t > d) return result;
    int left = cast(int)l, right = cast(int)r, top = cast(int)t, bottom = cast(int)d;
    size_t cols = right-left+1;
    double count = (2.0*half+1)^^2;
    double sum = 0, sq = 0;
    foreach (y; ay-half .. ay+half+1) foreach (x; ax-half .. ax+half+1) {
        double v = a.pixels[size_t(y)*a.width+x];
        sum += v;
        sq += v*v;
    }
    double variance = sq-sum*sum/count;
    if (variance < 16*count) return result;
    auto scores = new double[cols*(bottom-top+1)];
    double best = -2;
    foreach (y; top .. bottom+1) foreach (x; left .. right+1) {
        double s = 0, ss = 0, dot = 0;
        foreach (j; -half .. half+1) {
            size_t i0 = size_t(ay+j)*a.width+ax-half;
            size_t i1 = size_t(y+j)*b.width+x-half;
            foreach (i; 0 .. 2*half+1) {
                double v = b.pixels[i1+i];
                s += v;
                ss += v*v;
                dot += a.pixels[i0+i]*v;
            }
        }
        double q = ss-s*s/count;
        if (q <= 0) continue;
        double score = clamp((dot-sum*s/count)/sqrt(variance*q),-1.0,1.0);
        scores[(y-top)*cols+x-left] = score;
        if (score > best) {
            best = score;
            result.position = Point(x,y);
        }
    }
    if (best < -1) return result;
    result.score = best;
    double runner = -2;
    foreach (i, score; scores) {
        if (!isFinite(score)) continue;
        if (abs(left+i%cols-result.position.x) > half/2 ||
            abs(top+i/cols-result.position.y) > half/2)
            runner = max(runner, score);
    }
    if (runner >= -1) result.runnerUp = runner;
    result.found = best >= threshold && (runner < -1 || best-runner >= margin);
    return result;
}

unittest {
    auto a = Image(40,32), b = Image(40,32);
    foreach (y; 0..9) foreach (x; 0..9) {
        auto v = cast(ubyte)((31*x+7*y*y)%180);
        a.pixels[y*40+x] = v;
        b.pixels[(y+7)*40+x+12] = cast(ubyte)(v+35);
    }
    auto m = matchTemplate(a,b,Point(4,4),Point(12,10),6,4);
    assert(m.found && m.position == Point(16,11) && abs(m.score-1) < 1e-9);
    assert(!matchTemplate(a,b,Point(0,0),Point(4,4),1,4).found);
    assert(!matchTemplate(Image(40,32),b,Point(10,10),Point(10,10)).found);
    foreach (y; 7..16) b.pixels[y*40+26..y*40+35] = b.pixels[y*40+12..y*40+21];
    assert(!matchTemplate(a,b,Point(4,4),Point(23,11),8,4).found);
}

struct FlowResult {
    Point position;
    double roundTripError;
    bool found;
}

private Image[] pyramid(const Image input, int levels, int radius) {
    validate(input);
    Image[] images = [input.gray()];
    while (images.length <= levels) {
        auto last = images[$-1];
        auto w = (last.width+1)/2, h = (last.height+1)/2;
        if (min(w,h) < 2*radius+4) break;
        auto smooth = last.blur(1);
        auto small = Image(w,h);
        foreach (y; 0..h) foreach (x; 0..w)
            small.pixels[size_t(y)*w+x] = smooth.pixels[2*size_t(y)*last.width+2*x];
        images ~= small;
    }
    return images;
}

version(X86_64) version=KiriVectorLK;
version(KiriVectorLK) import core.simd : double2;
private struct Gradient {
    double x, y, value;
}

private bool follow(const Image[] src, const Image[] dst, Point start,
                    int radius, Gradient[] patch, double[] tile, out Point end) {
    Point delta;
    foreach_reverse (level; 0..src.length) {
        auto a = src[level], b = dst[level];
        double scale = 1L << level;
        Point p = Point(start.x/scale,start.y/scale);
        delta.x *= 2;
        delta.y *= 2;
        bool inside(Point u) {
            return u.x >= radius+1 && u.y >= radius+1 &&
                   u.x < a.width-2.0-radius && u.y < a.height-2.0-radius;
        }
        if (!inside(p)) {
            if (!level) return false;
            continue;
        }
        double xx = 0, xy = 0, yy = 0;
        size_t index;
        int pitch=radius*2+3;
        // The center and both centered differences share one interpolated tile.
        auto pixelsA=a.pixels;
        size_t strideA=a.width;
        size_t ux=cast(size_t)p.x,uy=cast(size_t)p.y;
        double sx=p.x-ux,sy=p.y-uy;
        foreach(j;0..pitch){
            size_t k=(uy-radius-1+j)*strideA+ux-radius-1;
            foreach(i;0..pitch){
                tile[j*pitch+i]=(1-sy)*((1-sx)*pixelsA[k]+sx*pixelsA[k+1])+
                    sy*((1-sx)*pixelsA[k+strideA]+sx*pixelsA[k+strideA+1]);
                k++;
            }
        }
        foreach (j; -radius .. radius+1) foreach (i; -radius .. radius+1) {
            int t=(j+radius+1)*pitch+i+radius+1;
            double gx=(tile[t+1]-tile[t-1])*0.5;
            double gy=(tile[t+pitch]-tile[t-pitch])*0.5;
            patch[index++]=Gradient(gx,gy,tile[t]);
            xx += gx*gx;
            xy += gx*gy;
            yy += gy*gy;
        }
        double det = xx*yy-xy*xy;
        if (det <= (xx+yy)*patch.length) {
            if (!level) return false;
            continue;
        }
        Point q = Point(p.x+delta.x,p.y+delta.y);
        bool converged;
        foreach (iter; 0..30) {
            if (!inside(q)) break;
            double bx = 0, by = 0;
            index = 0;
            // Fractional weights are constant over the whole patch.
            auto pixels=b.pixels;
            size_t stride=b.width;
            size_t x0=cast(size_t)q.x,y0=cast(size_t)q.y;
            double fx=q.x-x0,fy=q.y-y0;
            version(KiriVectorLK) double2 sums=0;
            foreach (j; -radius .. radius+1) {
                size_t k=(y0+j)*stride+x0-radius;
                foreach(i;0..2*radius+1){
                    auto g=patch[index++];
                    double diff=g.value-((1-fy)*((1-fx)*pixels[k]+fx*pixels[k+1])+
                                          fy*((1-fx)*pixels[k+stride]+fx*pixels[k+stride+1]));
                    version(KiriVectorLK){
                        double2 grad=void;
                        grad.array[0]=g.x; grad.array[1]=g.y;
                        sums+=grad*diff;
                    }else{
                        bx+=diff*g.x;
                        by+=diff*g.y;
                    }
                    k++;
                }
            }
            version(KiriVectorLK){ bx=sums.array[0]; by=sums.array[1]; }
            double dx = (yy*bx-xy*by)/det, dy = (xx*by-xy*bx)/det;
            q.x += dx;
            q.y += dy;
            if (dx*dx+dy*dy <= 0.0001) {
                converged = inside(q);
                break;
            }
        }
        if (converged) delta = Point(q.x-p.x,q.y-p.y);
        else if (!level) return false;
    }
    end = Point(start.x+delta.x,start.y+delta.y);
    return true;
}

/// Sparse pyramidal Lucas-Kanade flow with a forward/backward check.
/// Failed tracks retain their starting point. Error is NaN if either solve failed.
FlowResult[] opticalFlow(const Image previous, const Image current,
                         const(Point)[] points, int radius = 7, int levels = 2,
                         double maxError = 1) {
    enforce(previous.width == current.width && previous.height == current.height &&
            previous.width && previous.height, "Expected equal nonempty images");
    enforce(radius >= 1 && radius <= 127 && levels >= 0 && levels <= 30 &&
            isFinite(maxError) && maxError >= 0, "Invalid flow parameters");
    auto results = new FlowResult[points.length];
    if (!points.length) return results;
    auto a = pyramid(previous,levels,radius), b = pyramid(current,levels,radius);
    auto tile=new double[(2*radius+3)^^2];
    auto patch = new Gradient[(2*radius+1)^^2];
    foreach (i,p; points) {
        Point q, back;
        results[i].position = p;
        if (!p.valid || !follow(a,b,p,radius,patch,tile,q) ||
            !follow(b,a,q,radius,patch,tile,back)) continue;
        double error = hypot(back.x-p.x,back.y-p.y);
        results[i].roundTripError = error;
        if (error <= maxError) results[i] = FlowResult(q,error,true);
    }
    return results;
}

unittest {
    import std.exception : assertThrown;
    auto a = Image(160,128), b = Image(160,128);
    uint state = 71;
    foreach (ref pixel; a.pixels) {
        state = state*1664525+1013904223;
        pixel = cast(ubyte)(state >> 24);
    }
    a = a.blur(1.5);
    foreach (y; 4..128) foreach (x; 0..152)
        b.pixels[(y-4)*160+x+8] = a.pixels[y*160+x];
    Point[] points = [Point(80,64),Point(1,1),Point(96,76)];
    auto tracks = opticalFlow(a,b,points);
    foreach (i; [0,2]) {
        assert(tracks[i].found);
        assert(hypot(tracks[i].position.x-points[i].x-8,
                     tracks[i].position.y-points[i].y+4) < 0.1);
    }
    assert(!tracks[1].found && tracks[1].position == points[1]);
    auto blank = Image(160,128);
    assert(!opticalFlow(blank,blank,points)[0].found);
    assertThrown(opticalFlow(a,Image(2,2),points));
}

unittest {
    auto a = Image(96,96,3), b = Image(96,96,3);
    foreach (y; 0..96) foreach (x; 0..96) {
        auto k = (y*96+x)*3;
        a.pixels[k..k+3] = cast(ubyte)((x*x+3*y*y+x*y)%251);
    }
    a = a.blur(1.3);
    foreach (y; 0..96) foreach (x; 1..96) {
        auto k = (y*96+x)*3;
        b.pixels[k..k+3] = cast(ubyte)((a.pixels[k]+a.pixels[k-3]+1)/2);
    }
    auto p = Point(48,48);
    auto t = opticalFlow(a,b,[p])[0];
    assert(t.found && hypot(t.position.x-48.5,t.position.y-48) < 0.1);
    assert(matchTemplate(a,a,p,p,0).found);
    assert(!matchTemplate(a,b,p,Point(-300,-300)).found);
}
