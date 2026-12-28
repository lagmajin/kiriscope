module kiriscope.plane;

import kiriscope : Image;
import kiriscope.tracking : Point,opticalFlow;
import kiriscope.studiofx : PlanePoint,PlaneResult;
import std.algorithm : min,max,sort,swap;
import std.math : abs,isFinite,sqrt;
import std.exception : enforce;

private struct Corner {int x,y;double score;}
import kiriscope.compute : Context;
private bool insideQuad(int x,int y,const(PlanePoint)[] region){
    bool inside=false;
    foreach(i,p;region){
        auto q=region[(i+1)%4];
        if((p.y>y)!=(q.y>y) && x<(q.x-p.x)*(y-p.y)/(q.y-p.y)+p.x)inside=!inside;
    }
    return inside;
}
private Point[] detect(const Image gray,const(PlanePoint)[] region,Context gpu,const(ubyte)[] mask=null){
    auto p=gray.pixels;
    int w=gray.width,h=gray.height;
    auto score=new float[p.length];
    double peak=0;
    if(gpu !is null) gpu.planeScores(p,w,score);
    else foreach(y;2..h-2)foreach(x;2..w-2){
        int xx=0,xy=0,yy=0;
        foreach(j;-1..2)foreach(i;-1..2){
            int k=(y+j)*w+x+i;
            int u=p[k+1]-p[k-1],v=p[k+w]-p[k-w];
            xx+=u*u;xy+=u*v;yy+=v*v;
        }
        double d=xx-yy;
        double s=xx+yy-sqrt(d*d+4.0*xy*xy);
        score[y*w+x]=cast(float)s;
    }
    foreach(y;2..h-2)foreach(x;2..w-2){
        if((mask.length && !mask[y*w+x]) || (region.length && !insideQuad(x,y,region)))score[y*w+x]=0;
        peak=max(peak,score[y*w+x]);
    }
    Corner[] candidates;
    foreach(y;7..h-8)foreach(x;7..w-8){
        int k=y*w+x;
        double s=score[k];
        if(s<=peak*0.01)continue;
        bool best=true;
        foreach(j;-1..2)foreach(i;-1..2)
            if(score[k+j*w+i]>s)best=false;
        if(best)candidates~=Corner(x,y,s);
    }
    sort!"a.score>b.score"(candidates);
    Point[] selected;
    foreach(c;candidates){
        bool near=false;
        foreach(q;selected){
            double dx=q.x-c.x,dy=q.y-c.y;
            if(dx*dx+dy*dy<25){near=true;break;}
        }
        if(!near)selected~=Point(c.x,c.y);
        if(selected.length==240)break;
    }
    return selected;
}

private alias H=double[9];
private struct Pair {Point a,b;}
private Point project(ref const H m,Point p){
    double z=m[6]*p.x+m[7]*p.y+1;
    if(abs(z)<1e-10)return Point(double.nan,double.nan);
    return Point((m[0]*p.x+m[1]*p.y+m[2])/z,(m[3]*p.x+m[4]*p.y+m[5])/z);
}

// Solve the eight projective coefficients in normalized coordinates.
private bool solve(const(Pair)[] pairs,out H matrix){
    double[9][8] a=0;
    foreach(p;pairs){
        double x=p.a.x,y=p.a.y,u=p.b.x,v=p.b.y;
        double[9] r=[x,y,1.,0.,0.,0.,-u*x,-u*y,u];
        double[9] s=[0.,0.,0.,x,y,1.,-v*x,-v*y,v];
        foreach(i;0..8)foreach(j;0..9)a[i][j]+=r[i]*r[j]+s[i]*s[j];
    }
    foreach(i;0..8){
        int pivot=i;
        foreach(j;i+1..8)if(abs(a[j][i])>abs(a[pivot][i]))pivot=j;
        if(abs(a[pivot][i])<1e-11)return false;
        if(i!=pivot)swap(a[i],a[pivot]);
        foreach(j;i+1..8){
            double f=a[j][i]/a[i][i];
            foreach(k;i+1..9)a[j][k]-=f*a[i][k];
        }
    }
    foreach_reverse(i;0..8){
        double x=a[i][8];
        foreach(j;i+1..8)x-=a[i][j]*matrix[j];
        matrix[i]=x/a[i][i];
        if(!isFinite(matrix[i]))return false;
    }
    matrix[8]=1;
    return true;
}

private bool agrees(ref const H m,Pair p,double limit){
    auto q=project(m,p.a);
    double a=q.x-p.b.x,b=q.y-p.b.y;
    return a*a+b*b<=limit;
}

private PlaneResult robust(const(Pair)[] pairs,double scale,double tolerance,PlanePoint[4] corners){
    PlaneResult result;
    if(pairs.length<4)return result;
    double limit=(tolerance/scale)*(tolerance/scale);
    int best=0;
    H m;
    uint seed=1234567;
    foreach(trial;0..512){
        Pair[4] sample;
        size_t[4] indices;
        foreach(i;0..4){
            bool repeat;
            do{
                seed=seed*1664525+1013904223;
                indices[i]=(cast(ulong)seed*pairs.length)>>32;
                repeat=false;
                foreach(j;0..i)if(indices[j]==indices[i])repeat=true;
            }while(repeat);
            sample[i]=pairs[indices[i]];
        }
        H candidate;
        if(!solve(sample,candidate))continue;
        int n=0;
        foreach(p;pairs)if(agrees(candidate,p,limit))n++;
        if(n>best){best=n;m=candidate;}
        if(best==pairs.length || (trial>=24 && best>0.8*pairs.length))break;
    }
    if(best<4)return result;
    auto subset=new Pair[pairs.length];
    foreach(iter;0..3){
        int n=0;
        foreach(p;pairs)if(agrees(m,p,limit))subset[n++]=p;
        if(n<4||!solve(subset[0..n],m))return result;
    }
    foreach(p;pairs)if(agrees(m,p,limit))result.inliers++;
    result.confidence=cast(double)result.inliers/pairs.length;
    m[2]*=scale;m[5]*=scale;m[6]/=scale;m[7]/=scale;
    result.matrix=m;
    foreach(i,c;corners){
        auto p=project(m,Point(c.x,c.y));
        auto q=PlanePoint(cast(float)p.x,cast(float)p.y);
        if(!isFinite(q.x)||!isFinite(q.y))return PlaneResult.init;
        result.corners[i]=q;
    }
    result.valid=result.inliers>=4 && result.confidence>=0.15;
    return result;
}

/// Whole-frame tracking by default. A ROI uses the ordered input quad.
PlaneResult trackPlaneNative(const Image previous,const Image current,
        PlanePoint[4] corners,double tolerance=3,bool restrictToQuad=false,Context gpu=null){
    auto found=trackPlanes(previous,current,corners,1,tolerance,restrictToQuad,gpu);
    return found.length?found[0]:PlaneResult.init;
}

/// Extract independent consensus sets in descending discovery order.
/// All matrices project the same input corners. Order is not a persistent ID.
PlaneResult[] trackPlanes(const Image previous,const Image current,PlanePoint[4] corners,
        int limit=3,double tolerance=3,bool restrictToQuad=false,Context gpu=null,
        const(ubyte)[] previousMask=null,const(ubyte)[] currentMask=null){
    auto pixels=cast(size_t)previous.width*previous.height;
    enforce((!previousMask.length || previousMask.length==pixels) &&
            (!currentMask.length || currentMask.length==pixels));
    enforce(previous.width==current.width && previous.height==current.height &&
            cast(ulong)previous.width*previous.height<=int.max && limit>0 && limit<=16);
    if(previous.width<16||previous.height<16||!isFinite(tolerance)||tolerance<=0)return null;
    foreach(p;corners)if(!isFinite(p.x)||!isFinite(p.y))return null;
    auto a=previous.gray(),b=current.gray();
    auto points=detect(a,restrictToQuad?corners[]:null,gpu,previousMask);
    if(points.length<4)return null;
    auto flow=gpu is null ? opticalFlow(a,b,points,5,3,1.5) : gpu.pyramidFlow(a,b,points);
    double scale=max(a.width,a.height);
    Pair[] pairs;
    foreach(i,r;flow)if(r.found){
        auto p=points[i],q=r.position;
        if(currentMask.length && !currentMask[cast(size_t)(q.y+0.5)*a.width+cast(size_t)(q.x+0.5)])continue;
        pairs~=Pair(Point(p.x/scale,p.y/scale),Point(q.x/scale,q.y/scale));
    }
    PlaneResult[] result;
    while(result.length<limit && pairs.length>=4){
        auto r=robust(pairs,scale,tolerance,corners);
        if(!r.valid || (result.length && r.inliers<8))break;
        result~=r;
        if(result.length==limit)break;
        auto m=r.matrix;
        m[2]/=scale;m[5]/=scale;m[6]*=scale;m[7]*=scale;
        size_t n=0;
        foreach(p;pairs)if(!agrees(m,p,(tolerance/scale)^^2))pairs[n++]=p;
        if(n==pairs.length)break;
        pairs=pairs[0..n];
    }
    return result;
}

/// Keep the original keyframe immutable. A failed update never advances the state.
struct PlaneAnchor {
    private Image key,previous;
    private PlanePoint[4] origin,current;
    private int age;
    bool corrected,attempted;
    int nextInterval=8;
    /// Shorten the interval after a weak match, motion or a large correction.
    PlaneResult updateAdaptive(const Image next,double tolerance=2,double gate=8,Context gpu=null,int maxInterval=12){
        enforce(maxInterval>=2 && maxInterval<=240);
        nextInterval=min(nextInterval,maxInterval);
        auto last=current;
        auto r=update(next,nextInterval,tolerance,gate,gpu);
        double movement=0;
        foreach(i,p;r.corners)
            movement=max(movement,max(abs(p.x-last[i].x),abs(p.y-last[i].y)));
        if(!r.valid || r.confidence<0.65 || r.inliers<10 || movement>3 || (attempted&&!corrected))
            nextInterval=2;
        else if(movement>0.8 || r.confidence<0.85) nextInterval=5;
        else if(corrected || nextInterval<8) nextInterval=min(maxInterval,nextInterval+4);
        nextInterval=min(nextInterval,maxInterval);
        return r;
    }
    this(const Image first,PlanePoint[4] region){
        key=first.gray();previous=key;origin=current=region;
    }
    PlaneResult update(const Image next,int interval=8,double tolerance=2,double gate=8,Context gpu=null){
        enforce(key.width && interval>0 && gate>=0 && isFinite(gate));
        auto step=trackPlaneNative(previous,next,current,tolerance,true,gpu);
        corrected=false;
        attempted=++age>=interval || !step.valid;
        if(attempted){
            auto refit=trackPlaneNative(key,next,origin,tolerance,true,gpu);
            bool accept=refit.valid && refit.inliers>=8 && refit.confidence>=0.55;
            if(accept)foreach(i,p;refit.corners){
                auto q=step.valid?step.corners[i]:current[i];
                if((p.x-q.x)^^2+(p.y-q.y)^^2>gate*gate)accept=false;
            }
            if(accept){step=refit;age=0;corrected=true;}
        }
        if(step.valid){previous=next.gray();current=step.corners;}
        return step;
    }
}

unittest {
    PlanePoint[4] corners=[PlanePoint(0,0),PlanePoint(64,0),PlanePoint(64,64),PlanePoint(0,64)];
    auto a=Image(64,64);
    assert(!trackPlaneNative(a,a,corners).valid);
    Pair[] pairs;
    H m=[1.,0.1,0.03,0.02,1.,0.05,0.04,-0.02,1.];
    foreach(i;0..25){
        auto p=Point((i%5)/4.,(i/5)/4.);
        pairs~=Pair(p,i%5==0?Point(2,2):project(m,p));
    }
    auto r=robust(pairs,64,0.1,corners);
    assert(r.valid && r.inliers==20 && abs(r.corners[0].x-1.92)<1e-4);
}


/// Match a region-specific projection to whole-frame hypotheses of the same quad.
PlaneResult selectPlane(const(PlaneResult)[] models,PlaneResult region,double maxMeanDistance=double.infinity){
    PlaneResult best;
    if(!region.valid)return best;
    double distance=double.infinity;
    foreach(model;models){
        if(!model.valid)continue;
        double d=0;
        foreach(i,p;model.corners){
            auto q=region.corners[i];
            double dx=p.x-q.x,dy=p.y-q.y;
            d+=sqrt(dx*dx+dy*dy);
        }
        if(d<distance && d<=4*maxMeanDistance){best=model;distance=d;}
    }
    return best;
}

unittest {
    PlanePoint[4] quad=[PlanePoint(8,8),PlanePoint(84,8),PlanePoint(84,84),PlanePoint(8,84)];
    assert(insideQuad(42,35,quad) && !insideQuad(88,32,quad));
    auto a=Image(96,96);
    uint seed=7;
    foreach(ref c;a.pixels){seed=1664525*seed+1013904223;c=cast(ubyte)(seed>>24);}
    auto models=trackPlanes(a,a,quad);
    assert(models.length==1 && models[0].valid);
    auto r=trackPlaneNative(a,a,quad,2,true);
    assert(selectPlane(models,r,0.01).valid);
    assert(!selectPlane(models,PlaneResult.init).valid);
    auto anchor=PlaneAnchor(a,quad);
    auto blank=Image(96,96);
    assert(!anchor.update(blank,1).valid);
    assert(anchor.update(a,1).valid && anchor.corrected);
}



enum PlaneState { visible, hidden, tentative, recovered }
struct PlaneIdentity {
    int id;
    PlanePoint[4] corners;
    PlaneState state;
    double similarity=0;
    bool visible() const {return state==PlaneState.visible || state==PlaneState.recovered;}
}

/// Per-plane appearance keys. Use geometric matching when translation alone is inconclusive.
final class PlaneIdentities {
    private alias Quad=PlanePoint[4];
    bool allowProjective=true;
    /// Enable local motion support for deforming or partly out-of-frame regions.
    bool localSupport;
    bool refineSupport;
    /// Enable before the first update. Best for targets fixed to the scene.
    /// Uses a separate center-patch gate for camera motion proposals.
    bool bridgeGaps;
    bool fastMotion;
    bool normalizeExposure;
    bool localExposure;

    // Fit a global exposure ratio, then blend reliable low-frequency offsets.
    // Suppress local fitting when the key and current tile disagree structurally.
    private static void relight(ref Image im,const Image key){
        int w=im.width,h=im.height;
        enum pitch=48;
        int nx=1+(w+pitch-1)/pitch,ny=1+(h+pitch-1)/pitch;
        int[256] histA,histB;
        int n;
        for(size_t i=0;i<im.pixels.length;i+=17){
            histA[key.pixels[i]]++;histB[im.pixels[i]]++;n++;
        }
        int quantile(ref int[256] hist,int pct){
            int count;
            foreach(i,v;hist)if((count+=v)*100L>=long(n)*pct)return cast(int)i;
            return 255;
        }
        int a=quantile(histA,85)-quantile(histA,15);
        int b=quantile(histB,85)-quantile(histB,15);
        double gain=b>24?max(0.65,min(1.55,double(a)/b)):1;
        if(abs(gain-1)<0.06)gain=1;
        double bias=quantile(histA,50)-gain*quantile(histB,50);
        if(abs(bias)>80){compensate(im,key);return;}
        auto offsets=new double[nx*ny];
        foreach(gy;0..ny)foreach(gx;0..nx){
            int cx=min(w-1,gx*pitch),cy=min(h-1,gy*pitch);
            int[511] bins;
            int count=0;
            for(int y=max(0,cy-32);y<min(h,cy+32);y+=4)
                for(int x=max(0,cx-32);x<min(w,cx+32);x+=4){
                    int i=y*w+x,v=im.pixels[i];
                    if(v<4||v>251)continue;
                    int d=key.pixels[i]-cast(int)(gain*v+bias);
                    bins[255+max(-255,min(255,d))]++;count++;
                }
            int mid=0,total=0;
            while(mid<510 && total+bins[mid]<=count/2)total+=bins[mid++];
            int agree=0;
            foreach(i;max(0,mid-12)..min(511,mid+13))agree+=bins[i];
            double shift=bias;
            if(count>=12 && agree*5>=count*3 && abs(mid-255)<=64)shift+=mid-255;
            offsets[gy*nx+gx]=abs(shift)<4?0:shift;
        }
        foreach(y;0..h){
            double fy=double(y%pitch)/pitch;
            foreach(x;0..w){
                int k=y/pitch*nx+x/pitch,i=y*w+x;
                double fx=double(x%pitch)/pitch;
                double s=(1-fy)*((1-fx)*offsets[k]+fx*offsets[k+1])+
                         fy*((1-fx)*offsets[k+nx]+fx*offsets[k+nx+1]);
                im.pixels[i]=cast(ubyte)max(0,min(255,cast(int)(gain*im.pixels[i]+s+0.5)));
            }
        }
    }
    private static void compensate(ref Image im,const Image key){
        // Estimate a global offset from distributed samples. Ignore localized changes.
        int[511] hist;
        int count;
        foreach(size_t i;0..(im.pixels.length+30)/31){
            int k=cast(int)(31*i);
            hist[255+int(im.pixels[k])-key.pixels[k]]++;
            count++;
        }
        int mid=0,n=0;
        while(mid<510 && n+hist[mid]<=(count-1)/2)n+=hist[mid++];
        int offset=mid-255,agree=0;
        if(abs(offset)<6 || abs(offset)>96)return;
        foreach(i;mid-16..mid+17)agree+=hist[i];
        if(agree*2<count)return;
        foreach(ref p;im.pixels)p=cast(ubyte)max(0,min(255,int(p)-offset));
    }
    bool rescueMotion;
    bool rejectLookalikes;

    // Normalized descriptors can remain similar when an occluder changes the DC level.
    private static bool changedCenter(ref Entry e,const Image im,const ref Quad q){
        Point a,b;
        foreach(i,p;e.initial){
            a.x+=p.x/4;a.y+=p.y/4;b.x+=q[i].x/4;b.y+=q[i].y/4;
        }
        double delta=0;
        foreach(y;-2..3)foreach(x;-2..3){
            double u=pixel(e.templateImage,PlanePoint(cast(float)a.x+x,cast(float)a.y+y));
            double v=pixel(im,PlanePoint(cast(float)b.x+x,cast(float)b.y+y));
            if(u<0||v<0)return true;
            delta+=v-u;
        }
        return abs(delta)>25*28;
    }

    private static bool rescue(ref Entry e,const Image im,out Quad q,out double quality){
        Point center;
        foreach(p;e.last.corners){center.x+=p.x/4;center.y+=p.y/4;}
        Feature last,now;
        if(!describe(e.anchor.previous,center,1,0,last))return false;
        double best=-1,second=-1;
        int dx,dy;
        double[1089] scores;
        foreach(y;-16..17)foreach(x;-16..17){
            auto k=(y+16)*33+x+16;
            scores[k]=-1;
            if(!describe(im,Point(center.x+x,center.y+y),1,0,now))continue;
            double s=0;
            foreach(j;0..49)s+=last.values[j]*now.values[j];
            scores[k]=s;
            if(s>best){best=s;dx=x;dy=y;}
        }
        foreach(y;-16..17)foreach(x;-16..17)
            if(abs(x-dx)+abs(y-dy)>4)second=max(second,scores[(y+16)*33+x+16]);
        if(best<0.76 || best-second<0.05)return false;
        q=shift(e.last.corners,dx,dy);
        quality=best;
        return centerMatch(e,im,q)>0.20;
    }
    private Image motionFrame;
    private static double centerMatch(ref Entry e,const Image im,const ref Quad q){
        Point a,b;
        foreach(j,p;e.initial){
            a.x+=p.x/4;a.y+=p.y/4;b.x+=q[j].x/4;b.y+=q[j].y/4;
        }
        Feature key,cur;
        if(!describe(e.templateImage,a,1,0,key)||!describe(im,b,1,0,cur))return -1;
        double v=0;
        foreach(j;0..49)v+=key.values[j]*cur.values[j];
        return v;
    }
    bool verifyRecovery;

    // Independent samples between the 8x8 search sites. Never update the key on a miss.
    private static bool verify(ref Entry e,const Image im,const ref Quad q){
        double a=0,b=0,aa=0,bb=0,ab=0;
        static PlanePoint site(const ref Quad corners,float u,float v){
            return PlanePoint((1-v)*((1-u)*corners[0].x+u*corners[1].x)+v*((1-u)*corners[3].x+u*corners[2].x),
                              (1-v)*((1-u)*corners[0].y+u*corners[1].y)+v*((1-u)*corners[3].y+u*corners[2].y));
        }
        foreach(y;1..14)foreach(x;1..14){
            double p=pixel(e.templateImage,site(e.initial,x/14.0f,y/14.0f));
            double r=pixel(im,site(q,x/14.0f,y/14.0f));
            if(p<0||r<0)return false;
            a+=p;b+=r;aa+=p*p;bb+=r*r;ab+=p*r;
        }
        aa-=a*a/169;bb-=b*b/169;
        return aa>169 && bb>169 && ab-a*b/169>=0.70*sqrt(aa*bb);
    }
    // Search around the motion estimate, retaining both short and long term evidence.
    private static bool refine(ref Entry e,const Image im,ref Quad q,out double quality){
        Point start,prev,pred;
        foreach(i,p;e.initial){
            start.x+=p.x/4;start.y+=p.y/4;
            prev.x+=e.last.corners[i].x/4;prev.y+=e.last.corners[i].y/4;
            pred.x+=q[i].x/4;pred.y+=q[i].y/4;
        }
        Feature key,last,cur;
        if(!describe(e.templateImage,start,1,0,key)||!describe(e.anchor.previous,prev,1,0,last))return false;
        double best=-1,second=-1;
        int bx,by;
        double[289] scores;
        foreach(y;-8..9)foreach(x;-8..9){
            auto idx=(y+8)*17+x+8;
            scores[idx]=-1;
            if(!describe(im,Point(pred.x+x,pred.y+y),1,0,cur))continue;
            double a=0,b=0;
            foreach(k;0..49){a+=key.values[k]*cur.values[k];b+=last.values[k]*cur.values[k];}
            if(a<0.38||b<0.64)continue;
            auto score=0.38*a+0.62*b-0.001*(x*x+y*y);
            scores[idx]=score;
            if(score>best){best=score;bx=x;by=y;}
        }
        foreach(y;-8..9)foreach(x;-8..9)
            if(abs(x-bx)+abs(y-by)>4)second=max(second,scores[(y+8)*17+x+8]);
        if(best<0.66||best-second<0.035)return false;
        foreach(ref p;q){p.x+=bx;p.y+=by;}
        quality=best;
        return true;
    }
    private static bool support(ref Entry e,const Image im,Context gpu,out Quad q,out double quality){
        auto old=e.last.corners;
        Point center;
        foreach(p;old){center.x+=p.x/4;center.y+=p.y/4;}
        if(center.x<7||center.x>=im.width-7||center.y<7||center.y>=im.height-7)return false;
        Point[] seeds=[center];
        foreach(y;-1..2)foreach(x;-1..2)if(x||y){
            auto p=Point(center.x+5*x,center.y+5*y);
            if(p.x>=6&&p.y>=6&&p.x<im.width-7&&p.y<im.height-7)seeds~=p;
        }
        auto prev=e.anchor.previous;
        auto flow=gpu is null?opticalFlow(prev,im,seeds,5,3,1.5):gpu.pyramidFlow(prev,im,seeds);
        double[] xs,ys;
        foreach(i,r;flow)if(r.found){
            xs~=r.position.x-seeds[i].x;ys~=r.position.y-seeds[i].y;
        }
        if(xs.length<3)return false;
        sort(xs);sort(ys);
        double dx=xs[$/2],dy=ys[$/2];
        if(flow[0].found && abs(flow[0].position.x-center.x-dx)+abs(flow[0].position.y-center.y-dy)<3){
            dx=flow[0].position.x-center.x;
            dy=flow[0].position.y-center.y;
        }
        double a=0,b=0,aa=0,bb=0,ab=0;
        foreach(y;-5..6)foreach(x;-5..6){
            auto u=pixel(prev,PlanePoint(cast(float)(center.x+x),cast(float)(center.y+y)));
            auto v=pixel(im,PlanePoint(cast(float)(center.x+x+dx),cast(float)(center.y+y+dy)));
            if(u<0||v<0)return false;
            a+=u;b+=v;aa+=u*u;bb+=v*v;ab+=u*v;
        }
        aa-=a*a/121;bb-=b*b/121;
        if(aa<484||bb<484)return false;
        quality=(ab-a*b/121)/sqrt(aa*bb);
        if(quality<0.70)return false;
        // Guard against gradual template drift, including false matches on occluders.
        Point initialCenter;
        foreach(p;e.initial){initialCenter.x+=p.x/4;initialCenter.y+=p.y/4;}
        Feature key,now;
        if(!describe(e.templateImage,initialCenter,1,0,key) ||
           !describe(im,Point(center.x+dx,center.y+dy),1,0,now))return false;
        double corr=0;
        foreach(k;0..49)corr+=key.values[k]*now.values[k];
        if(corr<0.42)return false;
        q=old;
        foreach(ref p;q){p.x+=dx;p.y+=dy;}
        return true;
    }
    private struct Feature {
        Point center;
        float[49] values;
    }
    private static bool describe(const Image im,Point center,double c,double s,out Feature result){
        double sum=0,sq=0;
        result.center=center;
        foreach(i;0..49){
            double x=(i%7-3)*2.0,y=(i/7-3)*2.0;
            auto p=PlanePoint(cast(float)(center.x+c*x-s*y),cast(float)(center.y+s*x+c*y));
            auto v=pixel(im,p);
            if(v<0)return false;
            result.values[i]=cast(float)v;
            sum+=v;sq+=v*v;
        }
        double norm=sq-sum*sum/49;
        if(norm<49*9)return false;
        double inv=1/sqrt(norm);
        foreach(ref v;result.values)v=cast(float)((v-sum/49)*inv);
        return true;
    }
    private static double projectiveSearch(ref Entry e,const Image im,ref Quad proposal,Context gpu){
        import std.math : cos,sin,PI;
        Feature[] target;
        foreach(p;detect(im,null,null)){
            Feature t;
            if(describe(im,p,1,0,t))target~=t;
        }
        if(target.length<8 || e.features.length<8)return -1;
        auto best=new float[e.features.length],runner=best.dup;
        best[]=-1;runner[]=-1;
        auto match=new int[best.length];
        match[]=-1;
        if(gpu !is null){
            if(!e.variants.length){
                e.variants=new float[e.features.length*735];
                e.variants[]=0;
                size_t pose=0;
                foreach(angle;[-24,-12,0,12,24])foreach(size;[0.82,1.0,1.2]){
                    double c=cos(angle*PI/180)/size,s= -sin(angle*PI/180)/size;
                    foreach(i,p;e.features){
                        Feature f;
                        auto k=(i*15+pose)*49;
                        if(describe(e.templateImage,p,c,s,f))e.variants[k..k+49]=f.values[];
                    }
                    pose++;
                }
            }
            float[] flat=new float[target.length*49];
            foreach(j,ref t;target)flat[j*49..j*49+49]=t.values[];
            auto scores=gpu.recoveryMatches(e.variants,flat);
            foreach(i;0..best.length)foreach(j;0..target.length){
                float d=scores[i*target.length+j];
                if(d>best[i]){runner[i]=best[i];best[i]=d;match[i]=cast(int)j;}
                else if(d>runner[i])runner[i]=d;
            }
        }else foreach(angle;[-24,-12,0,12,24])foreach(size;[0.82,1.0,1.2]){
            double c=cos(angle*PI/180)/size,s= -sin(angle*PI/180)/size;
            foreach(i,p;e.features){
                Feature f;
                if(!describe(e.templateImage,p,c,s,f))continue;
                foreach(j,ref t;target){
                    float d=0;
                    foreach(k;0..49)d+=f.values[k]*t.values[k];
                    if(d>best[i]){
                        if(match[i]!=j)runner[i]=best[i];
                        best[i]=d;match[i]=cast(int)j;
                    }else if(match[i]!=j&&d>runner[i])runner[i]=d;
                }
            }
        }
        double scale=max(im.width,im.height);
        Pair[] pairs;
        foreach(i,p;e.features){
            if(best[i]<0.78 || best[i]-runner[i]<0.025)continue;
            bool duplicate=false;
            foreach(j,v;match)if(v==match[i] && (best[j]>best[i] || (best[j]==best[i]&&j<i)))duplicate=true;
            if(duplicate)continue;
            auto q=target[match[i]].center;
            pairs~=Pair(Point(p.x/scale,p.y/scale),Point(q.x/scale,q.y/scale));
        }
        if(pairs.length<8)return -1;
        auto r=robust(pairs,scale,2.5,e.initial);
        if(!r.valid || r.inliers<8 || r.confidence<0.35)return -1;
        // Rectify into keyframe coordinates before subpixel refinement.
        auto aligned=Image(im.width,im.height);
        foreach(y;0..im.height)foreach(x;0..im.width){
            auto q=project(r.matrix,Point(x,y));
            double v=pixel(im,PlanePoint(cast(float)q.x,cast(float)q.y));
            aligned.pixels[y*im.width+x]=v<0?0:cast(ubyte)(v+0.5);
        }
        auto fine=trackPlaneNative(e.templateImage,aligned,e.initial,1.5,true);
        Quad q=r.corners;
        if(fine.valid && fine.inliers>=8)foreach(i,p;fine.corners){
            auto v=project(r.matrix,Point(p.x,p.y));
            q[i]=PlanePoint(cast(float)v.x,cast(float)v.y);
        }
        foreach(i,p;q){
            auto a=e.initial[i],b=e.initial[(i+1)%4],t=q[(i+1)%4];
            double old=(a.x-b.x)^^2+(a.y-b.y)^^2,now=(p.x-t.x)^^2+(p.y-t.y)^^2;
            if(!(now>=old*0.36 && now<=old*2.56))return -1;
        }
        auto quality=score(e,im,q);
        if(quality>=0.84)proposal=q;
        return quality;
    }
    private struct Entry {
        PlaneIdentity last;
        PlaneAnchor anchor;
        Quad initial,pending,motion;
        uint age;
        bool uncertainStart;
        Image templateImage;
        Point[] features;
        float[] variants;
        double[64] pattern;
        double energy=0;
    }
    private Entry[] entries;
    private uint width,height;
    private static PlanePoint samplePoint(const ref Quad q,int i){
        float u=(i%8+0.5f)/8,v=(i/8+0.5f)/8;
        return PlanePoint((1-v)*((1-u)*q[0].x+u*q[1].x)+v*((1-u)*q[3].x+u*q[2].x),
                          (1-v)*((1-u)*q[0].y+u*q[1].y)+v*((1-u)*q[3].y+u*q[2].y));
    }
    private static double pixel(const Image im,PlanePoint p){
        if(!(p.x>=0 && p.y>=0 && p.x<im.width-1 && p.y<im.height-1))return -1;
        uint x=cast(uint)p.x,y=cast(uint)p.y;
        size_t k=cast(size_t)y*im.width+x;
        double u=p.x-x,v=p.y-y;
        auto a=im.pixels;
        return (1-v)*((1-u)*a[k]+u*a[k+1])+v*((1-u)*a[k+im.width]+u*a[k+im.width+1]);
    }
    private static double score(ref Entry e,const Image im,const ref Quad q){
        double dot=0,sum=0,sq=0;
        foreach(i;0..64){
            auto v=pixel(im,samplePoint(q,i));
            if(v<0)return -1;
            dot+=v*e.pattern[i];sum+=v;sq+=v*v;
        }
        double var=sq-sum*sum/64;
        return var<64?-1:dot/sqrt(var*e.energy);
    }
    private static Quad shift(Quad q,int dx,int dy){
        foreach(ref p;q){p.x+=dx;p.y+=dy;}
        return q;
    }
    private static double distance(const ref Quad a,const ref Quad b){
        double d=0;
        foreach(i,p;a)d+=abs(p.x-b[i].x)+abs(p.y-b[i].y);
        return d/4;
    }
    private static double search(ref Entry e,const Image im,out Quad candidate,Context gpu){
        // Integer translations preserve all lattice offsets. Use the original
        // template, never a patch seen while hidden.
        import std.math : floor,ceil;
        float left=e.initial[0].x,right=left,top=e.initial[0].y,bottom=top;
        foreach(p;e.initial){
            left=min(left,p.x);right=max(right,p.x);top=min(top,p.y);bottom=max(bottom,p.y);
        }
        int x0=cast(int)ceil(-left),x1=cast(int)floor(im.width-1-right);
        int y0=cast(int)ceil(-top),y1=cast(int)floor(im.height-1-bottom);
        double best=-1,second=-1;
        int bx=0,by=0;
        float[] grid;
        if(gpu !is null && x1>=x0 && y1>=y0){
            float[192] samples;
            foreach(i;0..64){
                auto p=samplePoint(e.initial,i);
                samples[3*i]=p.x+x0;samples[3*i+1]=p.y+y0;
                samples[3*i+2]=cast(float)(e.pattern[i]/sqrt(e.energy));
            }
            grid=gpu.recoveryGrid(im,samples,(x1-x0)/2+1,(y1-y0)/2+1);
        }
        size_t gi;
        for(int y=y0;y<=y1;y+=2)for(int x=x0;x<=x1;x+=2){
            auto q=shift(e.initial,x,y);
            double s=grid.length?grid[gi++]:score(e,im,q);
            if(s>best){
                if(abs(x-bx)+abs(y-by)>8)second=best;
                best=s;bx=x;by=y;
            }else if(abs(x-bx)+abs(y-by)>8)second=max(second,s);
        }
        candidate=shift(e.initial,bx,by);
        foreach(y;by-1..by+2)foreach(x;bx-1..bx+2){
            if(x<x0||x>x1||y<y0||y>y1)continue;
            auto q=shift(e.initial,x,y);
            double s=score(e,im,q);
            if(s>best){best=s;candidate=q;}
        }
        return best-second>=0.06?best:-1;
    }
    void add(int id,const Image first,Quad quad){
        enforce(!entries.length || (first.width==width && first.height==height));
        foreach(e;entries)enforce(e.last.id!=id,"Duplicate plane ID");
        auto im=first.gray();
        foreach(p;quad)enforce(p.x>=0&&p.x<=im.width-1&&p.y>=0&&p.y<=im.height-1);
        Entry e;
        e.last=PlaneIdentity(id,quad,PlaneState.visible,1);
        e.initial=quad;e.motion=quad;
        e.templateImage=im;
        e.features=detect(im,quad[],null);
        if(e.features.length>96)e.features=e.features[0..96];
        e.anchor=PlaneAnchor(im,quad);
        double mean=0;
        foreach(i;0..64){
            auto v=pixel(im,samplePoint(quad,i));
            enforce(v>=0);e.pattern[i]=v;mean+=v/64;
        }
        foreach(ref v;e.pattern){v-=mean;e.energy+=v*v;}
        enforce(e.energy>=64,"Insufficient plane texture");
        entries~=e;width=first.width;height=first.height;
    }
    PlaneIdentity[] update(const Image frame,Context gpu=null){
        enforce(entries.length && frame.width==width && frame.height==height);
        auto im=frame.gray();
        if(localExposure)relight(im,entries[0].templateImage);
        else if(normalizeExposure)compensate(im,entries[0].templateImage);
        auto result=new PlaneIdentity[entries.length];
        PlaneResult camera;
        if(bridgeGaps){
            auto prior=motionFrame.width?motionFrame:entries[0].templateImage;
            camera=trackPlaneNative(prior,im,entries[0].initial,2,false,gpu);
            motionFrame=im;
        }
        auto proposals=new Quad[entries.length];
        auto trials=new PlaneAnchor[entries.length];
        foreach(i,ref e;entries){
            auto r=e.last;
            r.state=PlaneState.hidden;r.similarity=-1;
            trials[i]=e.anchor;
            if(bridgeGaps && camera.valid && camera.inliers>=10){
                auto next=e.motion;
                bool good=true;
                foreach(ref p;next){
                    auto u=project(camera.matrix,Point(p.x,p.y));
                    if(!(abs(p.x-u.x)<32 && abs(p.y-u.y)<32)){good=false;break;}
                    p=PlanePoint(cast(float)u.x,cast(float)u.y);
                }
                if(good)e.motion=next;
            }
            if(e.last.visible){
                PlaneResult step;
                if(!fastMotion || !localSupport || e.age%4==0)
                    step=trials[i].updateAdaptive(im,2,8,gpu);
                if(step.valid && step.inliers>=5){
                    r.similarity=score(e,im,step.corners);
                    if(r.similarity>=0.72){
                        proposals[i]=step.corners;r.state=PlaneState.visible;
                    }
                }
                if(localSupport){
                    Quad local;
                    double quality;
                    bool ok=support(e,im,gpu,local,quality);
                    if(refineSupport){
                        if(!ok)local=e.last.corners;
                        ok=refine(e,im,local,quality);
                    }
                    if(!ok && rescueMotion && r.state!=PlaneState.visible)
                        ok=rescue(e,im,local,quality);
                    if(!ok && fastMotion && !step.valid && e.age%4!=0){
                        step=trials[i].updateAdaptive(im,2,8,gpu);
                        if(step.valid && step.inliers>=5 && score(e,im,step.corners)>=0.72){
                            proposals[i]=step.corners;
                            r.similarity=score(e,im,step.corners);r.state=PlaneState.visible;
                        }
                    }
                    if(ok){
                        proposals[i]=local;
                        if(r.state==PlaneState.visible){
                            foreach(j,ref p;proposals[i]){
                                p.x+=0.2f*(step.corners[j].x-p.x);p.y+=0.2f*(step.corners[j].y-p.y);
                            }
                        }
                        trials[i].previous=im;trials[i].current=proposals[i];
                        r.similarity=quality;r.state=PlaneState.visible;
                    }
                }
            }else{
                auto nearby=e.motion;
                double evidence=bridgeGaps?centerMatch(e,im,nearby):-1;
                if(fastMotion && bridgeGaps && evidence<0.64){
                    double peak=evidence;
                    foreach(y;-4..5)foreach(x;-4..5){
                        auto q=shift(e.motion,x,y);
                        double v=centerMatch(e,im,q);
                        if(v>peak && v>=0.77){nearby=q;peak=v;}
                    }
                    evidence=peak;
                }
                if(bridgeGaps && evidence>=0.64){
                    proposals[i]=nearby;
                    r.similarity=evidence;
                    r.state=e.last.state==PlaneState.tentative && distance(e.pending,nearby)<=12
                        ?PlaneState.recovered:PlaneState.tentative;
                    result[i]=r;
                    continue;
                }
                if(fastMotion && e.last.state==PlaneState.hidden && e.age%3!=0){
                    result[i]=r;continue;
                }
                r.similarity=search(e,im,proposals[i],gpu);
                if(allowProjective && r.similarity<0.98){
                    Quad alternative;
                    double geometric=projectiveSearch(e,im,alternative,gpu);
                    if(geometric>=0.84 && geometric>r.similarity){
                        proposals[i]=alternative;
                        r.similarity=geometric;
                    }
                }
                if(r.similarity>=0.84 && (!verifyRecovery || verify(e,im,proposals[i]))){
                    r.state=e.last.state==PlaneState.tentative && distance(e.pending,proposals[i])<=12
                        ?PlaneState.recovered:PlaneState.tentative;
                }
            }

            result[i]=r;
        }
        // A visible plane has priority over an overlapping re-entry proposal.
        foreach(i,ref r;result)if(r.state!=PlaneState.hidden){
            foreach(j;0..i){
                auto s=result[j];
                if(s.state==PlaneState.hidden || distance(proposals[i],proposals[j])>=8)continue;
                if((r.state==PlaneState.visible && s.state!=PlaneState.visible) ||
                   ((r.state==PlaneState.visible)==(s.state==PlaneState.visible) && r.similarity>s.similarity))
                    result[j].state=PlaneState.hidden;
                else {r.state=PlaneState.hidden;break;}
            }
        }
        foreach(i,ref r;result){
            auto e=&entries[i];
            if(r.visible){
                r.corners=proposals[i];
                e.anchor=r.state==PlaneState.recovered?PlaneAnchor(im,r.corners):trials[i];
            }else if(r.state==PlaneState.tentative)e.pending=proposals[i];
            e.last=r;
            if(rejectLookalikes && r.visible && changedCenter(*e,im,r.corners))
                r.state=PlaneState.tentative;
            // Publish only after a weak initialization has survived a short window.
            // Keep following the internal hypothesis while holding the public ID.
            if(bridgeGaps){
                if(e.age==0)e.uncertainStart=r.similarity<0.82;
                if(e.uncertainStart && e.age<8 && r.state==PlaneState.visible)
                    r.state=PlaneState.tentative;
            }
            e.age++;
        }
        return result;
    }
}


unittest {
    import std.exception : assertThrown;
    PlanePoint[4] q=[PlanePoint(8,8),PlanePoint(72,8),PlanePoint(72,72),PlanePoint(8,72)];
    auto pattern=Image(88,88),blank=Image(88,88);
    uint seed=4;
    foreach(ref value;pattern.pixels){seed=seed*1664525+1013904223;value=cast(ubyte)(seed>>24);}
    auto ids=new PlaneIdentities;
    assertThrown(ids.add(7,blank,q));
    ids.add(7,pattern,q);
    assertThrown(ids.add(7,pattern,q));
    ids.verifyRecovery=true;
    assert(ids.update(blank)[0].state==PlaneState.hidden);
    auto decoy=Image(88,88);
    foreach(y;0..8)foreach(x;0..8){
        int k=(12+y*8)*88+12+x*8;
        decoy.pixels[k]=pattern.pixels[k];
    }
    assert(ids.update(decoy)[0].state==PlaneState.hidden);
    assert(ids.update(pattern)[0].state==PlaneState.tentative);
    assert(!ids.update(blank)[0].visible);
    assert(ids.update(pattern)[0].state==PlaneState.tentative);
    auto r=ids.update(pattern)[0];
    assert(r.id==7 && r.state==PlaneState.recovered);
    auto anchor=PlaneAnchor(pattern,q);
    assertThrown(anchor.updateAdaptive(pattern,2,8,null,1));
    foreach(i;0..8)assert(anchor.updateAdaptive(pattern).valid);
    assert(anchor.attempted && anchor.corrected && anchor.nextInterval==12);
    assert(!anchor.updateAdaptive(blank).valid && anchor.nextInterval==2);
}





/// Masks are 8-bit label selections: nonzero means foreground. The returned
/// coverage is bilinearly warped, optionally clipped to a fresh segmentation.
struct SegmentedPlane {
    PlaneResult plane;
    ubyte[] coverage;
}
SegmentedPlane trackSegmentedPlane(const Image previous,const Image current,
        PlanePoint[4] corners,const(ubyte)[] mask,const(ubyte)[] observed=null,
        double tolerance=2,Context gpu=null){
    enforce(mask.length && mask.length==cast(size_t)previous.width*previous.height);
    auto models=trackPlanes(previous,current,corners,1,tolerance,false,gpu,mask,observed);
    if(!models.length)return SegmentedPlane.init;
    auto m=models[0].matrix;
    // Adjugate suffices for homogeneous coordinates.
    double[9] inv=[m[4]-m[5]*m[7],m[2]*m[7]-m[1],m[1]*m[5]-m[2]*m[4],
                   m[5]*m[6]-m[3],m[0]-m[2]*m[6],m[2]*m[3]-m[0]*m[5],
                   m[3]*m[7]-m[4]*m[6],m[1]*m[6]-m[0]*m[7],m[0]*m[4]-m[1]*m[3]];
    if(abs(m[0]*inv[0]+m[1]*inv[3]+m[2]*inv[6])<1e-10)return SegmentedPlane.init;
    auto output=new ubyte[mask.length];
    int w=previous.width,h=previous.height;
    foreach(y;0..h)foreach(x;0..w){
        if(observed.length && !observed[y*w+x])continue;
        double z=inv[6]*x+inv[7]*y+inv[8];
        if(abs(z)<1e-10)continue;
        double u=(inv[0]*x+inv[1]*y+inv[2])/z,v=(inv[3]*x+inv[4]*y+inv[5])/z;
        if(!(u>=0 && v>=0 && u<=w-1 && v<=h-1))continue;
        int i=cast(int)u,j=cast(int)v,l=j*w+i,b=min(j+1,h-1)*w+i,r=i<w-1?1:0;
        u-=i;v-=j;
        output[y*w+x]=cast(ubyte)(0.5+(1-v)*((1-u)*mask[l]+u*mask[l+r])+
                                          v*((1-u)*mask[b]+u*mask[b+r]));
    }
    return SegmentedPlane(models[0],output);
}

unittest {
    import std.exception : assertThrown;
    auto im=Image(64,64);
    PlanePoint[4] corners;
    assertThrown(trackSegmentedPlane(im,im,corners,[cast(ubyte)1]));
    auto mask=new ubyte[64*64];
    assert(!trackSegmentedPlane(im,im,corners,mask).plane.valid);
    uint seed=3;
    foreach(ref p;im.pixels){seed=seed*1664525+1013904223;p=cast(ubyte)(seed>>24);}
    foreach(i;12..52)mask[i*64+12..i*64+52]=255;
    auto r=trackSegmentedPlane(im,im,corners,mask,mask);
    assert(r.plane.valid && r.coverage==mask);
}

/// Sequential binary masks from SAM video output or a frame-indexed provider.
/// A missing observation breaks the pair. No stale mask crosses a gap.
final class MaskPlaneStream {
    alias Provider=const(ubyte)[] delegate(size_t);
    private Provider provider;
    /// Reject implausible one-frame extrapolation off a small visible patch.
    bool checkGeometry=true;
    /// Derive the tracked quad from the preceding mask instead of extrapolating to frame corners.
    bool useMaskBounds;
    private static bool plausible(const(PlanePoint)[4] src,const(PlanePoint)[4] dst){
        foreach(i,p;src){
            auto q=src[(i+1)%4],a=dst[i],b=dst[(i+1)%4];
            double len=(p.x-q.x)^^2+(p.y-q.y)^^2;
            double next=(a.x-b.x)^^2+(a.y-b.y)^^2;
            if(len>0 && !(next>=len*0.49 && next<=len*1.96))return false;
        }
        return true;
    }
    private ubyte[] previous;
    private size_t index;
    private uint width,height;
    this(Provider source){enforce(source !is null);provider=source;}
    void reset(){previous=null;index=0;width=height=0;}
    SegmentedPlane next(const Image before,const Image current,PlanePoint[4] corners,Context gpu=null){
        enforce(before.width==current.width && before.height==current.height);
        if(!index){width=current.width;height=current.height;}
        enforce(width==current.width && height==current.height);
        ubyte[] fetch(size_t i){
            auto src=provider(i);
            if(!src.length)return null;
            enforce(src.length==cast(size_t)width*height);
            auto mask=new ubyte[src.length];
            bool any;
            foreach(j,v;src)if(v){mask[j]=255;any=true;}
            return any?mask:null;
        }
        if(!index)previous=fetch(0);
        auto observed=fetch(index+1);
        if(useMaskBounds && previous.length){
            uint l=width,r=0,t=height,b=0;
            foreach(i,value;previous)if(value){
                uint x=cast(uint)i%width,y=cast(uint)i/width;
                l=min(l,x);r=max(r,x);t=min(t,y);b=max(b,y);
            }
            corners=[PlanePoint(l,t),PlanePoint(r,t),PlanePoint(r,b),PlanePoint(l,b)];
        }
        SegmentedPlane r;
        if(previous.length && observed.length)
            r=trackSegmentedPlane(before,current,corners,previous,observed,2,gpu);
        if(checkGeometry && r.plane.valid && !plausible(corners,r.plane.corners))r=SegmentedPlane.init;
        previous=observed;
        index++;
        return r;
    }
}

unittest {
    auto im=Image(64,64);
    uint seed=8;
    foreach(ref p;im.pixels){seed=seed*1664525+1013904223;p=cast(ubyte)(seed>>24);}
    auto mask=new ubyte[4096];mask[]=1;
    PlanePoint[4] corners;
    auto s=new MaskPlaneStream((size_t t)=>t==2?null:mask);
    assert(s.next(im,im,corners).plane.valid);
    assert(!s.next(im,im,corners).plane.valid);
    assert(!s.next(im,im,corners).plane.valid);
    s.reset();
    assert(s.next(im,im,corners).coverage[2080]==255);
}

/// Consume a binary mask pipe in frame order. Producer may run concurrently.
/// One byte per pixel, no header. A short frame is a protocol error.
final class BinaryMaskReader {
    import std.stdio : File;
    private File input;
    private ubyte[] buffer;
    private size_t nextIndex;
    this(File input,uint width,uint height){
        enforce(width && height && width<=int.max/height);
        this.input=input;
        buffer=new ubyte[width*height];
    }
    const(ubyte)[] readFrame(size_t index){
        enforce(index==nextIndex,"Mask frame out of order");
        size_t pos;
        while(pos<buffer.length){
            auto chunk=input.rawRead(buffer[pos..$]);
            enforce(chunk.length,"Truncated mask frame");
            pos+=chunk.length;
        }
        nextIndex++;
        return buffer;
    }
}

unittest {
    import std.stdio : File;
    import std.exception : assertThrown;
    auto file=File.tmpfile();
    ubyte[] bytes=[1,2,3,4,5];
    file.rawWrite(bytes);
    file.rewind();
    auto source=new BinaryMaskReader(file,2,2);
    assertThrown(source.readFrame(1));
    assert(source.readFrame(0)==[1,2,3,4]);
    assertThrown(source.readFrame(1));
    auto ids=new PlaneIdentities;
    ids.bridgeGaps=true;
    auto pattern=Image(88,88),blank=Image(88,88);
    uint seed=4;
    foreach(ref value;pattern.pixels){seed=seed*1664525+1013904223;value=cast(ubyte)(seed>>24);}
    ids.add(0,pattern,[PlanePoint(8,8),PlanePoint(72,8),PlanePoint(72,72),PlanePoint(8,72)]);
    assert(ids.update(pattern)[0].visible);
    assert(!ids.update(blank)[0].visible);
    assert(ids.update(pattern)[0].state==PlaneState.tentative);
    assert(ids.update(pattern)[0].state==PlaneState.recovered);
}

unittest {
    auto a=Image(88,88),b=Image(88,88);
    uint seed=12;
    foreach(i,ref p;a.pixels){
        seed=seed*1664525+1013904223;
        p=cast(ubyte)(seed>>25);
        b.pixels[i]=cast(ubyte)(p+48);
    }
    auto ids=new PlaneIdentities;
    ids.rescueMotion=true;
    ids.rejectLookalikes=true;
    ids.add(0,a,[PlanePoint(8,8),PlanePoint(72,8),PlanePoint(72,72),PlanePoint(8,72)]);
    assert(ids.update(a)[0].visible);
    assert(!ids.update(b)[0].visible);
    assert(ids.update(a)[0].visible);
}

unittest {
    auto a=Image(88,88),b=Image(88,88);
    uint seed=107;
    foreach(i,ref p;a.pixels){
        seed=seed*1664525+1013904223;
        p=cast(ubyte)(seed>>25);
        b.pixels[i]=cast(ubyte)(p+48);
    }
    auto ids=new PlaneIdentities;
    ids.localSupport=ids.fastMotion=ids.rejectLookalikes=ids.normalizeExposure=true;
    ids.add(0,a,[PlanePoint(8,8),PlanePoint(72,8),PlanePoint(72,72),PlanePoint(8,72)]);
    assert(ids.update(b)[0].visible);
    foreach(y;36..45)foreach(x;36..45)b.pixels[y*88+x]+=48;
    assert(!ids.update(b)[0].visible);
    assert(ids.update(a)[0].visible);
}

unittest {
    auto a=Image(97,99),b=Image(97,99);
    uint seed=107;
    foreach(i,ref p;a.pixels){
        seed=seed*1664525+1013904223;
        p=cast(ubyte)(seed>>25);
        b.pixels[i]=cast(ubyte)(p*1.25+int(i%97)/4);
    }
    auto before=b.gray;
    PlaneIdentities.relight(b,a);
    long initial,corrected;
    foreach(i,v;a.pixels){
        initial+=abs(int(v)-before.pixels[i]);
        corrected+=abs(int(v)-b.pixels[i]);
    }
    assert(corrected<initial);
    auto black=Image(1,1);
    PlaneIdentities.relight(black,black);
    assert(black.pixels[0]==0);
}
