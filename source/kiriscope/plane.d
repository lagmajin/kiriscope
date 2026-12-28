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
private Point[] detect(const Image gray,const(PlanePoint)[] region,Context gpu){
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
        if(region.length && !insideQuad(x,y,region))score[y*w+x]=0;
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
        int limit=3,double tolerance=3,bool restrictToQuad=false,Context gpu=null){
    enforce(previous.width==current.width && previous.height==current.height &&
            cast(ulong)previous.width*previous.height<=int.max && limit>0 && limit<=16);
    if(previous.width<16||previous.height<16||!isFinite(tolerance)||tolerance<=0)return null;
    foreach(p;corners)if(!isFinite(p.x)||!isFinite(p.y))return null;
    auto a=previous.gray(),b=current.gray();
    auto points=detect(a,restrictToQuad?corners[]:null,gpu);
    if(points.length<4)return null;
    auto flow=opticalFlow(a,b,points,5,3,1.5);
    double scale=max(a.width,a.height);
    Pair[] pairs;
    foreach(i,r;flow)if(r.found){
        auto p=points[i],q=r.position;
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
    bool corrected;
    this(const Image first,PlanePoint[4] region){
        key=first.gray();previous=key;origin=current=region;
    }
    PlaneResult update(const Image next,int interval=8,double tolerance=2,double gate=8,Context gpu=null){
        enforce(key.width && interval>0 && gate>=0 && isFinite(gate));
        auto step=trackPlaneNative(previous,next,current,tolerance,true,gpu);
        corrected=false;
        if(++age>=interval || !step.valid){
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
