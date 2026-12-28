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
    auto flow=gpu is null ? opticalFlow(a,b,points,5,3,1.5) : gpu.pyramidFlow(a,b,points);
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
    private static double projectiveSearch(ref Entry e,const Image im,ref Quad proposal){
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
        foreach(angle;[-24,-12,0,12,24])foreach(size;[0.82,1.0,1.2]){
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
        Quad initial,pending;
        Image templateImage;
        Point[] features;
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
    private static double search(ref Entry e,const Image im,out Quad candidate){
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
        for(int y=y0;y<=y1;y+=2)for(int x=x0;x<=x1;x+=2){
            auto q=shift(e.initial,x,y);
            double s=score(e,im,q);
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
        e.initial=quad;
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
        auto result=new PlaneIdentity[entries.length];
        auto proposals=new Quad[entries.length];
        auto trials=new PlaneAnchor[entries.length];
        foreach(i,ref e;entries){
            auto r=e.last;
            r.state=PlaneState.hidden;r.similarity=-1;
            trials[i]=e.anchor;
            if(e.last.visible){
                auto step=trials[i].updateAdaptive(im,2,8,gpu);
                if(step.valid && step.inliers>=5){
                    r.similarity=score(e,im,step.corners);
                    if(r.similarity>=0.72){
                        proposals[i]=step.corners;r.state=PlaneState.visible;
                    }
                }
            }else{
                r.similarity=search(e,im,proposals[i]);
                if(allowProjective && r.similarity<0.98){
                    Quad alternative;
                    double geometric=projectiveSearch(e,im,alternative);
                    if(geometric>=0.84 && geometric>r.similarity){
                        proposals[i]=alternative;
                        r.similarity=geometric;
                    }
                }
                if(r.similarity>=0.84){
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
    assert(ids.update(blank)[0].state==PlaneState.hidden);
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
