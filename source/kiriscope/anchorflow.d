module kiriscope.anchorflow;

import kiriscope.accelerate : CudaVision;
import kiriscope.compute : Context, ResidentLK;
import kiriscope.tracking : Point, FlowResult;
import kiriscope.mat : Mat8;
import std.algorithm : sort, max;
import std.exception : enforce;

/// Translation consensus for one rigid region. Indices always refer to frame zero.
struct AnchorConsensus {
    private Point[] origin,positions;
    private bool[] active;
    private double[] dx,dy;
    private uint period,age,minimum;
    private bool lost;
    private Mat8 reference;
    /// Optional photometric check for gaps and low-support motion.
    void retain(const Mat8 image){
        enforce(image.channels==1 && !image.empty);
        reference=image.clone();
    }
    private bool patch(const Mat8 frame,Point a,Point b){
        import std.math : abs,round;
        int x=cast(int)round(a.x),y=cast(int)round(a.y);
        int u=cast(int)round(b.x),v=cast(int)round(b.y);
        if(x<4||y<4||u<4||v<4||x+4>=frame.width||y+4>=frame.height||
           u+4>=frame.width||v+4>=frame.height)return false;
        int err,lo=255,hi;
        foreach(j;-4..5){
            auto r=reference.row(y+j),t=frame.row(v+j);
            foreach(i;-4..5){
                int p=r[x+i];
                err+=abs(p-int(t[u+i]));
                if(p<lo)lo=p;
                if(p>hi)hi=p;
            }
        }
        return hi-lo>=24 && err<=81*6;
    }
    this(const(Point)[] points,uint interval=30){
        enforce(points.length>=8 && interval);
        origin=points.dup;
        positions=points.dup;
        active=new bool[points.length];
        active[]=true;
        dx=new double[points.length];
        dy=new double[points.length];
        period=interval;
        minimum=max(8,cast(uint)points.length/10);
    }
    bool similarityRecovery=true;
    private bool projected;
    private size_t[] ids;
    // Sample two well-separated correspondences and keep only observed inliers.
    private uint similarity(FlowResult[] points,uint n){
        if(n<10)return 0;
        uint best,seed=12347;
        double ra=0,rb=0,tx=0,ty=0;
        foreach(iter;0..512){
            seed=1664525*seed+1013904223;
            auto i=ids[(seed>>8)%n];
            seed=1664525*seed+1013904223;
            auto j=ids[(seed>>8)%n];
            auto p=origin[i],q=origin[j],r=points[i].position,s=points[j].position;
            double x=q.x-p.x,y=q.y-p.y,d=x*x+y*y;
            if(d<1024)continue;
            double u=s.x-r.x,v=s.y-r.y;
            double a=(u*x+v*y)/d,b=(v*x-u*y)/d;
            if(a*a+b*b<.16 || a*a+b*b>6.25)continue;
            double cx=r.x-a*p.x+b*p.y,cy=r.y-b*p.x-a*p.y;
            uint count;
            foreach(k;ids[0..n]){
                auto t=origin[k],z=points[k].position;
                double ex=a*t.x-b*t.y+cx-z.x,ey=b*t.x+a*t.y+cy-z.y;
                count+=ex*ex+ey*ey<=9;
            }
            if(count>best){best=count;ra=a;rb=b;tx=cx;ty=cy;}
        }
        if(best<10 || best*5<n)return 0;
        foreach(k;ids[0..n]){
            auto t=origin[k],z=points[k].position;
            double ex=ra*t.x-rb*t.y+tx-z.x,ey=rb*t.x+ra*t.y+ty-z.y;
            points[k].found=ex*ex+ey*ey<=9;
        }
        projected=true;
        return best;
    }
    private bool[] local;
    private uint localSupport(FlowResult[] points,uint n){
        if(local.length!=points.length)local.length=points.length;
        uint count;
        foreach(i;0..n){
            uint neighbours;
            foreach(j;0..n){
                if(i==j)continue;
                double x=dx[i]-dx[j],y=dy[i]-dy[j];
                if(x*x+y*y>16)continue;
                auto a=positions[ids[i]],b=positions[ids[j]];
                double r=(a.x-b.x)^^2+(a.y-b.y)^^2;
                if(r>16 && r<=96*96 && ++neighbours==2)break;
            }
            local[i]=neighbours>=2;
            count+=local[i];
        }
        if(count<6 || count*3<n)return 0;
        foreach(i;0..n)points[ids[i]].found=local[i];
        return count;
    }
    private uint agree(FlowResult[] candidates,bool anchor){
        enforce(candidates.length==origin.length);
        projected=false;
        if(ids.length!=origin.length)ids.length=origin.length;
        auto base=anchor?origin:positions;
        uint n;
        foreach(i,ref p;candidates){
            if(!anchor && !active[i])p.found=false;
            if(!p.found)continue;
            ids[n]=i;
            dx[n]=p.position.x-base[i].x;
            dy[n++]=p.position.y-base[i].y;
        }
        if(!anchor && similarityRecovery && n>=6){
            auto support=localSupport(candidates,n);
            if(support)return support;
        }
        uint floor=reference.empty?minimum:max(8u,minimum/3);
        if(n<floor)return anchor && similarityRecovery?similarity(candidates,n):0;
        sort(dx[0..n]);sort(dy[0..n]);
        double x=dx[n/2],y=dy[n/2];
        uint valid,tight;
        foreach(i,ref p;candidates)if(p.found){
            double a=p.position.x-base[i].x-x,b=p.position.y-base[i].y-y;
            p.found=a*a+b*b<=9;
            valid+=p.found;
            tight+=a*a+b*b<=2.25;
        }
        if(!reference.empty && tight>=floor && tight*3>=n*2)return valid;
        if(valid>=minimum && valid*2>=n)return valid;
        return anchor && similarityRecovery?similarity(candidates,n):0;
    }
    // Revisit the anchor before the next scheduled check if most sampled
    // patches look like the original again. Count textured patches only.
    private bool nearReference(const Mat8 frame){
        if(!similarityRecovery || frame.empty || reference.empty)return false;
        enforce(frame.width==reference.width && frame.height==reference.height && frame.channels==1);
        uint hits,total;
        for(size_t j=0;j<origin.length;j+=1+origin.length/32){
            hits+=patch(frame,origin[j],origin[j]);
            total++;
        }
        return hits>=6 && hits*2>=total;
    }
    bool needsAnchor(FlowResult[] flow,const Mat8 frame=Mat8.init){
        ++age;
        if(!agree(flow,false)){
            lost=true;
            foreach(ref p;flow)p.found=false;
            return true;
        }
        bool returning=lost;
        lost=false;
        uint support;
        foreach(i,ref p;flow){
            support+=p.found;
            active[i]=p.found;
            if(p.found)positions[i]=p.position;
        }
        // Re-check the initial descriptors on the first accepted frame after
        // a gap, and more often while fewer than half the IDs are active.
        uint interval=support*2<origin.length?max(1u,period/3):period;
        return returning || age>=interval || (support*2<origin.length && nearReference(frame));
    }
    // A weak periodic match must not replace a healthier LK track.
    bool restore(FlowResult[] flow,FlowResult[] matches,const Mat8 frame=Mat8.init){
        uint count=agree(matches,true),current;
        foreach(p;flow)current+=p.found;
        age=0;
        if(count && !projected && !reference.empty && !frame.empty){
            import std.math : round;
            enforce(frame.width==reference.width && frame.height==reference.height && frame.channels==1);
            uint n;
            foreach(i,p;matches)if(p.found){
                dx[n]=p.position.x-origin[i].x;
                dy[n++]=p.position.y-origin[i].y;
            }
            sort(dx[0..n]);sort(dy[0..n]);
            auto x=round(dx[n/2]),y=round(dy[n/2]);
            foreach(i,ref p;matches)if(!p.found){
                Point q=Point(origin[i].x+x,origin[i].y+y);
                if(patch(frame,origin[i],q)){
                    p=FlowResult(q,double.nan,true);
                    ++count;
                }
            }
        }
        if(!count || count<current)return false;
        flow[]=matches[];
        foreach(i,p;flow){
            active[i]=p.found;
            positions[i]=p.found?p.position:origin[i];
        }
        lost=false;
        return true;
    }
    /// Require supporting matches to agree with any surviving LK prediction.
    bool verifySupport;
    /// Recover individual missing seeds by nearby agreeing descriptor pairs.
    uint revive(FlowResult[] flow,const(FlowResult)[] hits){
        enforce(flow.length==origin.length && hits.length==flow.length);
        uint added;
        foreach(i,ref p;flow)if(!p.found && hits[i].found){
            foreach(j,q;hits)if(j!=i && q.found){
                if(verifySupport && flow[j].found &&
                   (flow[j].position.x-q.position.x)^^2+(flow[j].position.y-q.position.y)^^2>9)continue;
                auto a=origin[i].x-origin[j].x,b=origin[i].y-origin[j].y;
                if(a*a+b*b<36 || a*a+b*b>1600)continue;
                auto x=hits[i].position.x-q.position.x-a,y=hits[i].position.y-q.position.y-b;
                if(x*x+y*y>9)continue;
                p=hits[i];active[i]=true;positions[i]=p.position;++added;
                break;
            }
        }
        return added;
    }
    bool suspended() const {return lost;}
    const(Point)[] seeds() const {return positions;}
}

/// Owns an ORB session so another detector cannot overwrite the anchor descriptors.
final class CudaAnchorFlow {
    private CudaVision gpu;
    private ResidentLK lk;
    private AnchorConsensus gate;
    private FlowResult[] matches;
    private int w,h,limit;
    private Point[] first;
    uint searches,reseeds;
    void verifySupport(bool enabled){gate.verifySupport=enabled;}
    /// Start a new ID epoch. Preserve the current session if initialization fails.
    static void reanchor(ref CudaAnchorFlow current, Context ctx,string accelerator,
                         const Mat8 frame,int maxPoints=500,uint interval=30){
        auto next=new CudaAnchorFlow(ctx,accelerator,frame,maxPoints,interval);
        if(current !is null){
            next.partialInterval=current.partialInterval;
            next.localRestart=current.localRestart;
            next.verifySupport(current.gate.verifySupport);
            current.close();
        }
        current=next;
    }
    /// Optional descriptor refresh for partial occlusions. Zero disables it.
    uint partialInterval;
    /// Also allow local votes to restart after a complete loss of LK support.
    bool localRestart;
    private uint sinceRefresh;
    this(Context ctx,string accelerator,const Mat8 image,int maxPoints=500,uint interval=30,bool verifyPatches=true,bool similarityRecovery=true){
        enforce(maxPoints>=8 && maxPoints<=4096 && interval);
        gpu=new CudaVision(accelerator);
        scope(failure)close();
        lk=gpu.trackOrb(image,ctx,maxPoints);
        enforce(lk !is null && lk.length>=8,"Insufficient anchor features");
        w=image.width;h=image.height;limit=maxPoints;
        auto key=gpu.readPoints(0);
        first=new Point[key.length];
        foreach(i,p;key)first[i]=Point(p.x,p.y);
        gate=AnchorConsensus(first,interval);
        gate.similarityRecovery=similarityRecovery;
        if(verifyPatches)gate.retain(image);
        matches=new FlowResult[key.length];
    }
    const(Point)[] origins() const {return first;}
    void advance(const Mat8 frame,FlowResult[] flow){
        enforce(lk !is null && frame.width==w && frame.height==h && frame.channels==1 &&
                frame.continuous && flow.length==first.length);
        lk.advance(frame.pixels);
        lk.download(flow);
        bool full=gate.needsAnchor(flow,frame);
        if(!full && (!partialInterval || ++sinceRefresh<partialInterval))return;
        sinceRefresh=0;
        ++searches;
        gpu.stageOrb(1,frame,limit);
        gpu.pairOrb(48);
        auto points=gpu.readPoints(1);
        matches[]=FlowResult.init;
        foreach(m;gpu.readMatches()){
            auto p=points[m.train];
            matches[m.query]=FlowResult(Point(p.x,p.y),double.nan,true);
        }
        if(full && localRestart && gate.suspended){
            // Require several locally verified seeds before resuming a lost track.
            auto candidate=gate;
            candidate.positions=gate.positions.dup;
            candidate.active=new bool[flow.length];
            if(candidate.revive(flow,matches)>=6){
                gate=candidate;gate.lost=false;gate.age=0;
                lk.resetPoints(gate.seeds());++reseeds;
                return;
            }
            flow[]=FlowResult.init;
        }
        if(!full){
            if(gate.revive(flow,matches)){lk.resetPoints(gate.seeds());++reseeds;}
            return;
        }
        if(gate.restore(flow,matches,frame)){
            lk.resetPoints(gate.seeds());
            ++reseeds;
        }else if(gate.suspended)lk.rejectAdvance(gate.seeds());
    }
    void close(){
        if(lk !is null){lk.close();lk=null;}
        if(gpu !is null){gpu.close();gpu=null;}
    }
}

unittest{
    Point[10] points;
    FlowResult[10] flow,matches;
    auto g=AnchorConsensus(points,3);
    assert(g.needsAnchor(flow));
    foreach(ref m;matches)m=FlowResult(Point(4,3),0,true);
    matches[0].position=Point(30,20);
    assert(g.restore(flow,matches) && !flow[0].found);
    flow[0].found=true;
    assert(!g.needsAnchor(flow) && !flow[0].found);
    flow[]=FlowResult.init;
    assert(g.needsAnchor(flow));
    assert(!g.restore(flow,flow));
}

unittest{
    Point[24] points;
    FlowResult[24] flow,matches;
    foreach(i,ref p;points){
        p=Point(20+40*(i%6),20+40*(i/6));
        matches[i]=FlowResult(Point(200-p.y,p.x+10),0,true);
    }
    matches[4].position=Point(0,0);
    auto gate=AnchorConsensus(points);
    assert(gate.needsAnchor(flow) && gate.suspended);
    assert(gate.restore(flow,matches));
    foreach(i,p;flow)assert(p.found==(i!=4));
    foreach(i,ref p;flow)p=FlowResult(Point(20+i*33,500-i*10),0,false);
    assert(gate.needsAnchor(flow) && gate.suspended);
}

unittest{
    Point[8] seed;
    foreach(i,ref p;seed)p=Point(10*i,20);
    auto gate=AnchorConsensus(seed);
    FlowResult[8] hits,flow;
    hits[0]=FlowResult(Point(5,24),0,true);
    hits[1]=FlowResult(Point(15,24),0,true);
    hits[2]=FlowResult(Point(210,90),0,true);
    gate.verifySupport=true;
    flow[0]=FlowResult(Point(20,24),0,true);
    assert(!gate.revive(flow,hits) && !flow[1].found);
    flow[0]=FlowResult(Point(4,24),0,true);
    assert(gate.revive(flow,hits)==1);
    assert(flow[0].position.x==4 && flow[1].found && !flow[2].found);
    assert(gate.seeds[1].x==15 && !gate.revive(flow,hits));
}

/// First-frame ROI tracker. Only selected indices are modified, including on gaps.
final class PatchMemory {
    private struct Seed {
        size_t id;
        int x,y,x0,y0;
        ubyte[49] patch;
        int[121] context,recent;
        int variance,recentVariance;
    }
    /// Check a second, wider patch to reject locally similar distractors.
    bool contextCheck;
    double minCorrelation=.72;
    /// Vote for a shared translation within the initial neighbourhood.
    bool jointMotion;
    /// Keep the initial template alongside the last strongly supported view.
    bool adaptContext;
    /// Also test a 2/3-scale version of the reference footprint.
    bool compactContext;
    private Seed[] seeds;
    private bool[] used,eligible;
    private bool[4096] likely;
    private bool color;
    private static int bin(const(ubyte)[] a,int i){
        return ((a[i*3]>>4)<<8)|((a[i*3+1]>>4)<<4)|(a[i*3+2]>>4);
    }
    private int w,h;
    private size_t count;
    this(const Mat8 first,const Mat8 mask,const(Point)[] points,const(ubyte)[] rgb=null){
        import std.math : round;
        w=first.width;h=first.height;count=points.length;
        enforce(w==mask.width && h==mask.height && first.channels==1 && mask.channels==1);
        used=new bool[w*h];
        if(rgb.length){
            enforce(rgb.length==w*h*3);
            eligible=new bool[w*h];
            color=true;
            int[4096] fg,bg;
            foreach(y;0..h)foreach(x;0..w){
                int b=bin(rgb,y*w+x);
                if(mask.row(y)[x])++fg[b];else ++bg[b];
            }
            foreach(i,ref v;likely)v=fg[i]>=2 && fg[i]*4>bg[i];
        }
        foreach(i,p;points){
            int x=cast(int)round(p.x),y=cast(int)round(p.y);
            if(x<6 || y<6 || x>=w-6 || y>=h-6 || !mask.row(y)[x])continue;
            Seed s;s.id=i;s.x=s.x0=x;s.y=s.y0=y;
            foreach(j;0..7)foreach(k;0..7)s.patch[7*j+k]=first.row(y+j-3)[x+k-3];
            import std.algorithm : clamp;
            int sum,energy;
            foreach(j;0..11)foreach(k;0..11){
                int v=first.row(clamp(y+3*j-15,0,h-1))[clamp(x+3*k-15,0,w-1)];
                s.context[j*11+k]=v;sum+=v;energy+=v*v;
            }
            s.variance=121*energy-sum*sum;
            foreach(ref value;s.context)value=value*121-sum;
            s.recent=s.context;s.recentVariance=s.variance;
            seeds~=s;
        }
    }
    void advance(const Mat8 frame,FlowResult[] flow,int limit=16,const(ubyte)[] rgb=null){
        import std.math : abs;
        enforce(frame.width==w && frame.height==h && frame.channels==1 && frame.continuous &&
                flow.length==count && limit>0 && limit<=255);
        if(color)enforce(rgb.length==w*h*3);
        if(color)foreach(i,ref keep;eligible)keep=likely[bin(rgb,cast(int)i)];
        used[]=false;
        static double score(const ref Seed seed,const(ubyte)[] pixels,int width,int x,int y,bool adapt=false,int stride=3){
            import std.math : sqrt;
            int sum,energy,dot,newDot;
            foreach(j;0..11){
                auto offset=(y+stride*(j-5))*width+x-5*stride;
                foreach(k;0..11){
                    int v=pixels[offset+k*stride];
                    sum+=v;energy+=v*v;dot+=v*seed.context[j*11+k];
                    if(adapt)newDot+=v*seed.recent[j*11+k];
                }
            }
            int variance=121*energy-sum*sum;
            if(variance<=0 || seed.variance<=0)return -1;
            double base=dot/sqrt(double(variance)*seed.variance);
            if(!adapt || !seed.recentVariance)return base;
            return max(base,.35*base+.65*newDot/sqrt(double(variance)*seed.recentVariance));
        }
        foreach(ref s;seeds){
            int bx=s.x,by=s.y,best=49*limit;
            void search(int cx,int cy,int radius,int step){
                for(int y=cy-radius;y<=cy+radius;y+=step){
                    if(y<6 || y>=h-6)continue;
                    for(int x=cx-radius;x<=cx+radius;x+=step){
                        if(x<6 || x>=w-6 || used[y*w+x])continue;
                        if(color && !eligible[y*w+x])continue;
                        int cost=3*(abs(x-s.x)+abs(y-s.y));
                        foreach(j;0..7){
                            auto base=(y+j-3)*w+x-3;
                            foreach(k;0..7)cost+=abs(int(s.patch[7*j+k])-frame.pixels[base+k]);
                            if(cost>=best)break;
                        }
                        if(cost<best){best=cost;bx=x;by=y;}
                    }
                }
            }
            bool ok;
            if(contextCheck){
                int bestStride=3;
                double peak=-2,confidence=-1;
                void scan(int cx,int cy,int radius,int step){
                    for(int y=cy-radius;y<=cy+radius;y+=step){
                        if(y<15 || y>=h-15)continue;
                        for(int x=cx-radius;x<=cx+radius;x+=step){
                            if(x<15 || x>=w-15 || used[y*w+x])continue;
                            if(color && !eligible[y*w+x])continue;
                            auto corr=score(s,frame.pixels,w,x,y,adaptContext);
                            int stride=3;
                            if(compactContext){
                                double reduced=score(s,frame.pixels,w,x,y,adaptContext,2)-.03;
                                if(reduced>corr){corr=reduced;stride=2;}
                            }
                            auto merit=corr-(adaptContext?.009:.003)*(abs(x-s.x)+abs(y-s.y));
                            if(jointMotion){
                                double evidence=0;
                                int neighbours;
                                foreach(ref q;seeds){
                                    if(q.id==s.id)continue;
                                    int dx=q.x0-s.x0,dy=q.y0-s.y0;
                                    if(dx*dx+dy*dy>48*48 || x+dx<15 || x+dx>=w-15 || y+dy<15 || y+dy>=h-15)continue;
                                    evidence+=score(q,frame.pixels,w,x+dx,y+dy);
                                    if(++neighbours==3)break;
                                }
                                if(neighbours){
                                    corr=.5*corr+.5*evidence/neighbours;
                                    merit=corr-.006*(abs(x-s.x)+abs(y-s.y));
                                }
                            }
                            if(merit>peak){peak=merit;confidence=corr;bx=x;by=y;bestStride=stride;}
                        }
                    }
                }
                if(jointMotion || adaptContext)scan(s.x,s.y,24,2);
                else scan(s.x,s.y,48,4);
                scan(bx,by,3,1);
                ok=confidence>=minCorrelation;
                if(ok && color){
                    int votes;
                    foreach(j;-1..2)foreach(k;-1..2)votes+=eligible[(by+j*3)*w+bx+k*3];
                    ok=votes>=7;
                }
                if(ok && adaptContext && bestStride==3 && confidence>.67 &&
                   score(s,frame.pixels,w,bx,by)>.4){
                    int sum,energy;
                    foreach(j;0..11)foreach(k;0..11){
                        int v=frame.pixels[(by+3*j-15)*w+bx+3*k-15];
                        s.recent[11*j+k]=v;sum+=v;energy+=v*v;
                    }
                    foreach(ref v;s.recent)v=v*121-sum;
                    s.recentVariance=121*energy-sum*sum;
                }
            }else{
                search(s.x,s.y,40,2);
                search(bx,by,2,1);
                ok=best<49*limit;
            }
            if(ok && color && !contextCheck){
                int votes;
                foreach(j;-1..2)foreach(k;-1..2)votes+=eligible[(by+j*3)*w+bx+k*3];
                ok=votes>=7;
            }
            if(ok){used[by*w+bx]=true;s.x=bx;s.y=by;}
            flow[s.id]=FlowResult(Point(s.x,s.y),double.nan,ok);
        }
    }
}

unittest{
    auto a=Mat8(64,64),mask=Mat8(64,64);
    a.pixels[]=0;mask.pixels[]=0;
    auto rgb=new ubyte[64*64*3];
    foreach(y;20..36)foreach(x;20..36){
        a.row(y)[x]=cast(ubyte)(50+(x*3+y)%160);
        mask.row(y)[x]=1;
        rgb[(y*64+x)*3]=255;
    }
    Point[2] seeds=[Point(28,28),Point(12,12)];
    auto bank=new PatchMemory(a,mask,seeds,rgb);
    FlowResult[2] flow;
    flow[1]=FlowResult(Point(4,7),0,true);
    bank.advance(a,flow,20,new ubyte[rgb.length]);
    assert(!flow[0].found && flow[1].found);
    bank.advance(a,flow,20,rgb);
    assert(flow[0].found && flow[0].position==seeds[0] && flow[1].position==Point(4,7));
}

unittest{
    auto image=Mat8(80,80),next=Mat8(80,80),mask=Mat8(80,80);
    mask.pixels[]=1;
    next.pixels[]=0;
    uint r=12345;
    foreach(ref v;image.pixels){r=r*1664525+1013904223;v=cast(ubyte)(r>>24);}
    auto bank=new PatchMemory(image,mask,[Point(32,32),Point(44,34)]);
    bank.contextCheck=true;bank.adaptContext=true;bank.compactContext=true;
    FlowResult[2] flow;
    bank.advance(next,flow);
    assert(!flow[0].found && !flow[1].found);
    foreach(y;0..76)next.row(y+4)[4..80]=image.row(y)[0..76];
    bank.advance(next,flow);
    assert(flow[0].found && flow[0].position==Point(36,36));
    assert(flow[1].found && flow[1].position==Point(48,38));
}
