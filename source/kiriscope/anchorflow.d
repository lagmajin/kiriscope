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
    private uint agree(FlowResult[] candidates,bool anchor){
        enforce(candidates.length==origin.length);
        auto base=anchor?origin:positions;
        uint n;
        foreach(i,ref p;candidates){
            if(!anchor && !active[i])p.found=false;
            if(!p.found)continue;
            dx[n]=p.position.x-base[i].x;
            dy[n++]=p.position.y-base[i].y;
        }
        uint floor=reference.empty?minimum:max(8u,minimum/3);
        if(n<floor)return 0;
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
        return valid>=minimum && valid*2>=n?valid:0;
    }
    bool needsAnchor(FlowResult[] flow){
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
        return returning || age>=interval;
    }
    // A weak periodic match must not replace a healthier LK track.
    bool restore(FlowResult[] flow,FlowResult[] matches,const Mat8 frame=Mat8.init){
        uint count=agree(matches,true),current;
        foreach(p;flow)current+=p.found;
        age=0;
        if(count && !reference.empty && !frame.empty){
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
    this(Context ctx,string accelerator,const Mat8 image,int maxPoints=500,uint interval=30,bool verifyPatches=true){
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
        if(verifyPatches)gate.retain(image);
        matches=new FlowResult[key.length];
    }
    const(Point)[] origins() const {return first;}
    void advance(const Mat8 frame,FlowResult[] flow){
        enforce(lk !is null && frame.width==w && frame.height==h && frame.channels==1 &&
                frame.continuous && flow.length==first.length);
        lk.advance(frame.pixels);
        lk.download(flow);
        if(!gate.needsAnchor(flow))return;
        ++searches;
        gpu.stageOrb(1,frame,limit);
        gpu.pairOrb(48);
        auto points=gpu.readPoints(1);
        matches[]=FlowResult.init;
        foreach(m;gpu.readMatches()){
            auto p=points[m.train];
            matches[m.query]=FlowResult(Point(p.x,p.y),double.nan,true);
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
