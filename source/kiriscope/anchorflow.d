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
        if(n<minimum)return 0;
        sort(dx[0..n]);sort(dy[0..n]);
        double x=dx[n/2],y=dy[n/2];
        uint valid;
        foreach(i,ref p;candidates)if(p.found){
            double a=p.position.x-base[i].x-x,b=p.position.y-base[i].y-y;
            p.found=a*a+b*b<=9;
            valid+=p.found;
        }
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
    bool restore(FlowResult[] flow,FlowResult[] matches){
        uint count=agree(matches,true),current;
        foreach(p;flow)current+=p.found;
        age=0;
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
    this(Context ctx,string accelerator,const Mat8 image,int maxPoints=500,uint interval=30){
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
        if(gate.restore(flow,matches)){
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
