module kiriscope.memory;
import std.algorithm : max,min;
import std.exception : enforce;
import std.math : isFinite;
import kiriscope.sequence : descriptorCosine;

float[] patchFeature(const(ubyte)[] gray,int width,int height,int x,int y){
    enforce(width>0&&height>0&&gray.length==size_t(width)*height,"Invalid image");
    if(x<4||y<4||x>=width-4||y>=height-4)return null;
    float[81] values;
    float sum=0,energy=0;
    foreach(r;0..9)foreach(c;0..9){
        auto v=gray[size_t(y+r-4)*width+x+c-4];
        values[9*r+c]=v;sum+=v;
    }
    foreach(ref v;values){v-=sum/81;energy+=v*v;}
    if(energy<81*25)return null;
    return values[].dup;
}

/// Preserve the initial view through eviction.
struct ViewMemory {
    private float[][6] slots;
    private size_t used,next=1;
    private long last=-1;
    @property size_t length() const {return used;}
    double score(const(float)[] feature) const {
        double best=-1;
        if(feature.length)foreach(v;slots[0..used])best=max(best,descriptorCosine(v,feature));
        return best;
    }
    bool remember(long frame,const(float)[] feature){
        enforce(frame>=0&&frame>=last,"Nonmonotone frame");
        if(!feature.length||(used&&frame-last<4))return false;
        if(used&&score(feature)>.98)return false;
        if(!used)descriptorCosine(feature,feature);
        slots[used?next:0]=feature.dup;
        if(used)next=next==5?1:next+1;
        used=min(used+1,slots.length);
        last=frame;
        return true;
    }
}
unittest {
    ViewMemory memory;
    foreach(i;0..10){
        auto v=new float[10];v[]=0;v[i]=1;
        assert(memory.remember(i*4,v));
        v[]=0;
    }
    assert(memory.length==6);
    assert(memory.score([1f,0,0,0,0,0,0,0,0,0])==1);
    assert(memory.score([0f,1,0,0,0,0,0,0,0,0])==0);
    assert(!patchFeature(new ubyte[81],9,9,4,4).length);
}
/// Keep a valid point, otherwise search the predicted mask for a stored view.
struct MaskPoint {
    int x,y;
    bool found;
    double similarity=-1;
}
MaskPoint recoverInMask(ref const ViewMemory memory, const(ubyte)[] image,
        const(ubyte)[] mask,int width,int height,int x,int y,int radius,double threshold){
    enforce(width>0&&height>0&&image.length==size_t(width)*height&&mask.length==image.length,
            "Invalid tracking planes");
    enforce(radius>=0&&radius<=128&&threshold>=-1&&threshold<=1,"Invalid search limits");
    if(x<0||y<0||x>=width||y>=height)return MaskPoint.init;
    if(mask[size_t(y)*width+x]>=128)return MaskPoint(x,y,true);
    MaskPoint result;
    if(!memory.length)return result;
    foreach(v;max(0,y-radius)..cast(int)min(long(height),long(y)+radius+1))
        foreach(u;max(0,x-radius)..cast(int)min(long(width),long(x)+radius+1)){
            if(mask[size_t(v)*width+u]<128)continue;
            auto f=patchFeature(image,width,height,u,v);
            if(!f.length)continue;
            auto score=memory.score(f);
            if(score>=threshold&&score>result.similarity)result=MaskPoint(u,v,true,score);
        }
    return result;
}
unittest {
    auto image=new ubyte[225],mask=new ubyte[225];
    image[112]=255;mask[112]=255;
    ViewMemory m;
    assert(m.remember(0,patchFeature(image,15,15,7,7)));
    auto p=recoverInMask(m,image,mask,15,15,5,6,4,.9);
    assert(p.found&&p.x==7&&p.y==7);
    assert(!recoverInMask(m,image,mask,15,15,1,1,2,.9).found);
}

/// Require agreement with the first visible frame after a gap, not just an old view.
bool verifyGap(const(ubyte)[] current, const(ubyte)[] following, int width, int height,
               int x,int y,int nextX,int nextY,double peak,bool requireUnique=false){
    import kiriscope.sequence : matchLocal;
    if(!(peak>=.6 && peak<=1))return false;
    auto m=matchLocal(following,current,width,height,nextX,nextY,x,y);
    if(m.error>24||!isFinite(m.error))return false;
    if(requireUnique&&(!isFinite(m.alternative)||m.alternative<m.error+3))return false;
    auto b=matchLocal(current,following,width,height,m.x,m.y,nextX,nextY);
    return b.error<=24 && (b.x-nextX)^^2+(b.y-nextY)^^2<=2;
}

/// Fraction of foreground samples within a clipped square around a proposal.
double maskSupport(const(ubyte)[] mask,int width,int height,int x,int y,int radius=2){
    enforce(width>0&&height>0&&mask.length==size_t(width)*height&&
            x>=0&&x<width&&y>=0&&y<height&&radius>=0&&radius<=128,"Invalid support window");
    int total,good;
    foreach(v;max(0,y-radius)..min(long(height),long(y)+radius+1))
        foreach(u;max(0,x-radius)..min(long(width),long(x)+radius+1)){
            ++total;good+=mask[size_t(v)*width+u]>=128;
        }
    return good/double(total);
}


/// Adjust only a weak boundary proposal. Require a textured, already supported neighbor.
MaskPoint refineMaskPoint(ref const ViewMemory memory,const(ubyte)[] image,
    const(ubyte)[] mask,int width,int height,MaskPoint point,double threshold=.75){
    enforce(image.length==mask.length&&threshold>=-1&&threshold<=1,"Invalid refinement");
    if(!point.found || maskSupport(mask,width,height,point.x,point.y)>=.6)return point;
    MaskPoint result;
    foreach(v;max(0,point.y-3)..min(long(height),long(point.y)+4))
        foreach(u;max(0,point.x-3)..min(long(width),long(point.x)+4)){
            int x=cast(int)u,y=cast(int)v;
            if(mask[v*width+u]<128||maskSupport(mask,width,height,x,y)<.6)continue;
            auto desc=patchFeature(image,width,height,x,y);
            if(!desc.length||!memory.length)continue;
            auto score=memory.score(desc);
            if(score>=threshold&&score>result.similarity)result=MaskPoint(x,y,true,score);
        }
    return result;
}

unittest {
    ubyte[] mask=new ubyte[225],image=new ubyte[225];
    foreach(y;0..15)foreach(x;7..15)mask[y*15+x]=255;
    image[7*15+8]=255;
    ViewMemory m;
    assert(m.remember(0,patchFeature(image,15,15,8,7)));
    auto q=refineMaskPoint(m,image,mask,15,15,MaskPoint(6,7,true));
    assert(q.found&&q.x==8&&q.y==7);
    assert(maskSupport(mask,15,15,0,0)==0);
    assert(!verifyGap(image,image,15,15,8,7,8,7,.5));
    assert(verifyGap(image,image,15,15,8,7,8,7,.8));
}

/// Filter a visible observation only when its successor is available.
bool confirmAfterGap(int gap, bool nextVisible, double similarity, double threshold) pure nothrow @safe @nogc
{
    return gap < 5 || nextVisible || similarity >= threshold;
}

unittest {
    assert(confirmAfterGap(4,false,-1,.7));
    assert(confirmAfterGap(5,true,-1,.7));
    assert(!confirmAfterGap(5,false,.69,.7));
    assert(confirmAfterGap(5,false,.7,.7));
}

/// Require evidence from the same stored view on two consecutive frames.
double pairedScore(ref const ViewMemory memory,const(float)[] first,const(float)[] second){
    if(!first.length||!second.length)return -1;
    double best=-1;
    foreach(v;memory.slots[0..memory.used])
        best=max(best,min(descriptorCosine(v,first),descriptorCosine(v,second)));
    return best;
}
unittest {
    ViewMemory m;
    float[] a=[1f,0],b=[0f,1];
    m.remember(0,a);m.remember(4,b);
    assert(pairedScore(m,a,b)==0);
    assert(pairedScore(m,a,a)==1);
    assert(pairedScore(m,a,null)==-1);
}

/// Return a local correction only if the original patch clearly favors it.
int[2] anchorCorrection(const(ubyte)[] gray,int width,int height,int x,int y,
                        const(float)[] anchor,double threshold=.8,int radius=2){
    enforce(radius>=1&&radius<=32,"Invalid search radius");
    enforce(threshold>=0&&threshold<=1,"Invalid anchor threshold");
    int[2] shift;
    if(!anchor.length)return shift;
    double score(int u,int v){
        auto f=patchFeature(gray,width,height,u,v);
        return f.length?descriptorCosine(anchor,f):-1.;
    }
    double best=max(threshold,score(x,y)+.08);
    foreach(dy;-radius..radius+1)foreach(dx;-radius..radius+1){
        double s=score(x+dx,y+dy)-(.06/(radius*radius))*(dx*dx+dy*dy);
        if(s>best){best=s;shift=[dx,dy];}
    }
    return shift;
}
unittest {
    ubyte[225] g;
    g[7*15+7]=255;
    auto a=patchFeature(g,15,15,7,7);
    assert(anchorCorrection(g,15,15,6,7,a)==[1,0]);
    assert(anchorCorrection(g,15,15,7,7,a)==[0,0]);
}


/// Dense token retrieval, reporting the best match and best non-adjacent competitor.
struct TokenMatch {int index;double score,margin;}
TokenMatch locateToken(const(float)[] query,const(float)[] grid,int side){
    enforce(query.length&&side>0&&grid.length/query.length==long(side)*side&&
        grid.length%query.length==0&&grid.length<=int.max,"Invalid search grid");
    double best=-2,other=-1;
    int pos;
    auto scores=new double[side*side];
    foreach(i;0..side*side){
        double s=descriptorCosine(query,grid[i*query.length..(i+1)*query.length]);
        scores[i]=s;
        if(s>best){best=s;pos=i;}
    }
    import std.math : abs;
    foreach(i;0..side*side)if(abs(pos%side-i%side)>1||abs(pos/side-i/side)>1)
        other=max(other,scores[i]);
    return TokenMatch(pos,best,best-other);
}
unittest {
    auto m=locateToken([1f,0],[0f,1,0,1,1,0,0,1],2);
    assert(m.index==2&&m.score==1);
}

/// Return the indices of the strongest token matches in descending order.
int[] tokenCandidates(const(float)[] query,const(float)[] grid,int count){
    import std.algorithm : sort;
    enforce(query.length&&grid.length%query.length==0&&grid.length<=int.max&&
        count>0&&count<=grid.length/query.length,"Invalid candidates");
    auto scores=new double[grid.length/query.length];
    auto order=new int[scores.length];
    foreach(i,ref s;scores){
        s=descriptorCosine(query,grid[i*query.length..(i+1)*query.length]);
        order[i]=cast(int)i;
    }
    order.sort!((a,b)=>scores[a]==scores[b]?a<b:scores[a]>scores[b]);
    return order[0..count];
}

bool acceptKeyframe(float visibility,float distance,float tolerance=0){
    return visibility>.5f&&distance>=tolerance;
}
unittest {
    assert(tokenCandidates([1f,0],[0f,1,1,0,-1,0],2)==[1,0]);
    assert(!acceptKeyframe(.5f,7)&&acceptKeyframe(.7f,5,4));
}

/// Point-local schedule. Report visibility and prediction error only on requested frames.
struct KeyframeSchedule {
    private int elapsed,interval=10,misses;
    void updateSparse(bool visible,double error,int maxWait=6,int patience=1){
        enforce(maxWait>=2&&maxWait<=60&&patience>=1&&patience<=60,"Invalid retry interval");
        update(visible,error);
        if(!visible)interval=min(maxWait,2+max(0,misses-patience));
    }
    /// Call once per frame with independent visibility flags, even when due.
    bool dueOnReturn(float speed,bool previous,bool current,bool requireMiss=true){
        bool scheduled=due(speed);
        return scheduled||(!previous&&current&&(!requireMiss||misses>0));
    }
    bool due(float speed){
        ++elapsed;
        return elapsed>=interval||(speed>=5&&elapsed>=3);
    }
    void update(bool visible,double error){
        elapsed=0;
        misses=visible?0:min(60,misses+1);
        interval=!visible?2:error>4?3:error>1.5?6:15;
    }
}
unittest {
    KeyframeSchedule s;
    foreach(i;0..9)assert(!s.due(0));
    assert(s.due(0));s.update(false,0);
    assert(!s.due(0)&&s.due(0));
    s.updateSparse(false,0);
    assert(!s.due(0)&&!s.due(0)&&s.due(0));
}

/// Retain CoTracker locations supported by nearby semantic tokens.
bool tokenSupport(double localScore,double globalScore,double tolerance=.10){
    enforce(tolerance>=0,"Invalid similarity margin");
    return localScore>=globalScore-tolerance;
}
double guidedScore(double semantic,double patch,double distance){
    enforce(distance>=0,"Invalid displacement");
    return .4*semantic+.6*patch-.025*distance;
}
unittest {
    assert(tokenSupport(.83,.9)&&!tokenSupport(.6,.9));
    assert(guidedScore(.8,.8,2)>guidedScore(.8,.8,10));
}



/// Limit motion toward a local semantic match to a distance in pixels.
double guidedWeight(double distance,double confidence,double cap=1){
    enforce(cap>=0&&distance>=0,"Invalid correction limit");
    return distance==0||confidence<.6?0:min(.5,cap/distance);
}
unittest {
    assert(guidedWeight(8,.7)==.125);
    assert(guidedWeight(0,.9)==0&&guidedWeight(5,.4)==0);
}

unittest {
    KeyframeSchedule s;
    assert(!s.dueOnReturn(0,false,true));
    s.update(false,0);
    assert(s.dueOnReturn(0,false,true));
    s.update(true,0);
    assert(!s.dueOnReturn(0,true,true));
}

/// Require an improvement over the tracker patch and nearby semantic support.
double candidateWeight(double distance,double score,double center,double local,
                       double globalScore,double margin=.05){
    enforce(margin>=0,"Invalid candidate margin");
    if(!(score>=center+margin&&tokenSupport(local,globalScore)))return 0;
    return guidedWeight(distance,score,.5);
}
unittest {
    assert(candidateWeight(2,.8,.7,.8,.85)==.25);
    assert(candidateWeight(2,.8,.79,.8,.85)==0);
    assert(candidateWeight(2,.8,.7,.5,.85)==0);
}

/// Best normalized patch correlation in a small window around a proposed return.
double returnEvidence(const(ubyte)[] gray,int width,int height,int x,int y,const(float)[] anchor){
    if(!anchor.length)return -1;
    double score=-1;
    foreach(dy;-3..4)foreach(dx;-3..4){
        auto sample=patchFeature(gray,width,height,x+dx,y+dy);
        if(sample.length)score=max(score,descriptorCosine(anchor,sample));
    }
    return score;
}
unittest {
    ubyte[256] image;
    foreach(i,ref v;image)v=cast(ubyte)i;
    assert(returnEvidence(image,16,16,8,8,patchFeature(image,16,16,8,8))>.99);
    assert(returnEvidence(image,16,16,8,8,null)==-1);
}

/// Defer publication until the requested window is complete. Missing samples fail.
bool confirmReturn(const(bool)[] seen,const(double)[] similarity,double threshold,int required){
    enforce(seen.length==similarity.length&&required>0&&required<=seen.length&&
        threshold>=-1&&threshold<=1,"Invalid confirmation window");
    if(!seen[0])return false;
    int votes;
    foreach(i,v;seen)if(v&&similarity[i]>=threshold)++votes;
    return votes>=required;
}
unittest {
    assert(confirmReturn([true,false,true],[.8,.9,.7],.6,2));
    assert(!confirmReturn([true,false,true],[.8,.9,.7],.6,3));
    assert(!confirmReturn([false,true,true],[.8,.9,.7],.6,2));
}

/// Feedback in milliseconds per candidate. Cached features have zero inference cost.
struct InferenceBudget {
    private double mean=0;
    void observe(double ms){
        enforce(ms>=0&&isFinite(ms),"Invalid inference time");
        mean=.9*mean+.1*ms;
    }
    double threshold(double target,int missing) const {
        enforce(target>0&&missing>=0&&missing<=2,"Invalid budget");
        if(!missing)return .35;
        return mean>target?.70:mean>.75*target?.55:.35;
    }
}
unittest {
    InferenceBudget b;
    assert(b.threshold(10,2)==.35);
    b.observe(110);
    assert(b.threshold(10,2)==.70&&b.threshold(10,0)==.35);
}

/// First confirmed position, or -1 if still pending. Consume only through confirmation.
int retryReturn(const(bool)[] seen,const(double)[] scores,double threshold=.55,bool both=false){
    enforce(scores.length==seen.length&&threshold>=-1&&threshold<=1,"Invalid retry window");
    foreach(i;1..cast(int)seen.length){
        if(seen[i-1]&&seen[i]&&scores[i-1]>=threshold&&(!both||scores[i]>=threshold))
            return i;
    }
    return -1;
}
unittest {
    assert(retryReturn([true,true,true],[.1,.7,.2])==2);
    assert(retryReturn([true,true,true],[.1,.7,.2],.55,true)==-1);
    assert(retryReturn([true,false,true],[.9,.9,.9])==-1);
}

/// Interpolate coordinates and choose the nearest visibility, preferring the past on ties by default.
float[3] sparseTrackSample(const(float)[] packed,int points,int point,int frames,int step,int t,bool futureTie=false){
    enforce(points>0&&point>=0&&point<points&&frames>0&&step>0&&t>=0&&t<frames,"Invalid track index");
    long samples=1+(frames-1L+step-1)/step;
    enforce(packed.length==samples*points*3,"Invalid track length");
    int left=t/step*step,right=cast(int)min(frames-1L,left+long(step));
    auto i=(size_t(t/step)*points+point)*3;
    if(t==left)return [packed[i],packed[i+1],packed[i+2]];
    auto j=i+3*size_t(points);
    float a=float(t-left)/(right-left);
    return [packed[i]+a*(packed[j]-packed[i]),packed[i+1]+a*(packed[j+1]-packed[i+1]),packed[(a>.5f||(futureTie&&a==.5f)?j:i)+2]];
}
unittest {
    float[] p=[0,0,1,4,6,0,5,8,1];
    assert(sparseTrackSample(p,1,0,4,2,1)==[2,3,1]);
    assert(sparseTrackSample(p,1,0,4,2,1,true)==[2,3,0]);
    assert(sparseTrackSample(p,1,0,4,2,3)==[5,8,1]);
}

/// Per-track return latch. Feed every frame, including missing observations.
/// The first visible frame after minGap opens a bounded confirmation window.
struct ReturnLatch {
    private int gap,remaining;
    private bool prior,initialized;
    bool update(bool visible,double evidence,int window=6,int minGap=5,double threshold=.55){
        enforce(window>=2&&minGap>=1&&threshold>=-1&&threshold<=1,"Invalid return policy");
        if(!visible){
            if(initialized)gap=min(int.max-1,gap)+1;
            prior=false;
            if(remaining>0)--remaining;
            return false;
        }
        initialized=true;
        if(gap>=minGap)remaining=window;
        gap=0;
        if(!remaining)return false;
        --remaining;
        bool good=evidence>=threshold;
        if(prior&&good){
            remaining=0;prior=false;
            return true;
        }
        prior=good&&remaining>0;
        return false;
    }
}
unittest {
    ReturnLatch s;
    foreach(i;0..2){
        assert(!s.update(true,1));
        foreach(j;0..5)assert(!s.update(false,0));
        assert(!s.update(true,.2));
        assert(!s.update(true,.8));
        assert(s.update(true,.9));
        assert(!s.update(true,.9));
    }
}

/// Fraction of blocks with no close appearance match or a large estimated displacement.
double motionRisk(const(ubyte)[] prev,const(ubyte)[] cur,int width){
    import std.math : abs;
    enforce(width>=32&&prev.length==cur.length&&cur.length%width==0&&cur.length/width>=32&&cur.length<int.max,"Invalid gray frames");
    int count,risky;
    for(int y=8;y<cur.length/width-14;y+=16)for(int x=8;x<width-14;x+=16){
        int best=int.max,shift;
        foreach(d;[0,-2,2,-4,4,-6,6])foreach(e;[0,-2,2,-4,4,-6,6]){
            int sad;
            for(int v=0;v<8;v+=2)for(int u=0;u<8;u+=2){
                int i=(y+v)*width+x+u;
                sad+=abs(int(cur[i])-prev[i+d+e*width]);
            }
            if(sad<best){best=sad;shift=d*d+e*e;}
        }
        risky+=best>16*20||shift>=36;
        ++count;
    }
    return double(risky)/count;
}
int[] motionSchedule(const(double)[] risk,double limit){
    enforce(risk.length&&risk.length<int.max&&limit>=0&&limit<=1,"Invalid motion schedule");
    int[] ids=[0];
    for(int i=1;i<risk.length;++i)
        if(i+1==risk.length||i-ids[$-1]>=2||risk[i]>=limit||risk[i+1]>=limit)ids~=i;
    return ids;
}
unittest {
    assert(motionSchedule([0.,0.,.8,0.,0.],.5)==[0,1,2,4]);
    ubyte[1024] a,b;
    b[]=255;
    assert(motionRisk(a,a,32)==0&&motionRisk(a,b,32)==1);
}

/// Two objects, two unlabeled mask slots. Each point votes once for a bijection.
/// Return -1 on insufficient support or a tie, 0 for direct and 1 for swapped.
int matchPair(const(int)[] first,const(int)[] second,int minimum=2){
    enforce(minimum>0,"Invalid support");
    int direct,swapped;
    foreach(group,slots;[first,second])foreach(slot;slots){
        enforce(slot>=-1&&slot<=1,"Invalid detection index");
        if(slot<0)continue;
        if(slot==group)++direct;else ++swapped;
    }
    if(max(direct,swapped)<minimum||direct==swapped)return -1;
    return int(swapped>direct);
}
unittest {
    assert(matchPair([1,1,0],[0,-1])==1);
    assert(matchPair([0],[0])== -1);
    assert(matchPair([-1],[-1])== -1);
}

/// Zero-displacement residual sampled on a regular 16px lattice.
double changeFraction(const(ubyte)[] prev,const(ubyte)[] cur,int width){
    import std.math : abs;
    enforce(width>=32&&prev.length==cur.length&&cur.length%width==0&&cur.length/width>=32&&cur.length<int.max,"Invalid gray frames");
    int count,changed;
    for(int y=8;y<cur.length/width-14;y+=16)for(int x=8;x<width-14;x+=16){
        int sad;
        for(int v=0;v<8;v+=2)for(int u=0;u<8;u+=2){
            int i=(y+v)*width+x+u;
            sad+=abs(int(cur[i])-prev[i]);
        }
        changed+=sad>320;
        ++count;
    }
    return double(changed)/count;
}
unittest {
    ubyte[1024] a,b;b[]=30;
    assert(changeFraction(a,a,32)==0&&changeFraction(a,b,32)==1);
}

/// Resolve an ambiguous midpoint by keeping a visible endpoint on either side.
bool bridgeVisible(bool left,bool right){return left||right;}
unittest {assert(bridgeVisible(false,true)&&!bridgeVisible(false,false));}

/// Foreground against a dominant gray background. Zero means background.
/// Label foreground by the nearest visible tracked seed, leaving distant pixels unknown.
ubyte[] segmentSeeds(const(ubyte)[] gray,int width,const(float)[] xyz,int perObject,
                     int tolerance=5,int radius=64){
    import std.math : abs;
    enforce(width>0&&gray.length&&gray.length%width==0&&gray.length<int.max&&
        perObject>0&&xyz.length&&xyz.length%3==0&&xyz.length/3%perObject==0&&
        xyz.length/3/perObject<=255&&tolerance>=0&&radius>0,"Invalid foreground seeds");
    int[256] hist;
    int bg;
    foreach(v;gray)if(++hist[v]>hist[bg])bg=v;
    auto mask=new ubyte[gray.length];
    foreach(i,v;gray){
        if(abs(int(v)-bg)<=tolerance)continue;
        float best=float(radius)*radius;
        foreach(j;0..xyz.length/3){
            if(!(xyz[3*j+2]>.5f))continue;
            float dx=float(i%width)-xyz[3*j],dy=float(i/width)-xyz[3*j+1];
            float d=dx*dx+dy*dy;
            if(d<best){best=d;mask[i]=cast(ubyte)(1+j/perObject);}
        }
    }
    return mask;
}
unittest {
    ubyte[] gray=[0,90,0,0,0,120,0,0,0,200,0,0];
    float[] seeds=[1,0,1,5,0,1,9,0,1];
    auto m=segmentSeeds(gray,12,seeds,1);
    assert(m[1]==1&&m[5]==2&&m[9]==3&&m[0]==0);
}
// Farthest-first initialization, then Lloyd iterations on foreground coordinates.
float[] foregroundSeeds(const(ubyte)[] frame,int width,int count){
    import std.math : abs;
    enforce(width>0&&frame.length&&frame.length%width==0&&frame.length<=65536&&width<=1024&&frame.length/width<=1024&&count>=1&&count<=4,"Invalid foreground dimensions");
    int[256] hist;
    int bg;
    foreach(v;frame)if(++hist[v]>hist[bg])bg=v;
    int[] fg;
    foreach(i,v;frame)if(abs(int(v)-bg)>5)fg~=cast(int)i;
    enforce(fg.length>=count*9);
    int[4] x,y;
    int[][4] groups;
    foreach(k;0..count){
        int best=-1;
        foreach(p;fg){
            int dist=int.max;
            foreach(j;0..k){
                int dx=p%width-x[j],dy=p/width-y[j];
                dist=min(dist,dx*dx+dy*dy);
            }
            if(dist>best){best=dist;x[k]=p%width;y[k]=p/width;}
        }
    }
    foreach(pass;0..12){
        foreach(ref g;groups)g.length=0;
        foreach(p;fg){
            int best=int.max,idx;
            foreach(k;0..count){
                int dx=p%width-x[k],dy=p/width-y[k];
                if(dx*dx+dy*dy<best){best=dx*dx+dy*dy;idx=k;}
            }
            groups[idx]~=p;
        }
        foreach(k;0..count){
            int sx,sy;
            foreach(p;groups[k]){sx+=p%width;sy+=p/width;}
            enforce(groups[k].length>=9);
            x[k]=sx/cast(int)groups[k].length;y[k]=sy/cast(int)groups[k].length;
        }
    }
    float[] seeds;
    foreach(k;0..count)foreach(j;0..9){
        auto p=groups[k][((j*5+4)%9*2+1)*groups[k].length/18];
        seeds~=[0f,float(p%width),float(p/width)];
    }
    return seeds;
}

unittest {
    ubyte[128] a;
    foreach(i;0..4)foreach(j;0..3){a[i*16+j]=50;a[i*16+12+j]=100;}
    auto q=foregroundSeeds(a,16,2);
    assert(q.length==54&&q[1]<4&&q[28]>=12);
}

/// Expand a nonuniform offline schedule, including both endpoints, to t/point/xyv.
float[] expandTracks(const(float)[] packed,const(int)[] ids,int points){
    enforce(points>0&&ids.length>=2&&ids[0]==0&&ids[$-1]>0&&ids[$-1]<int.max&&
        ids.length*points*3==packed.length,"Invalid track schedule");
    foreach(i;1..ids.length)enforce(ids[i]>ids[i-1],"Unordered frames");
    auto result=new float[(size_t(ids[$-1])+1)*points*3];
    foreach(i;1..ids.length){
        int gap=ids[i]-ids[i-1];
        auto pair=packed[(i-1)*points*3..(i+1)*points*3];
        foreach(t;ids[i-1]..ids[i])foreach(j;0..points){
            size_t index=(size_t(t)*points+j)*3;
            result[index..index+3]=sparseTrackSample(pair,points,j,gap+1,gap,t-ids[i-1],true);
        }
    }
    result[$-3L*points..$]=packed[$-3L*points..$];
    return result;
}
unittest {
    float[] p=[0,0,0,4,6,1,5,8,1];
    assert(expandTracks(p,[0,2,3],1)==[0,0,0,2,3,1,4,6,1,5,8,1]);
}

/// Lower and upper sample indices for a GPU gather, including the last frame.
int[] gatherPairs(const(int)[] ids){
    enforce(ids.length>=2&&ids[0]==0&&ids[$-1]>0&&ids[$-1]<int.max/2,"Invalid endpoints");
    foreach(i;1..ids.length)enforce(ids[i]>ids[i-1],"Invalid frame order");
    auto pairs=new int[2*(ids[$-1]+1)];
    foreach(i;1..cast(int)ids.length){
        foreach(t;ids[i-1]..ids[i]){
            pairs[2*t]=i-1;pairs[2*t+1]=i;
        }
    }
    pairs[$-2..$]=cast(int)ids.length-1;
    return pairs;
}
unittest {assert(gatherPairs([0,2,3])==[0,1,0,1,1,2,2,2]);}

/// Hide tiny fragments and require two consecutive masks after disappearance.
struct MaskContinuity {
    private size_t reference;
    private bool absent;
    private int confirmations;
    bool accept(size_t area){
        if(!reference&&area){reference=area;return true;}
        if(!area||area<reference*.05){
            absent=true;confirmations=0;return false;
        }
        if(absent&&++confirmations<2)return false;
        absent=false;confirmations=0;
        reference=cast(size_t)(.8*reference+.2*area);
        return true;
    }
}
unittest {
    MaskContinuity s;
    assert(s.accept(100)&&!s.accept(2)&&!s.accept(90)&&s.accept(92));
}

/// Plan one-clip lookahead. A slot is reusable only after its previous inference has finished.
struct DecodeJob {int clip,slot,submitAfter;}
DecodeJob[] decodeQueue(int clips,bool overlap){
    enforce(clips>=0,"Invalid clip count");
    auto jobs=new DecodeJob[clips];
    int slots=overlap?2:1;
    foreach(i,ref job;jobs)job=DecodeJob(cast(int)i,cast(int)i%slots,max(-1,cast(int)i-slots));
    return jobs;
}
unittest {
    auto jobs=decodeQueue(4,true);
    assert(jobs[1].submitAfter== -1&&jobs[2].submitAfter==0&&jobs[2].slot==0);
    assert(decodeQueue(3,false)[2].submitAfter==1);
}

/// Each step keeps the previous half-window and emits only previously unpublished frames.
struct StreamChunk {int start,end,emitFrom;}
StreamChunk[] streamChunks(int frames,int window=16){
    enforce(frames>0&&window>=2&&window%2==0,"Invalid stream window");
    StreamChunk[] result;
    int sent;
    while(sent<frames){
        int start=max(0,sent-window/2);
        int end=cast(int)min(long(start)+window,frames);
        result~=StreamChunk(start,end,sent);
        sent=end;
    }
    return result;
}
unittest {
    auto s=streamChunks(25);
    assert(s.length==3&&s[2]==StreamChunk(16,25,24));
    assert(streamChunks(7)[0].end==7);
}
/// Positive mask logits, ties go to the earlier object. Zero is background.
size_t maskOwner(const(byte)[] planes,size_t pixels,size_t i){
    import std.exception : enforce;
    enforce(i<pixels&&planes.length%pixels==0);
    size_t owner;
    byte best=0;
    for(size_t j=i;j<planes.length;j+=pixels)if(planes[j]>best){
        best=planes[j];owner=j/pixels+1;
    }
    return owner;
}
unittest{
    byte[] scores=[0,4,1,-2,4,7];
    assert(maskOwner(scores,3,0)==0&&maskOwner(scores,3,1)==1&&maskOwner(scores,3,2)==2);
}
/// Reinitialize online state when replacing the preview with a full window.
int previewFrames(int frames,int fps,int budgetMs,int window=16){
    enforce(frames>0&&fps>0&&budgetMs>=0&&window>=2);
    return cast(int)min(frames,window,1L+long(fps)*budgetMs/1000);
}
unittest{
    assert(previewFrames(80,24,125)==4);
    assert(previewFrames(2,24,625)==2);
}
/// Maximum total IoU for a small fixed set of unordered instance masks.
/// Returns the candidate index for each previous identity.
int[] assignMasks(const(byte)[] prev,const(byte)[] cur,int count){
    enforce(count>0&&count<=8&&prev.length==cur.length&&prev.length&&prev.length%count==0);
    auto n=prev.length/count;
    double[8][8] score;
    foreach(i;0..count)foreach(j;0..count){
        size_t common,total;
        foreach(p;0..n){
            bool a=prev[i*n+p]>0,b=cur[j*n+p]>0;
            common+=a&&b;total+=a||b;
        }
        score[i][j]=total?double(common)/total:0;
    }
    return matchScores(score,count);
}
/// Match a fixed group of visible people to normalized appearance descriptors.
int[] matchAppearance(const(float)[] gallery,const(float)[] candidates,int count){
    enforce(count>0&&count<=8&&gallery.length==candidates.length&&gallery.length&&gallery.length%count==0);
    size_t n=gallery.length/count;
    double[8][8] score;
    foreach(i;0..count)foreach(j;0..count)
        score[i][j]=descriptorCosine(gallery[i*n..i*n+n],candidates[j*n..j*n+n]);
    return matchScores(score,count);
}
unittest{
    float[] a=[1,0,0,1],b=[0,1,1,0];
    assert(matchAppearance(a,b,2)==[1,0]);
}
private int[] matchScores(double[8][8] score,int count){
    int[8] path,best;
    double top=-double.max;
    void search(int i,int used,double sum){
        if(i==count){
            if(sum>top){top=sum;best=path;}
            return;
        }
        foreach(j;0..count)if(!(used&(1<<j))){
            path[i]=j;
            search(i+1,used|(1<<j),sum+score[i][j]);
        }
    }
    search(0,0,0);
    return best[0..count].dup;
}
unittest{
    byte[] a=[1,0,0,1],b=[0,1,1,0];
    assert(assignMasks(a,b,2)==[1,0]);
}
/// Reusable encoded frames and fresh frames for a padded online window.
int[2] featureSpan(int start,int end,int cachedEnd){
    enforce(start>=0&&start<=cachedEnd&&cachedEnd<end);
    return [cachedEnd-start,end-cachedEnd];
}
unittest{
    assert(featureSpan(0,16,4)==[4,12]);
    assert(featureSpan(8,21,16)==[8,5]);
}
/// Preserve the last usable ID reference while every mask is absent.
bool retainMaskReference(const(byte)[] masks,int count,int minPixels){
    enforce(count>0&&minPixels>0&&masks.length%count==0);
    auto n=masks.length/count;
    foreach(j;0..count){
        int area;
        foreach(v;masks[j*n..j*n+n])if(v>0&&++area>=minPixels)return false;
    }
    return true;
}
unittest{
    byte[] m=[0,0,0,0];
    assert(retainMaskReference(m,2,1));
    m[3]=1;
    assert(!retainMaskReference(m,2,1));
}

/// A common microbatch for preview, complete window and online stride.
int encoderBatch(int preview,int window,int stride){
    import std.numeric : gcd;
    enforce(preview>0&&preview<=window&&stride>0&&stride<=window);
    return gcd(preview,gcd(window,stride));
}
unittest{
    assert(encoderBatch(4,16,8)==4&&encoderBatch(6,16,8)==2);
}
/// Assign a variable set of detections. -1 keeps an identity unassigned.
int[] reidentify(const(float)[] gallery,const(float)[] detections,int dim,double threshold){
    enforce(dim>0&&gallery.length%dim==0&&detections.length%dim==0&&gallery.length&&gallery.length/dim<=8&&threshold>=-1&&threshold<=1);
    int n=cast(int)(gallery.length/dim);
    struct State { double score=-double.max; int[8] ids=-1; }
    auto dp=new State[1<<n];
    dp[0].score=0;
    foreach(j;0..detections.length/dim){
        auto prior=dp.dup;
        foreach(i;0..n){
            double gain=descriptorCosine(gallery[i*dim..i*dim+dim],detections[j*dim..j*dim+dim])-threshold;
            if(gain<=0)continue;
            foreach_reverse(mask;0..1<<n){
                int next=mask|(1<<i);
                if(next==mask||prior[mask].score<0)continue;
                if(prior[mask].score+gain>dp[next].score){
                    dp[next]=prior[mask];dp[next].score+=gain;dp[next].ids[i]=cast(int)j;
                }
            }
        }
    }
    int best;
    foreach(i;1..1<<n)if(dp[i].score>dp[best].score)best=i;
    return dp[best].ids[0..n].dup;
}
unittest{
    float[] a=[1,0,0,1],b=[0,1];
    assert(reidentify(a,b,2,.3)==[-1,0]);
}

/// Fresh frames to encode together for offline windows, including lookahead.
int encoderRead(int total,int sent,int window=16){
    enforce(total>sent&&sent>=0&&window>=2&&window%2==0);
    return min(total-sent,window);
}
unittest{
    assert(encoderRead(49,16)==16&&encoderRead(49,48)==1);
}
/// One call per frame, including empty frames. IDs start at 1, zero is rejected.
struct PersonObservation {
    float x,y,height,confidence;
    const(float)[] embedding;
}
struct PersonGallery {
    private struct Track { int id,missed; PersonObservation last; float vx=0,vy=0; }
    private Track[] tracks;
    private int next=1;
    int timeout=12;
    int exits,lost;
    float left=0,right=0;
    int edgeTimeout=4;
    bool directional=false;
    float exitMargin=.25f;
    int recoveredMisses;
    int[] exitsThisFrame,lossesThisFrame;
    static bool movingOut(float x,float vx,float height,float left,float right,int missing,float margin=.25f){
        if(!(right>left&&height>0&&missing>0))return false;
        bool toRight=x>(left+right)*.5f;
        float speed=toRight?vx:-vx;
        float distance=toRight?right-x:x-left;
        return speed>.005f*height&&distance<height*margin&&distance<=speed*missing+.06f*height;
    }
    int[] update(const(PersonObservation)[] detections){
        import std.math : hypot;
        enforce(timeout>=0&&timeout<10000);
        exitsThisFrame=null;lossesThisFrame=null;
        auto result=new int[detections.length];
        foreach(d;detections)enforce(d.height>0&&d.embedding.length&&isFinite(d.x)&&isFinite(d.y));
        foreach(ref tr;tracks)++tr.missed;
        while(true){
            double best=.44;
            size_t i,j;
            foreach(k,tr;tracks)if(tr.missed)foreach(l,d;detections)if(!result[l]){
                auto p=tr.last;
                double gap=min(5,tr.missed);
                double dist=hypot(d.x-p.x-gap*tr.vx,d.y-p.y-gap*tr.vy)/max(p.height,d.height);
                if(dist>.55+.15*tr.missed)continue;
                double score=descriptorCosine(p.embedding,d.embedding)-.20*dist;
                if(score>best){i=k;j=l;best=score;}
            }
            if(best<=.44)break;
            auto d=detections[j];
            auto tr=&tracks[i];
            tr.vx=.5f*(tr.vx+(d.x-tr.last.x)/tr.missed);
            tr.vy=.5f*(tr.vy+(d.y-tr.last.y)/tr.missed);
            tr.last=PersonObservation(d.x,d.y,d.height,d.confidence,d.embedding.dup);
            if(tr.missed>1)++recoveredMisses;
            tr.missed=0;
            result[j]=tr.id;
        }
        size_t keep;
        foreach(tr;tracks){
            bool boundary=right>left&&min(tr.last.x-left,right-tr.last.x)<.25f*tr.last.height;
            if(directional)boundary=movingOut(tr.last.x,tr.vx,tr.last.height,left,right,tr.missed,exitMargin);
            if(boundary&&tr.missed>edgeTimeout){++exits;exitsThisFrame~=tr.id;}
            else if(tr.missed>timeout){++lost;lossesThisFrame~=tr.id;}
            else tracks[keep++]=tr;
        }
        tracks.length=keep;
        foreach(j,d;detections)if(!result[j]&&d.confidence>=.5f){
            result[j]=next++;
            tracks~=Track(result[j],0,PersonObservation(d.x,d.y,d.height,d.confidence,d.embedding.dup));
        }
        return result;
    }
    size_t active()const{return tracks.length;}
}
unittest{
    PersonGallery g;
    g.timeout=1;
    PersonObservation[] a=[PersonObservation(1,2,8,.9f,[1f,0f])];
    assert(g.update(a)[0]==1);
    g.update(null);
    assert(g.update(a)[0]==1);
    g.update(null);g.update(null);
    assert(g.active==0&&g.update(a)[0]==2&&g.lost==1);
    g.right=100;g.edgeTimeout=0;
    g.update(null);
    assert(g.exits==1&&g.active==0);
}

unittest{
    assert(PersonGallery.movingOut(99,2,20,0,100,5));
    assert(!PersonGallery.movingOut(99,-2,20,0,100,5));
    assert(!PersonGallery.movingOut(2,0,20,0,100,5));
}


/// One physical edge per bank. x increases toward the image interior.
struct ReturnBank {
    private struct Record {int id,frame;PersonObservation obs;float[][] samples;}
    private Record[] records;
    int horizon=75;
    double minimumSimilarity=.8;
    double minimumMargin=0;
    size_t primaryLength=0;
    double runnerUp=double.nan;
    double acceptedSimilarity=double.nan;
    private void expire(int frame){
        size_t keep;
        foreach(r;records)if(frame-r.frame<=horizon)records[keep++]=r;
        records.length=keep;
    }
    void leave(int id,int frame,PersonObservation p,const(float[])[] prior=null){
        expire(frame);
        p.embedding=p.embedding.dup;
        float[][] samples;
        foreach(v;prior){
            enforce(v.length==p.embedding.length);
            samples~=v.dup;
        }
        records~=Record(id,frame,p,samples);
    }
    int enter(int frame,PersonObservation first,PersonObservation now,const(float[])[] history=null){
        import std.math : abs;
        expire(frame);
        acceptedSimilarity=runnerUp=double.nan;
        if(first.x>.4f*first.height||now.x<=first.x+.06f*first.height)return 0;
        double best=-2,second=-2;
        size_t index=records.length;
        foreach(i,r;records){
            if(frame<=r.frame||abs(now.y-r.obs.y)>.65f*r.obs.height||
               abs(now.height-r.obs.height)>.35f*r.obs.height)continue;
            double similarity(const(float)[] v){
                double compare(const(float)[] other){
                    double score=descriptorCosine(v,other);
                    if(!primaryLength)return score;
                    enforce(primaryLength<=v.length);
                    return min(score,descriptorCosine(v[0..primaryLength],other[0..primaryLength]));
                }
                double sum=compare(r.obs.embedding);
                foreach(sample;r.samples)sum+=compare(sample);
                return sum/(1+r.samples.length);
            }
            double score=similarity(now.embedding);
            foreach(v;history)score=min(score,similarity(v));
            if(score>best){second=best;best=score;index=i;}
            else second=max(second,score);
        }
        runnerUp=second>=-1?second:double.nan;
        if(index==records.length||best<=minimumSimilarity||best-second<minimumMargin)return 0;
        acceptedSimilarity=best;
        int id=records[index].id;
        records[index]=records[$-1];
        records.length--;
        return id;
    }
}
unittest{
    ReturnBank b;
    auto a=PersonObservation(4,40,50,.9f,[1f,0f]);
    auto c=PersonObservation(12,42,52,.9f,[1f,0f]);
    b.leave(3,10,a);
    assert(!b.enter(12,a,a));
    assert(!b.enter(28,a,c,[[0f,1f]]));
    b.minimumSimilarity=1;
    assert(!b.enter(29,a,c));
    b.minimumSimilarity=.8;
    assert(b.enter(30,a,c)==3);
    assert(b.acceptedSimilarity==1);
    assert(!b.enter(31,a,c));
    b.leave(4,32,a);
    assert(!b.enter(120,a,c));
}


/// Fraction of chromatic pixels in a 4x4x4 RGB histogram.
float shirtColorShare(const(float)[] hist){
    enforce(hist.length==64);
    float total=0,distinct=0;
    foreach(i,n;hist){
        total+=n;
        if(i/16!=i/4%4||i/4%4!=i%4)distinct+=n;
    }
    return total>0?distinct/total:0;
}
unittest{
    float[64] bins;bins[]=0;bins[0]=3;bins[48]=1;
    assert(shirtColorShare(bins)==.25f);
}

unittest{
    ReturnBank bank;
    bank.minimumMargin=.05;
    auto p=PersonObservation(3,30,50,.9f,[1f,0f]);
    bank.leave(1,1,p,[[1f,0f]]);
    bank.leave(2,2,p,[[1f,0f]]);
    auto q=p;q.x=14;
    assert(bank.enter(8,p,q)==0&&bank.runnerUp==1);
}

/// Concatenate two normalized descriptors. Squared scales are cosine weights.
float[] appearancePair(const(float)[] deep,const(float)[] color,float colorWeight){
    import std.math : sqrt;
    enforce(deep.length&&color.length&&colorWeight>=0&&colorWeight<=1);
    auto outp=new float[deep.length+color.length];
    void add(const(float)[] values,float[] dest,float weight){
        double energy=0;
        foreach(x;values)energy+=double(x)*x;
        enforce(energy>0&&isFinite(energy));
        auto scale=sqrt(weight/energy);
        foreach(i,x;values)dest[i]=cast(float)(scale*x);
    }
    add(deep,outp[0..deep.length],1-colorWeight);
    add(color,outp[deep.length..$],colorWeight);
    return outp;
}
unittest{
    import std.math : abs;
    auto a=appearancePair([1f,0f],[2f,0f],.2f);
    auto b=appearancePair([1f,0f],[0f,3f],.2f);
    assert(abs(descriptorCosine(a,b)-.8)<1e-5);
}

/// Keep five recent, reliable observations for one track. X is distance to the edge.
struct IdentityMemory {
    private struct Entry {float[] feature;double quality;int frame;}
    private Entry[] items;
    int keepRecent;
    void observe(int frame,PersonObservation p){
        enforce(p.height>0&&p.embedding.length&&isFinite(p.confidence));
        double agreement=0;
        foreach(ref item;items){
            enforce(frame>=item.frame&&p.embedding.length==item.feature.length);
            agreement+=descriptorCosine(p.embedding,item.feature);
        }
        if(items.length)agreement/=items.length;
        double quality=.5*p.confidence+.3*min(1.,max(0.,p.x/(.35*p.height)))+.2*agreement;
        items~=Entry(p.embedding.dup,quality,frame);
        if(items.length>5){
            size_t drop;
            enforce(keepRecent>=0&&keepRecent<5);
            foreach(i,item;items[0..$-keepRecent])
                if(item.quality+.018*item.frame<items[drop].quality+.018*items[drop].frame)drop=i;
            items[drop..$-1]=items[drop+1..$].dup;
            items.length--;
        }
    }
    float[][] references(){
        float[][] result;
        foreach(item;items)result~=item.feature;
        return result;
    }
}
unittest{
    IdentityMemory m;
    foreach(i;0..5)m.observe(i,PersonObservation(40,40,60,.99f,[1f,0f]));
    m.observe(5,PersonObservation(0,40,60,.3f,[0f,1f]));
    auto refs=m.references();
    assert(refs.length==5&&refs[$-1][0]==1);
}

/// Cosine score for oldest-to-newest descriptors, with exponential recency.
double recentAppearance(const(float)[] query,const(float[])[] history,double decay){
    import kiriscope.sequence : descriptorCosine;
    import std.exception : enforce;
    enforce(history.length>0&&decay>=0&&decay<=1);
    double sum=0,mass=0;
    foreach(v;history){
        enforce(v.length==query.length);
        sum=sum*decay+descriptorCosine(query,v);
        mass=mass*decay+1;
    }
    return sum/mass;
}
unittest{
    float[][] h=[[0f,1f],[1f,0f]];
    assert(recentAppearance(h[1],h,1)==.5);
    assert(recentAppearance(h[1],h,0)==1);
}

/// Return the newest consecutive slice ending before the withheld interval.
float[][] archivedAppearance(float[][] history,int[] stamps,int now,int gap,int count=5){
    import std.exception : enforce;
    enforce(gap>=0&&count>0&&history.length==stamps.length);
    size_t end=history.length;
    while(end&&long(now)-stamps[end-1]<=gap)--end;
    if(end<count)return null;
    return history[end-count..end];
}
unittest{
    float[][] h=[[0f],[1f],[2f]];
    assert(archivedAppearance(h,[1,3,10],11,7,2)==h[0..2]);
    assert(!archivedAppearance(h,[1,3,10],11,8,2).length);
}

/// Fuse two independent similarity scores. Caller supplies normalized descriptors.
double archiveFusion(double appearance,double color,double colorWeight){
    enforce(colorWeight>=0&&colorWeight<=1&&isFinite(appearance)&&isFinite(color));
    return appearance+(color-appearance)*colorWeight;
}
unittest{
    assert(archiveFusion(.5,1,.25)==.625);
}

/// Blend the latest five observations with the best earlier five-frame view.
/// History ends at the last permitted reference. Never include the withheld gap.
double multiViewAppearance(const(float)[] query,const(float[])[] history,double weight){
    enforce(history.length>=5&&weight>=0&&weight<=1);
    auto latest=recentAppearance(query,history[$-5..$],1);
    double strongest=latest;
    for(size_t i=0;i+5<=history.length-5;i+=5){
        auto candidate=recentAppearance(query,history[i..i+5],1);
        if(candidate>strongest)strongest=candidate;
    }
    return latest+weight*(strongest-latest);
}
unittest{
    float[][] views;
    foreach(i;0..10)views~=i<5?[1f,0f]:[0f,1f];
    assert(multiViewAppearance(views[0],views,.5)==.5);
}

/// Average OSNet query scores over consecutive observations of a new track.
double trackletAppearance(const(float[])[] queries,const(float[])[] history){
    enforce(queries.length>0);
    double total=0;
    foreach(q;queries)total+=recentAppearance(q,history,1);
    return total/queries.length;
}
unittest{
    float[][] q=[[1f,0f],[0f,1f]];
    assert(trackletAppearance(q,q[0..1])==.5);
}

/// Mean of unit vectors. Its length encodes agreement, so do not normalize again.
double[] descriptorMean(const(float[])[] vectors){
    import std.math : sqrt;
    enforce(vectors.length&&vectors[0].length);
    auto result=new double[vectors[0].length];
    result[]=0;
    foreach(v;vectors){
        enforce(v.length==result.length);
        double energy=0;
        foreach(x;v)energy+=double(x)*x;
        enforce(isFinite(energy)&&energy>0);
        double factor=1/(vectors.length*sqrt(energy));
        foreach(i,x;v)result[i]+=factor*x;
    }
    return result;
}

double meanAgreement(const(double)[] a,const(double)[] b){
    enforce(a.length&&a.length==b.length);
    double s=0;
    foreach(i,x;a)s+=x*b[i];
    enforce(isFinite(s));
    return s;
}
unittest{
    float[][] q=[[1f,0f],[0f,2f]],h=[[3f,0f],[0f,4f]];
    assert(meanAgreement(descriptorMean(q),descriptorMean(h))==trackletAppearance(q,h));
}

/// Cosine of pooled descriptors removes the penalty for within-track variation.
double pooledCosine(const(double)[] a,const(double)[] b){
    import std.math : sqrt;
    auto norm=sqrt(meanAgreement(a,a)*meanAgreement(b,b));
    enforce(norm>0&&isFinite(norm));
    return meanAgreement(a,b)/norm;
}
unittest{
    assert(pooledCosine([.5,0.],[.25,0.])==1);
}

/// Track top two scores without knowing the expected identity.
struct IdentityRanking {
    int winner;
    double best=-double.infinity,second=-double.infinity;
    /// Submit one pooled score per distinct positive ID.
    void add(int id,double score){
        enforce(id>0&&isFinite(score));
        if(score>best){second=best;best=score;winner=id;}
        else if(score>second)second=score;
    }
    bool accepted(double threshold=.8,double margin=.08)const{
        return isFinite(second)&&best>=threshold&&best>second&&best-second>=margin;
    }
}
unittest{
    IdentityRanking r;
    r.add(1,.9);r.add(2,.1);
    assert(r.accepted());
    r.add(3,.89);
    assert(!r.accepted());
}

/// Preserve confident early decisions. Extend only when two non-overlapping
/// query groups agree on the winner and pooled evidence clears both gates.
int confirmedIdentity(IdentityRanking early,IdentityRanking later,IdentityRanking pooled,
                      double threshold,double margin){
    if(early.accepted())return early.winner;
    if(early.winner!=later.winner||later.winner!=pooled.winner||
       early.best<=early.second||later.best<=later.second)return 0;
    return pooled.accepted(threshold,margin)?pooled.winner:0;
}
unittest{
    IdentityRanking a,b;
    a.add(1,.79);a.add(2,.72);
    b.add(2,.78);b.add(1,.72);
    assert(confirmedIdentity(a,a,a,.75,.05)==1);
    assert(!confirmedIdentity(a,b,a,.75,.05));
}

/// Experimental frame-count calibration for annotated MOT visibility gaps.
/// Only relax similarity when the two non-overlapping groups agree. Require a
/// larger separation for long gaps. Recalibrate for different rates or models.
int gapIdentity(IdentityRanking early,IdentityRanking later,IdentityRanking pooled,int gap){
    enforce(gap>=0);
    if(gap>=120)return confirmedIdentity(early,later,pooled,.65,.10);
    return confirmedIdentity(early,later,pooled,.8,gap>=60?.04:.08);
}
unittest{
    IdentityRanking a,b;
    a.add(1,.74);a.add(2,.6);
    b.add(1,.7);b.add(2,.62);
    assert(gapIdentity(a,a,a,120)==1&&gapIdentity(a,a,a,60)==0);
    assert(!gapIdentity(a,a,b,120));
}

/// Binary key masks. Interpolate signed Manhattan distance after translation
/// alignment. Both endpoints must be available, so this is a lookahead filter.
ubyte[] interpolateMask(const(ubyte)[] a,const(ubyte)[] b,int w,int h,double t){
    import std.math : round;
    enforce(w>0 && h>0 && w<=int.max/h && a.length==w*h && b.length==a.length && t>=0 && t<=1);
    auto result=new ubyte[a.length];
    if(t==0 || t==1){
        foreach(i,p;t==0?a:b)result[i]=p?255:0;
        return result;
    }
    struct Field {int[] d;double x=0,y=0;long count;}
    Field build(const(ubyte)[] mask){
        Field f;
        f.d=new int[mask.length];
        foreach(y;0..h)foreach(x;0..w){
            int i=y*w+x;
            bool fg=mask[i]!=0;
            if(fg){f.count++;f.x+=x;f.y+=y;}
            int v=fg?min(x+1,y+1,w-x,h-y):1024;
            if(x)v=min(v,fg==(mask[i-1]!=0)?f.d[i-1]+1:1);
            if(y)v=min(v,fg==(mask[i-w]!=0)?f.d[i-w]+1:1);
            f.d[i]=v;
        }
        foreach_reverse(y;0..h)foreach_reverse(x;0..w){
            int i=y*w+x;
            bool fg=mask[i]!=0;
            if(x+1<w)f.d[i]=min(f.d[i],fg==(mask[i+1]!=0)?f.d[i+1]+1:1);
            if(y+1<h)f.d[i]=min(f.d[i],fg==(mask[i+w]!=0)?f.d[i+w]+1:1);
        }
        foreach(i,ref v;f.d)if(!mask[i])v= -v;
        if(f.count){f.x/=f.count;f.y/=f.count;}
        return f;
    }
    auto l=build(a),r=build(b);
    if(!l.count || !r.count)return result;
    int dx=cast(int)round((r.x-l.x)*t),dy=cast(int)round((r.y-l.y)*t);
    int ex=dx-cast(int)round(r.x-l.x),ey=dy-cast(int)round(r.y-l.y);
    int sample(ref Field f,int x,int y){
        return x<0||y<0||x>=w||y>=h?-1:f.d[y*w+x];
    }
    foreach(y;0..h)foreach(x;0..w){
        auto v=(1-t)*sample(l,x-dx,y-dy)+t*sample(r,x-ex,y-ey);
        result[y*w+x]=v>0?255:0;
    }
    return result;
}

unittest {
    import std.exception : assertThrown;
    ubyte[] a=[0,1,0,0,0],b=[0,0,0,255,0];
    assert(interpolateMask(a,b,5,1,0.5)==[0,0,255,0,0]);
    assert(interpolateMask(a,b,5,1,1)==b);
    assert(interpolateMask(a,new ubyte[5],5,1,0.5)==new ubyte[5]);
    assertThrown(interpolateMask(a,b,4,1,0.5));
}

/// Decide before inference from successive RGB8 frames. Select the first
/// frame externally. Always call for the final frame with last=true.
struct MaskCadence {
    double budget=55;
    uint maxGap=4;
    private double accumulated=0;
    private uint gap;
    bool select(const(ubyte)[] prev,const(ubyte)[] curr,int w,int h,bool last=false){
        import std.algorithm : sort;
        import std.math : abs;
        enforce(w>0 && h>0 && w<=int.max/3/h && prev.length==3*w*h &&
                curr.length==prev.length && budget>0 && isFinite(budget) && maxGap);
        double[] changes;
        foreach(by;0..(h+31)/32)foreach(bx;0..(w+31)/32){
            int sum=0,count=0;
            for(int y=by*32;y<min(h,by*32+32);y+=4)
                for(int x=bx*32;x<min(w,bx*32+32);x+=4){
                    int i=3*(y*w+x)+1;
                    sum+=abs(int(curr[i])-prev[i]);count++;
                }
            changes~=double(sum)/count;
        }
        sort(changes);
        double background=changes[$/2];
        double peak=changes[$-1-changes.length/48];
        accumulated+=max(peak-background,background*0.5);
        gap++;
        if(last || gap>=maxGap || accumulated>=budget){
            gap=0;accumulated=0;
            return true;
        }
        return false;
    }
}

unittest {
    MaskCadence cadence;
    auto a=new ubyte[3*33*35],b=a.dup;
    b[]=255;
    foreach(i;0..3)assert(!cadence.select(a,a,33,35));
    assert(cadence.select(a,a,33,35));
    assert(cadence.select(a,b,33,35));
    assert(cadence.select(b,b,33,35,true));
}

/// One instance per persistent object ID. Boxes are half-open pixel bounds.
/// A missing detection or a large displacement requests an immediate key mask.
struct ObjectCadence {
    double budget=60;
    uint maxGap=4;
    private double accumulated=0;
    private uint gap;
    /// Optional tighter gap for small objects (fraction of the frame).
    double smallFraction=0;
    private int[4] prior;
    bool select(const(ubyte)[] prev,const(ubyte)[] curr,int w,int h,
                int[4] box,bool last=false){
        import std.math : abs;
        enforce(w>0 && h>0 && w<=int.max/3/h && prev.length==3*w*h &&
            curr.length==prev.length && budget>0 && isFinite(budget) && maxGap);
        if(box[2]<=box[0]||box[3]<=box[1]){
            prior=typeof(prior).init;accumulated=0;gap=0;return true;
        }
        enforce(box[0]>=0&&box[1]>=0&&box[2]<=w&&box[3]<=h);
        double movement=0;
        if(prior[2]>prior[0]){
            foreach(i;0..4)movement+=abs(box[i]-prior[i])/double(prior[2+i%2]-prior[i%2]);
        }
        prior=box;
        long sum,count;
        for(int y=box[1];y<box[3];y+=4)for(int x=box[0];x<box[2];x+=4){
            int k=(y*w+x)*3+1;
            sum+=abs(int(curr[k])-prev[k]);count++;
        }
        accumulated+=double(sum)/count+35*movement;
        gap++;
        enforce(smallFraction>=0 && smallFraction<=1);
        bool small=(box[2]-box[0])*(box[3]-box[1])<smallFraction*w*h;
        if(last||movement>0.65||gap>=maxGap||(small && gap>=2)||accumulated>=budget){
            accumulated=0;gap=0;return true;
        }
        return false;
    }
}

unittest {
    ObjectCadence a,b;
    auto still=new ubyte[24*8*3],moving=still.dup;
    foreach(y;0..8)moving[y*72..y*72+24]=255;
    assert(a.select(still,moving,24,8,[0,0,8,8]));
    assert(!b.select(still,moving,24,8,[16,0,24,8]));
    assert(b.select(still,moving,24,8,[0,0,0,0]));
    assert(b.select(still,moving,24,8,[16,0,24,8],true));
}
