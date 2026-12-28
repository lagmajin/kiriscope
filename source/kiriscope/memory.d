module kiriscope.memory;
import std.algorithm : max,min;
import std.exception : enforce;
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
