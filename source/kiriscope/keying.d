module kiriscope.keying;
import std.algorithm : clamp,max,min;
import std.exception : enforce;

alias KeyRGB=float[3];
struct KeySample {
    KeyRGB premultiplied;
    float alpha;
}

/// Input and screen must share a color space and use normalized components.
KeySample greenKey(KeyRGB pixel,KeyRGB screen,float despill=0,float black=0,float white=1){
    enforce(black>=0&&black<white&&white<=1&&despill>=0&&despill<=1,"Invalid key settings");
    foreach(c;0..3)enforce(pixel[c]>=0&&pixel[c]<=1&&screen[c]>=0&&screen[c]<=1,"Invalid RGB");
    float range=screen[1]-max(screen[0],screen[2]);
    enforce(range>.01f,"Screen is not green dominant");
    float raw=1-(pixel[1]-max(pixel[0],pixel[2]))/range;
    float alpha=clamp((raw-black)/(white-black),0f,1f);
    KeyRGB fg;
    foreach(c;0..3)fg[c]=clamp(pixel[c]-(1-alpha)*screen[c],0f,alpha);
    fg[1]-=despill*max(0f,fg[1]-max(fg[0],fg[2]));
    return KeySample(fg,alpha);
}

unittest {
    import std.exception : assertThrown;
    KeyRGB g=[0,1,0];
    auto z=greenKey(g,g);
    assert(z.alpha==0&&z.premultiplied==[0f,0f,0f]);
    auto v=greenKey([.25f,.75f,.25f],g);
    assert(v.alpha==.5f&&v.premultiplied==[.25f,.25f,.25f]);
    assertThrown(greenKey(g,[0,0,1]));
}

/// Project a pixel onto the color segment between two local alpha samples.
float projectAlpha(float a, KeyRGB pixel, float lo, KeyRGB low, float hi, KeyRGB high){
    enforce(0<=lo&&lo<=a&&a<=hi&&hi<=1,"Invalid alpha interval");
    if(a==0||a==1||hi-lo<.2f)return a;
    float dot=0,len=0;
    foreach(c;0..3){
        float delta=high[c]-low[c];
        dot+=(pixel[c]-low[c])*delta;
        len+=delta*delta;
    }
    if(len<.0064f)return a;
    float target=lo+(hi-lo)*clamp(dot/len,0f,1f);
    return clamp(target,max(lo,a-.2f),min(hi,a+.2f));
}

unittest {
    KeyRGB low=[0,0,0],high=[1,1,1];
    assert(projectAlpha(.6f,[.5f,.5f,.5f],0,low,1,high)==.5f);
    assert(projectAlpha(.6f,high,0,low,1,low)==.6f);
    assert(projectAlpha(0,high,0,low,1,high)==0);
}

/// Screen ranging from green to cyan. Distances are normalized RGB differences.
float cyanGreenAlpha(KeyRGB pixel, float low=.05f, float high=.25f){
    enforce(0<=low&&low<high&&high<=1,"Invalid key ramp");
    foreach(v;pixel)enforce(v>=0&&v<=1,"Invalid pixel");
    float signal=min(pixel[1]-pixel[0],pixel[1]-pixel[2]+.25f);
    return 1-clamp((signal-low)/(high-low),0f,1f);
}
unittest {
    assert(cyanGreenAlpha([0,1,1])==0);
    assert(cyanGreenAlpha([1,1,1])==1);
    assert(cyanGreenAlpha([0,0,1])==1);
}

/// Minimum opacity compatible with a known plate and a bounded foreground.
float plateOpacity(KeyRGB pixel,KeyRGB background){
    float a=0;
    foreach(c;0..3){
        float v=pixel[c],b=background[c];
        enforce(v>=0&&v<=1&&b>=0&&b<=1,"Invalid color");
        if(v<b)a=max(a,(b-v)/b);
        if(v>b)a=max(a,(v-b)/(1-b));
    }
    return a;
}
unittest {
    assert(plateOpacity([0,1,0],[0,1,0])==0);
    assert(plateOpacity([.5f,.5f,0],[0,1,0])==.5f);
    assert(plateOpacity([1,0,1],[0,1,0])==1);
}

/// Suppress small fluctuations and reset on a color or matte transition.
float stableKey(float alpha,float previous,KeyRGB rgb,KeyRGB prior){
    import std.math : abs;
    if(abs(alpha-previous)>.16f)return alpha;
    foreach(c;0..3)if(abs(rgb[c]-prior[c])>.06f)return alpha;
    return .35f*alpha+.65f*previous;
}
unittest {
    KeyRGB p=[0,1,0];
    assert(stableKey(1,0,p,p)==1);
    assert(stableKey(.1f,0,p,p)<.1f);
}

/// Conservative bound when one of several candidate background pixels is correct.
float robustOpacity(KeyRGB pixel,const(KeyRGB)[] plates){
    enforce(plates.length>0,"Missing background");
    float bound=1;
    foreach(b;plates)bound=min(bound,plateOpacity(pixel,b));
    return bound;
}
unittest {
    KeyRGB[] plates=[[0f,0f,0f],[1f,1f,1f]];
    assert(robustOpacity([1,1,1],plates)==0);
    assert(robustOpacity([.5f,.5f,.5f],plates)==.5f);
}

struct PlateOffset { int x,y; }

/// Match a rectangle in packed RGB8. Ties prefer the smallest displacement.
PlateOffset matchPlate(const(ubyte)[] current,const(ubyte)[] reference,int width,
    int x,int y,int w,int h,int radius,int step=1){
    import std.math : abs;
    enforce(width>0&&current.length==reference.length&&current.length<=int.max&&
        current.length%(3L*width)==0&&radius>=0&&step>0&&w>0&&h>0&&
        x>=radius&&y>=radius&&long(x)+w+radius<=width&&
        long(y)+h+radius<=current.length/(3L*width),"Invalid search area");
    PlateOffset best;
    long cost=long.max;
    foreach(dy;-radius..radius+1)foreach(dx;-radius..radius+1){
        long sum=0;
        for(long v=y;v<y+h;v+=step)for(long u=x;u<x+w;u+=step){
            auto i=3*(v*width+u),j=i+3L*(dy*width+dx);
            foreach(c;0..3)sum+=abs(int(current[i+c])-reference[j+c]);
        }
        if(sum<cost||(sum==cost&&abs(dx)+abs(dy)<abs(best.x)+abs(best.y))){
            cost=sum;best=PlateOffset(dx,dy);
        }
    }
    return best;
}
unittest {
    ubyte[75] a,b;
    assert(matchPlate(a,b,5,1,1,3,3,1)==PlateOffset());
    a[36]=255;b[39]=255;
    assert(matchPlate(a,b,5,1,1,3,3,1)==PlateOffset(1,0));
}

/// Bilinear sample in pixel coordinates, clamped at the image border.
float samplePlane(T)(const(T)[] data,int width,float x,float y,int stride=1,int channel=0){
    enforce(width>0&&stride>0&&channel>=0&&channel<stride&&data.length&&data.length<=int.max&&
        data.length%(long(width)*stride)==0&&x==x&&y==y,"Invalid raster");
    int height=cast(int)data.length/width/stride;
    x=clamp(x,0f,float(width-1));y=clamp(y,0f,float(height-1));
    int u=cast(int)x,v=cast(int)y;
    int i=(v*width+u)*stride+channel,j=i+(v+1<height?width*stride:0);
    int s=u+1<width?stride:0;
    float a=x-u,b=y-v;
    return (1-b)*((1-a)*data[i]+a*data[i+s])+b*((1-a)*data[j]+a*data[j+s]);
}

struct FractionalOffset {float x,y;}
/// Refine an integer match on a half-pixel lattice.
FractionalOffset halfPlate(const(ubyte)[] current,const(ubyte)[] reference,int width,
    int x,int y,int w,int h,PlateOffset seed){
    return refinePlate(current,reference,width,x,y,w,h,FractionalOffset(seed.x,seed.y),.5f);
}

FractionalOffset refinePlate(const(ubyte)[] current,const(ubyte)[] reference,int width,
    int x,int y,int w,int h,FractionalOffset seed,float spacing){
    enforce(spacing>0&&spacing<=1,"Invalid refinement spacing");
    import std.math : abs;
    enforce(width>0&&current.length==reference.length&&current.length<=int.max&&
        current.length%(3L*width)==0&&x>=0&&y>=0&&w>0&&h>0&&long(x)+w<=width&&
        long(y)+h<=current.length/(3L*width),"Invalid block");
    float best=float.max;
    auto result=FractionalOffset(seed.x,seed.y);
    foreach(dy;[0,-1,1])foreach(dx;[0,-1,1]){
        float a=seed.x+dx*spacing,b=seed.y+dy*spacing,cost=0;
        for(int v=y;v<y+h;v+=2)for(int u=x;u<x+w;u+=2)
            foreach(c;0..3)cost+=abs(current[3*(v*width+u)+c]-samplePlane(reference,width,u+a,v+b,3,c));
        if(cost<best){best=cost;result=FractionalOffset(a,b);}
    }
    return result;
}
unittest {
    float[] s=[0,2,4,6];
    assert(samplePlane(s,2,.5f,.5f)==3);
    ubyte[48] a,b;
    foreach(i;0..16){a[i*3]=cast(ubyte)(2*i+1);b[i*3]=cast(ubyte)(2*i);}
    assert(refinePlate(a,b,4,0,0,3,3,FractionalOffset(.25f,0),.25f).x==.5f);
    assert(halfPlate(a,b,4,0,0,3,3,PlateOffset()).x==.5f);
}

/// Centered similarity, angle in degrees, mapping current coordinates to plate.
struct PlateTransform {
    float a=1,b=0;
    static PlateTransform make(float degrees,float scale){
        import std.math : sin,cos,PI,isFinite;
        enforce(scale>0&&isFinite(scale)&&isFinite(degrees),"Invalid transform");
        auto r=degrees*PI/180;
        return PlateTransform(cast(float)(scale*cos(r)),cast(float)(scale*sin(r)));
    }
    FractionalOffset map(int width,int height,int x,int y)const{
        float cx=(width-1)*.5f,cy=(height-1)*.5f;
        return FractionalOffset(cx+a*(x-cx)-b*(y-cy),cy+b*(x-cx)+a*(y-cy));
    }
}
size_t registerPlate(const(ubyte)[] img,const(ubyte)[] plate,int width,
    const(PlateTransform)[] candidates,int step=12){
    import std.math : abs;
    enforce(width>0&&img.length==plate.length&&img.length>0&&img.length<=int.max&&
        img.length%(3L*width)==0&&candidates.length&&step>0,"Invalid registration");
    int h=cast(int)img.length/3/width;
    double minCost=double.max;
    size_t index;
    foreach(k,m;candidates){
        double cost=0;
        for(long y=0;y<h;y+=step)for(long x=0;x<width;x+=step){
            auto p=m.map(width,h,cast(int)x,cast(int)y);
            foreach(c;0..3)cost+=abs(img[(y*width+x)*3+c]-samplePlane(plate,width,p.x,p.y,3,c));
        }
        if(cost<minCost){minCost=cost;index=k;}
    }
    return index;
}
unittest {
    auto p=PlateTransform.make(90,2).map(7,7,4,3);
    assert(p.x==3&&p.y==5);
    ubyte[75] a;
    a[0]=255;
    assert(registerPlate(a,a,5,[PlateTransform.make(90,1),PlateTransform()],1)==1);
}


/// Per-channel envelope of plausible background colors.
float envelopeOpacity(KeyRGB pixel, const(KeyRGB)[] candidates){
    enforce(candidates.length>0,"Missing background");
    KeyRGB lo=[1,1,1],hi=[0,0,0],nearest;
    foreach(b;candidates)foreach(c;0..3){
        enforce(b[c]>=0&&b[c]<=1,"Invalid background");
        lo[c]=min(lo[c],b[c]);hi[c]=max(hi[c],b[c]);
    }
    foreach(c;0..3)nearest[c]=clamp(pixel[c],lo[c],hi[c]);
    return plateOpacity(pixel,nearest);
}
unittest {
    KeyRGB[] colors=[[.2f,.8f,0f],[.8f,.2f,0f]];
    assert(envelopeOpacity([.5f,.5f,0],colors)==0);
    assert(envelopeOpacity([.5f,.5f,1],colors)==1);
}
