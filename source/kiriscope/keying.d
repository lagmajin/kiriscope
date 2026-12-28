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
