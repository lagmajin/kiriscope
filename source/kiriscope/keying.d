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
