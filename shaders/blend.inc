// Mode numbers follow StudioBlend. All inputs are straight, normalized RGB.
FN float blendChannel(uint mode,float b,float f){
    switch(mode){
    case 1: case 21: return min(b+f,1.0f);
    case 2: return max(b-f,0.0f);
    case 3: return b*f;
    case 4: return 1-(1-b)*(1-f);
    case 5: return b<0.5f?2*b*f:1-2*(1-b)*(1-f);
    case 6: return min(b,f);
    case 7: return max(b,f);
    case 8: case 22: return f==1?1.0f:min(1.0f,b/(1-f));
    case 9: case 20: return f==0?0.0f:max(0.0f,1-(1-b)/f);
    case 10: return f<0.5f?2*f*b:1-2*(1-f)*(1-b);
    case 11:{
        if(f<0.5f)return b-(1-2*f)*b*(1-b);
        float d=b<=0.25f?((16*b-12)*b+4)*b:sqrt(b);
        return b+(2*f-1)*(d-b);
    }
    case 12: case 23: return abs(b-f);
    case 13: return b+f-2*b*f;
    case 14: return max(b+f-1,0.0f);
    case 15: return min(b/max(f,1e-6f),1.0f);
    case 16: return f<0.5f?min(b,2*f):max(b,2*(f-0.5f));
    case 17: return f<0.5f?(f==0?0.0f:max(1-(1-b)/(2*f),0.0f)):
                          (f==1?1.0f:min(b/(2*(1-f)),1.0f));
    case 18: return studioUnit(b+2*f-1);
    case 19: return b+f>=1?1.0f:0.0f;
    default: return f;
    }
}
struct BlendHSL {float hue,sat,light;};
FN BlendHSL blendHsl(float r,float g,float b){
    float hi=max(r,max(g,b)),lo=min(r,min(g,b)),d=hi-lo;
    BlendHSL v;
    v.light=(hi+lo)*0.5f;
    v.hue=0;v.sat=0;
    if(d>0){
        v.hue=(hi==r?(g-b)/d+(g<b?6.0f:0.0f):hi==g?(b-r)/d+2:(r-g)/d+4)/6;
        v.sat=d/(v.light>0.5f?2-hi-lo:hi+lo);
    }
    return v;
}
FN float blendRgb(BlendHSL v,uint c){
    if(v.sat==0)return v.light;
    float t=v.hue*360/360+(c==0?1.0f/3:c==1?0.0f:-1.0f/3);
    if(t<0)t+=1;
    if(t>1)t-=1;
    float q=v.light<0.5f?v.light*(1+v.sat):v.light+v.sat-v.light*v.sat;
    float p=2*v.light-q;
    if(t<1.0f/6)return p+(q-p)*6*t;
    if(t<0.5f)return q;
    if(t<2.0f/3)return p+(q-p)*(2.0f/3-t)*6;
    return p;
}
