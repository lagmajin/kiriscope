#include "blend.inc"
// 64 words of parameters followed by the float RGBA foreground.
// Destination retains the composited background between dispatches.
FN float curveSample(float value){
    uint n=src[8];
    if(n==0)return value;
    float x=TO_FLOAT(src[24]),y=TO_FLOAT(src[25]);
    if(value<=x)return y;
    for(uint j=1;j<n;j++){
        float x1=TO_FLOAT(src[24+2*j]),y1=TO_FLOAT(src[25+2*j]);
        if(value<=x1)return y+(value-x)/(x1-x)*(y1-y);
        x=x1;y=y1;
    }
    return y;
}
FN void residentPixel(uint pos, STUDIO_DST){
    if(pos>=src[0])return;
    uint k=4*pos;
    float s=TO_FLOAT(src[6]);
    if(s==0)return;
    float a=studioUnit(TO_FLOAT(dst[k+3])),alpha=s+a*(1-s);
    float rgb[3];
    for(uint j=0;j<3;j++){
        float v=TO_FLOAT(src[64+k+j]);
        if(src[9]&1u)v=studioUnit(v*TO_FLOAT(src[1+j])*(1+(j==1?0.5f:-0.5f)*TO_FLOAT(src[4]))*TO_FLOAT(src[5]));
        rgb[j]=studioUnit(curveSample(v));
    }
    float lum=0.2126f*rgb[0]+0.7152f*rgb[1]+0.0722f*rgb[2];
    float low=1-studioUnit(lum*2),high=studioUnit((lum-0.5f)*2);
    low*=low;high*=high;
    for(uint c=0;c<3;c++){
        float f=rgb[c];
        if(src[9]&2u){
            f+=TO_FLOAT(src[10+c])*low;
            float gamma=TO_FLOAT(src[13+c]);
            if(gamma!=1)f=pow(studioUnit(f),1.0f/gamma);
            f*=1+TO_FLOAT(src[16+c])*high;
            float sat=TO_FLOAT(src[19]),contrast=TO_FLOAT(src[20]);
            if(sat!=1)f=lum+(f-lum)*sat;
            if(contrast!=1)f=(f-0.5f)*contrast+0.5f;
            f=studioUnit(f+TO_FLOAT(src[21]));
        }
        rgb[c]=f;
    }
    uint mode=src[7];
    if(mode>=30){
        float factor=s;
        if(mode==31||mode==33)factor=studioUnit(s*(0.2126f*rgb[0]+0.7152f*rgb[1]+0.0722f*rgb[2]));
        if(mode>=32)factor=1-factor;
        dst[k+3]=TO_UINT(studioUnit(a*factor));
        return;
    }
    BlendHSL combined;
    combined.hue=0;combined.sat=0;combined.light=0;
    if(mode>=24 && mode<=27){
        combined=blendHsl(TO_FLOAT(dst[k]),TO_FLOAT(dst[k+1]),TO_FLOAT(dst[k+2]));
        BlendHSL upper=blendHsl(rgb[0],rgb[1],rgb[2]);
        if(mode==24||mode==26)combined.hue=upper.hue;
        if(mode==25||mode==26)combined.sat=upper.sat;
        if(mode==27)combined.light=upper.light;
    }
    for(uint c=0;c<3;c++){
        float b=TO_FLOAT(dst[k+c]),f=rgb[c];
        float m=mode>=24 && mode<=27?blendRgb(combined,c):blendChannel(mode,b,f);
        float p=b*a*(1-s)+(studioUnit(m)*a+f*(1-a))*s;
        dst[k+c]=TO_UINT(alpha<=1e-6f?0.0f:studioUnit(p/alpha));
    }
    dst[k+3]=TO_UINT(alpha<=1e-6f?0.0f:alpha);
}
