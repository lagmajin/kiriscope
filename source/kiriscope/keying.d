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

/// Half-resolution RGB8 level with rounded 2x2 box averages.
ubyte[] halfRGB(const(ubyte)[] rgb,int width){
    enforce(width>=2&&width%2==0&&rgb.length&&rgb.length<=int.max&&rgb.length%(6L*width)==0,"Expected even dimensions");
    auto level=new ubyte[rgb.length/4];
    foreach(i,ref v;level){
        auto p=i/3;
        auto j=6*(p/(width/2)*width+p%(width/2))+i%3;
        v=cast(ubyte)((rgb[j]+rgb[j+3]+rgb[j+3*width]+rgb[j+3*width+3]+2)/4);
    }
    return level;
}
unittest {
    ubyte[] data=[0,1,2,2,3,4,4,5,6,6,7,8];
    assert(halfRGB(data,2)==[3,4,5]);
}

/// Compare candidate offsets at native resolution, including unsampled pixels.
FractionalOffset chooseOffset(const(ubyte)[] current,const(ubyte)[] reference,int width,
    int x,int y,int w,int h,const(FractionalOffset)[] candidates){
    import std.math : abs;
    enforce(candidates.length&&width>0&&current.length==reference.length&&current.length<=int.max&&
        current.length%(3L*width)==0&&x>=0&&y>=0&&w>0&&h>0&&long(x)+w<=width&&
        long(y)+h<=current.length/(3L*width),"Invalid offset comparison");
    double best=double.max;
    FractionalOffset result;
    foreach(d;candidates){
        double cost=0;
        foreach(v;y..y+h)foreach(u;x..x+w)foreach(c;0..3)
            cost+=abs(current[3*(v*width+u)+c]-samplePlane(reference,width,u+d.x,v+d.y,3,c));
        if(cost<best){best=cost;result=d;}
    }
    return result;
}
unittest {
    ubyte[] a=[0,0,0,255,255,255];
    assert(chooseOffset(a,a,2,0,0,1,1,[FractionalOffset(1,0),FractionalOffset(0,0)]).x==0);
}

/// Separable Catmull-Rom, clamped to the central four pixels to limit overshoot.
KeyRGB cubicPlate(const(ubyte)[] plate,int width,float x,float y){
    import std.math : isFinite;
    enforce(width>0&&plate.length&&plate.length<=int.max&&plate.length%(3L*width)==0&&
        isFinite(x)&&isFinite(y),"Invalid RGB plate");
    int height=cast(int)plate.length/width/3;
    x=clamp(x,0f,float(width-1));y=clamp(y,0f,float(height-1));
    int u=cast(int)x,v=cast(int)y;
    static float cubic(float[4] p,float t){
        return p[1]+.5f*t*((p[2]-p[0])+t*((2*p[0]-5*p[1]+4*p[2]-p[3])+
            t*(3*(p[1]-p[2])+p[3]-p[0])));
    }
    KeyRGB result;
    foreach(c;0..3){
        float[4] rows;
        float lo=255,hi=0;
        foreach(j;0..4){
            float[4] line;
            foreach(i;0..4){
                int idx=clamp(v+j-1,0,height-1)*width+clamp(u+i-1,0,width-1);
                line[i]=plate[3*idx+c];
                if(i>=1&&i<=2&&j>=1&&j<=2){lo=min(lo,line[i]);hi=max(hi,line[i]);}
            }
            rows[j]=cubic(line,x-u);
        }
        result[c]=clamp(cubic(rows,y-v),lo,hi)/255f;
    }
    return result;
}
unittest {
    ubyte[] rgb=[0,255,0,255,0,255];
    assert(cubicPlate(rgb,2,.5f,0)==[.5f,.5f,.5f]);
    assert(cubicPlate(rgb,2,1,0)==[1f,0f,1f]);
}

/// Refine an 8x8 RGB block from precomputed half levels, optionally comparing a local match.
FractionalOffset pyramidOffset(const(ubyte)[] img,const(ubyte)[] reference,
    const(ubyte)[] small,const(ubyte)[] previous,int width,int x,int y,bool compareLocal=true){
    enforce(width>=24&&width%2==0&&x%2==0&&y%2==0&&
        img.length==reference.length&&img.length%4==0&&small.length==img.length/4,
        "Invalid pyramid");
    auto seed=matchPlate(small,previous,width/2,x/2,y/2,4,4,4);
    auto fine=FractionalOffset(seed.x*2,seed.y*2);
    foreach(step;[1f,.5f,.25f])fine=refinePlate(img,reference,width,x,y,8,8,fine,step);
    if(!compareLocal)return fine;
    auto local=matchPlate(img,reference,width,x,y,8,8,4,2);
    auto half=halfPlate(img,reference,width,x,y,8,8,local);
    FractionalOffset[2] candidates=[refinePlate(img,reference,width,x,y,8,8,half,.25f),fine];
    return chooseOffset(img,reference,width,x,y,8,8,candidates[]);
}
unittest {
    ubyte[24*24*3] img;
    auto level=halfRGB(img[],24);
    assert(pyramidOffset(img[],img[],level,level,24,8,8)==FractionalOffset(0,0));
}

/// Subtract the estimated observation uncertainty before dividing by channel headroom.
float uncertainOpacity(KeyRGB pixel,KeyRGB plate,KeyRGB error){
    float bound=0;
    foreach(c;0..3){
        float p=pixel[c],b=plate[c],e=error[c];
        enforce(p>=0&&p<=1&&b>=0&&b<=1&&e>=0,"Invalid color interval");
        if(p>b+e)bound=max(bound,(p-b-e)/(1-b));
        if(p<b-e)bound=max(bound,(b-p-e)/b);
    }
    return bound;
}
unittest {
    KeyRGB p=[1,0,0],b=[.999f,0,0];
    assert(uncertainOpacity(p,b,[.002f,0,0])==0);
    assert(uncertainOpacity(p,b,[0,0,0])==plateOpacity(p,b));
}

/// Regularized color projection with a soft prior and rejection of inconsistent colors.
float restoreAlpha(float prior,KeyRGB observed,KeyRGB background,KeyRGB foreground){
    import std.math : abs;
    enforce(prior>=0&&prior<=1,"Invalid opacity");
    float dot=0,energy=0;
    foreach(c;0..3){
        float d=foreground[c]-background[c];
        dot+=(observed[c]-background[c])*d;
        energy+=d*d;
    }
    if(energy<.02f)return prior;
    float fit=clamp(dot/energy,0f,1f),residual=0;
    foreach(c;0..3)residual=max(residual,abs(observed[c]-background[c]-fit*(foreground[c]-background[c])));
    float trust=clamp(1-residual/.05f,0f,1f)*energy/(energy+.03f);
    return prior+trust*clamp(fit-prior,-.25f,.25f);
}
unittest {
    KeyRGB b=[0,0,0],f=[1,1,1];
    assert(restoreAlpha(.4f,[.5f,.5f,.5f],b,f)>.49f);
    assert(restoreAlpha(.4f,[0,1,0],b,f)==.4f);
    assert(restoreAlpha(.4f,b,b,b)==.4f);
}

/// Initial opacity from distances to known background and foreground in a trimap.
float trimapPrior(float backgroundDistance,float foregroundDistance){
    import std.math : isFinite;
    enforce(backgroundDistance>=0&&foregroundDistance>=0&&isFinite(backgroundDistance+foregroundDistance),
        "Invalid seed distances");
    float sum=backgroundDistance+foregroundDistance;
    return sum>0?backgroundDistance/sum:.5f;
}
unittest {
    assert(trimapPrior(0,1)==0&&trimapPrior(1,0)==1);
    assert(trimapPrior(0,0)==.5f);
}

/// Effective transmission and refractive offset for an 8x8 block in normalized RGB.
struct RefractedBlock {
    int dx,dy;
    float transmission=1;
}
RefractedBlock fitRefraction(const(KeyRGB)[] obs,const(KeyRGB)[] plate,int width,
    int x,int y,int radius,bool evenGrid=false){
    enforce(width>0&&obs.length==plate.length&&obs.length<=int.max&&obs.length%width==0&&
        radius>=0&&radius<=64&&x>=radius&&y>=radius&&long(x)+8+radius<=width&&
        long(y)+8+radius<=obs.length/width,"Invalid refraction area");
    RefractedBlock result;
    double best=double.max;
    foreach(dy;-radius..radius+1)foreach(dx;-radius..radius+1){
        double dot=0,energy=0;
        for(int v=0;v<8;v+=evenGrid?2:1)for(int u=v%2;u<8;u+=2){
            int i=(y+v)*width+x+u,j=i+dy*width+dx;
            foreach(c;0..3){
                dot+=obs[i][c]*plate[j][c];
                energy+=plate[j][c]*plate[j][c];
            }
        }
        double t=energy>1e-9?clamp(dot/energy,0.,1.):1.;
        double cost=t*(t*energy-2*dot)+.0001*(dx*dx+dy*dy);
        if(cost<best){best=cost;result=RefractedBlock(dx,dy,cast(float)t);}
    }
    return result;
}
unittest {
    KeyRGB[100] a,b;
    foreach(i;0..100){
        b[i]=[float(i%7)/7,float(i%11)/11,1f];
        a[i]=[0f,0f,0f];
    }
    foreach(i;0..99)foreach(c;0..3)a[i][c]=.5f*b[i+1][c];
    auto r=fitRefraction(a,b,10,1,1,1);
    assert(r.dx==1&&r.dy==0&&r.transmission==.5f);
}

/// Predict a non-negative reflected RGB component from four neighboring residuals.
KeyRGB reflectedLight(const(KeyRGB)[] observed,const(KeyRGB)[] transmitted,bool neutral=false){
    enforce(observed.length==4&&transmitted.length==4,"Expected four adjacent samples");
    KeyRGB light=[0,0,0];
    foreach(i;0..4)foreach(c;0..3)light[c]+=.25f*(observed[i][c]-transmitted[i][c]);
    if(neutral)light[]=(light[0]+light[1]+light[2])/3;
    foreach(ref v;light)v=clamp(v,0f,1f);
    return light;
}
unittest {
    KeyRGB[4] a,b;
    foreach(i;0..4){a[i]=[.75f,.25f,.5f];b[i]=[.5f,.5f,.5f];}
    assert(reflectedLight(a,b)==[.25f,0f,0f]);
    assert(reflectedLight(a,b,true)==[0f,0f,0f]);
}

/// Opposite pairs must be ordered left/right, up/down. Preserve thin bright ridges.
KeyRGB ridgeLight(const(KeyRGB)[] obs,const(KeyRGB)[] trans,float gain=.5f){
    enforce(gain>=0&&gain<=1,"Invalid highlight gain");
    import std.algorithm : min,max;
    auto base=reflectedLight(obs,trans);
    float[4] peaks=0;
    foreach(i;0..4)foreach(c;0..3)peaks[i]=max(peaks[i],obs[i][c]-trans[i][c]);
    int a=min(peaks[0],peaks[1])>min(peaks[2],peaks[3])?0:2;
    if(min(peaks[a],peaks[a+1])>.35f)foreach(c;0..3){
        float pair=(obs[a][c]-trans[a][c]+obs[a+1][c]-trans[a+1][c])*.5f;
        base[c]+=gain*max(0f,clamp(pair,0f,1f)-base[c]);
    }
    return base;
}
unittest {
    KeyRGB[4] o,t;
    foreach(i;0..4){o[i]=[0,0,0];t[i]=[0,0,0];}
    o[0]=[1,1,1];
    assert(ridgeLight(o,t)[0]==.25f);
    o[1]=o[0];
    assert(ridgeLight(o,t)[0]==.75f);
}


/// Four axial neighbors followed by the two opposite diagonal pairs.
KeyRGB diagonalLight(const(KeyRGB)[] obs,const(KeyRGB)[] trans,float threshold=.35f){
    import std.algorithm : min,max;
    enforce(obs.length==8&&trans.length==8&&threshold>=0,"Expected eight neighbors and a nonnegative threshold");
    auto light=ridgeLight(obs[0..4],trans[0..4],1);
    foreach(i;[4,6]){
        float a=0,b=0;
        foreach(c;0..3){
            a=max(a,obs[i][c]-trans[i][c]);
            b=max(b,obs[i+1][c]-trans[i+1][c]);
        }
        if(min(a,b)>threshold)foreach(c;0..3){
            float pair=(obs[i][c]-trans[i][c]+obs[i+1][c]-trans[i+1][c])*.5f;
            light[c]=max(light[c],clamp(pair,0f,1f));
        }
    }
    return light;
}
unittest {
    KeyRGB[8] a,b;
    foreach(i;0..8){a[i]=[0,0,0];b[i]=a[i];}
    a[4]=[1,1,1];
    assert(diagonalLight(a,b)[0]==0);
    a[5]=a[4];
    assert(diagonalLight(a,b)[0]==1);
}

/// Linear RGB after alignment. One transmission, three reflected channels per block.
struct GlassLayer {
    float transmission;
    KeyRGB reflection;
    KeyRGB composite(KeyRGB plate) const {
        KeyRGB result;
        foreach(c;0..3)result[c]=clamp(transmission*plate[c]+reflection[c],0f,1f);
        return result;
    }
}
GlassLayer separateGlass(const(KeyRGB)[] observed,const(KeyRGB)[] plate,bool intercept=true){
    enforce(observed.length&&observed.length==plate.length,"Expected aligned samples");
    double[3] x=0,y=0;
    double xy=0,xx=0;
    foreach(i,p;plate)foreach(c;0..3){
        double v=p[c],u=observed[i][c];
        x[c]+=v;y[c]+=u;xy+=v*u;xx+=v*v;
    }
    double n=plate.length;
    if(intercept)foreach(c;0..3){
        xy-=x[c]*y[c]/n;
        xx-=x[c]*x[c]/n;
    }
    if(intercept&&xx<1e-6*n)return separateGlass(observed,plate,false);
    GlassLayer r;
    r.transmission=xx>1e-12?cast(float)clamp(xy/xx,0.,1.):0;
    foreach(c;0..3)r.reflection[c]=intercept?cast(float)clamp((y[c]-r.transmission*x[c])/n,0.,1.):0;
    return r;
}
unittest {
    KeyRGB[2] b=[[0,0,0],[1,1,1]],o=[[.25f,0,0],[.75f,.5f,.5f]];
    auto r=separateGlass(o,b);
    assert(r.transmission==.5f&&r.reflection==o[0]&&r.composite(b[1])==o[1]);
    assert(separateGlass(b[1..2],b[1..2]).transmission==1);
}

/// Estimate transmission from the median slope of disjoint sample pairs.
/// Return the per-pixel positive residual separately to retain narrow highlights.
GlassLayer robustGlass(const(KeyRGB)[] observed,const(KeyRGB)[] plate){
    import std.algorithm : sort;
    enforce(observed.length&&observed.length==plate.length,"Expected aligned samples");
    double[] slopes;
    foreach(i;0..plate.length/2){
        auto j=plate.length-1-i;
        double xy=0,xx=0;
        foreach(c;0..3){
            double d=plate[i][c]-plate[j][c];
            xy+=d*(observed[i][c]-observed[j][c]);xx+=d*d;
        }
        if(xx>1e-5)slopes~=xy/xx;
    }
    if(slopes.length<4)return separateGlass(observed,plate);
    slopes.sort;
    return GlassLayer(cast(float)clamp(slopes[$/2],0.,1.),[0,0,0]);
}
GlassLayer localReflection(float transmission,KeyRGB observation,KeyRGB plate){
    enforce(transmission>=0&&transmission<=1,"Invalid transmission");
    GlassLayer r;
    r.transmission=transmission;
    foreach(c;0..3)r.reflection[c]=clamp(observation[c]-transmission*plate[c],0f,1f);
    return r;
}
unittest {
    KeyRGB[10] b,o;
    foreach(i;0..10){
        float x=i/16f;
        b[i]=[x,x,x];o[i]=[x*.5f,x*.5f,x*.5f];
    }
    o[0][0]=1;
    assert(robustGlass(o,b).transmission==.5f);
    assert(localReflection(.5f,o[0],b[0]).reflection[0]==1);
}

/// Separable triangular window, pixel centers in an 8 by 8 block.
float glassWindow(int x,int y){
    import std.algorithm : min;
    enforce(x>=0&&x<8&&y>=0&&y<8,"Invalid block coordinate");
    return (min(x,7-x)+.5f)*(min(y,7-y)+.5f)/16;
}
unittest {
    foreach(x;0..4)foreach(y;0..4)
        assert(glassWindow(x,y)+glassWindow(x+4,y)+glassWindow(x,y+4)+glassWindow(x+4,y+4)==1);
}

/// Attenuate contributions from blocks across a refractive discontinuity.
float glassAffinity(float t,float referenceT,int dx,int dy,float scale=1){
    enforce(scale>0,"Invalid edge scale");
    float delta=(t-referenceT)/(.06f*scale);
    float motion=(float(dx)*dx+float(dy)*dy)/(9f*scale*scale);
    float a=1+delta*delta+motion;
    return 1/(a*a);
}
unittest {
    assert(glassAffinity(.5f,.5f,0,0)==1);
    assert(glassAffinity(.5f,.7f,0,0)<.01f);
    assert(glassAffinity(.5f,.5f,6,0)<.05f);
}

/// Check if most of an 8x8 aligned block supports one additive reflection color.
bool stableReflection(const(KeyRGB)[] observed,const(KeyRGB)[] plate,float transmission,
                      float tolerance=.005f){
    import std.algorithm : sort;
    import std.math : abs;
    enforce(observed.length==64&&plate.length==64&&tolerance>0,"Expected aligned 8x8 blocks");
    KeyRGB[64] colors;
    foreach(j;0..64)colors[j]=localReflection(transmission,observed[j],plate[j]).reflection;
    KeyRGB center;
    foreach(c;0..3){
        float[64] values;
        foreach(j;0..64)values[j]=colors[j][c];
        values[].sort;
        center[c]=values[32];
    }
    int votes;
    foreach(r;colors)if(abs(r[0]-center[0])+abs(r[1]-center[1])+abs(r[2]-center[2])<tolerance)++votes;
    return votes>=40;
}
unittest {
    KeyRGB[64] o,p;
    foreach(i;0..64){p[i]=[0,0,0];o[i]=[float(i<20),0,0];}
    assert(stableReflection(o,p,1));
    foreach(i;20..32)o[i]=[1,0,0];
    assert(!stableReflection(o,p,1));
}

/// An offset jump is supported if each block explains its own held-out samples better.
/// Each input is a mean absolute prediction error on the same linear RGB scale.
bool refractionBreak(int dx,int dy,float ownA,float otherA,float ownB,float otherB,float margin=.005f){
    enforce(margin>=0&&ownA>=0&&ownB>=0&&otherA>=0&&otherB>=0,"Invalid validation loss");
    return double(dx)*dx+double(dy)*dy>=9&&otherA-ownA>margin&&otherB-ownB>margin;
}
unittest {
    assert(refractionBreak(4,0,.01f,.1f,.02f,.08f));
    assert(!refractionBreak(4,0,.01f,.1f,.08f,.08f));
}

/// Match local color differences, removing a constant additive reflection.
/// Samples the even/even lattice in an 8, 12 or 16 pixel square.
RefractedBlock contrastOffset(const(KeyRGB)[] obs,const(KeyRGB)[] plate,int width,int x,int y,int radius,int size=8){
    enforce((size==8||size==12||size==16)&&width>0&&obs.length==plate.length&&obs.length<=int.max&&obs.length%width==0&&
        radius>=0&&radius<=64&&x>=radius&&y>=radius&&long(x)+size+radius<=width&&
        long(y)+size+radius<=obs.length/width,"Invalid contrast block");
    RefractedBlock result;
    double best=double.max;
    foreach(dy;-radius..radius+1)foreach(dx;-radius..radius+1){
        double cost=0;
        int side=size/2;
        foreach(j;0..side*side-1){
            int i=(y+2*(j/side))*width+x+2*(j%side);
            int h=i+(j%side<side-1?2:2*width);

            double err=0;
            foreach(c;0..3){
                double delta=obs[h][c]-obs[i][c]-.6*(plate[h+dy*width+dx][c]-plate[i+dy*width+dx][c]);
                err+=delta*delta;
            }
            cost+=min(.003,err);
        }
        if(cost<best){best=cost;result=RefractedBlock(dx,dy,.6f);}
    }
    return result;
}
unittest {
    KeyRGB[100] a,b;
    foreach(i;0..100){float z=(i*i%71)/71f;b[i]=[z,z,z];}
    foreach(i;0..99){float z=.6f*b[i+1][0]+.1f;a[i]=[z,z,z];}
    auto r=contrastOffset(a,b,10,1,1,1);
    assert(r.dx==1&&r.dy==0);
}

/// Count nearby edge votes, allowing the boundary to move one block per row.
/// A row contributes at most once even if several candidates are present.
int bentSupport(const(bool)[] votes,int width,int index,bool horizontal,int radius=2){
    enforce(width>0&&votes.length%width==0&&index>=0&&index<votes.length&&
        votes.length<int.max&&radius>=0&&radius<=16,"Invalid edge map");
    int count;
    foreach(t;-radius..radius+1){
        int reach=t==0?0:1;
        foreach(s;-reach..reach+1){
            long x=long(index%width)+(horizontal?t:s),y=long(index/width)+(horizontal?s:t);
            if(x>=0&&x<width&&y>=0&&y<votes.length/width&&votes[y*width+x]){
                ++count;break;
            }
        }
    }
    return count;
}
unittest {
    bool[25] v;v[6]=v[12]=v[18]=true;
    assert(bentSupport(v,5,12,false)==3);
    assert(bentSupport(v,5,0,true)==1);
}

/// Indices of stable, distinct masks. Levels are 0..3, foreground starts at 2.
/// minHeight and maxAspect are optional priors in image-relative coordinates.
int[] distinctMasks(const(ubyte)[] levels,int width,int height,float minHeight=0,
                    float maxAspect=10,float stability=.75f,float containment=.75f){
    import std.algorithm : sort;
    enforce(width>0&&height>0&&long(width)*height<=int.max&&levels.length%(long(width)*height)==0&&
        levels.length<=int.max&&minHeight>=0&&maxAspect>0&&stability>=0&&stability<=1&&
        containment>0&&containment<=1,"Invalid segmentation proposals");
    int n=width*height;
    struct Candidate {int index,area;double score;}
    Candidate[] ranked,chosen;
    foreach(j;0..cast(int)levels.length/n){
        int l=width,r=-1,t=height,b=-1,area,lo,hi;
        foreach(i,v;levels[j*n..(j+1)*n]){
            lo+=v>0;hi+=v>=3;
            if(v<2)continue;
            ++area;
            int x=cast(int)i%width,y=cast(int)i/width;
            l=min(l,x);r=max(r,x);t=min(t,y);b=max(b,y);
        }
        if(!area||area<.008*n||area>.55*n||hi<stability*lo||
            b-t+1<minHeight*height||(r-l+1)*double(height)>maxAspect*(b-t+1)*double(width))continue;
        ranked~=Candidate(j,area,double(hi)/lo+.1*area/n);
    }
    ranked.sort!((a,b)=>a.score>b.score);
    int[] result;
    foreach(c;ranked){
        bool duplicate;
        foreach(p;chosen){
            int overlapCount;
            foreach(i;0..n)overlapCount+=levels[c.index*n+i]>=2&&levels[p.index*n+i]>=2;
            if(overlapCount>=containment*min(c.area,p.area)){duplicate=true;break;}
        }
        if(!duplicate){chosen~=c;result~=c.index;}
    }
    return result;
}
unittest {
    ubyte[] m=[3,0,0,0,3,0,0,0,0,0,0,3];
    assert(distinctMasks(m,2,2).length==2);
    assert(!distinctMasks(m,2,2,.8f).length);
}


/// Return the most frequent offset across three scales; fall back to the finest.
RefractedBlock scaleConsensus(RefractedBlock[3] offsets){
    if(offsets[1].dx==offsets[2].dx&&offsets[1].dy==offsets[2].dy)return offsets[1];
    return offsets[0];
}
unittest {
    auto a=RefractedBlock(1,2),b=RefractedBlock(3,4);
    assert(scaleConsensus([a,b,b])==b&&scaleConsensus([a,a,b])==a);
}

/// Score a detector box by agreement with a motion-warped mask.
float boxSupport(const(ubyte)[] mask,int width,int x0,int y0,int x1,int y1,float score){
    enforce(width>0&&mask.length%width==0&&mask.length<int.max&&score>=0&&score<=1&&
        x0>=0&&y0>=0&&x1<=width&&y1<=mask.length/width&&x0<x1&&y0<y1,"Invalid detector box");
    int area,hit;
    foreach(i,v;mask)if(v){
        ++area;
        hit+=i%width>=x0&&i%width<x1&&i/width>=y0&&i/width<y1;
    }
    if(!area)return score;
    return .25f*score+.75f*hit/((x1-x0)*(y1-y0)+area-hit);
}
unittest {
    ubyte[] m=[1,1,0,0];
    assert(boxSupport(m,4,0,0,2,1,.6f)>boxSupport(m,4,2,0,4,1,.9f));
}


/// Require overlap across scales or a longer curved contour around a supported center.
bool multiscaleEdge(int scaleVotes,int contourVotes){
    enforce(scaleVotes>=0&&scaleVotes<=3&&contourVotes>=0,"Invalid evidence count");
    return scaleVotes>0&&contourVotes>=2&&(scaleVotes>=2||contourVotes>=3);
}
unittest {
    assert(multiscaleEdge(1,3)&&multiscaleEdge(2,2));
    assert(!multiscaleEdge(1,2)&&!multiscaleEdge(3,1)&&!multiscaleEdge(0,4));
}

/// Refit both offsets against today's plate before carrying forward an old offset.
RefractedBlock glassHistory(RefractedBlock current,RefractedBlock prior,float errorNow,float errorOld,
                            float weight=.6f){
    import std.math : abs;
    enforce(errorNow>=0&&errorOld>=0&&weight>=0&&weight<=1,"Invalid glass history");
    if(errorOld>errorNow+.002f)return current;
    if(abs(prior.transmission-current.transmission)<.12f)
        prior.transmission=weight*prior.transmission+(1-weight)*current.transmission;
    return prior;
}
unittest {
    auto a=RefractedBlock(2,0,.5f),b=RefractedBlock(-2,0,.55f);
    assert(glassHistory(a,b,.01f,.1f)==a);
    assert(glassHistory(a,b,.02f,.01f).dx== -2);
}

/// Combine per-scale contour votes without requiring a perfect center at two scales.
bool recoverEdge(int center,int nearby,int combined,int minimum=4){
    enforce(center>=0&&center<=3&&nearby>=0&&combined>=0&&minimum>0,"Invalid evidence");
    return center>0&&(center>=2||nearby>=3||combined>=minimum);
}
unittest {
    assert(recoverEdge(1,2,4)&&!recoverEdge(1,2,3)&&!recoverEdge(0,4,9));
}
/// Fuse an aligned reflection only on the same refracted ray.
GlassLayer stabilizeGlass(GlassLayer now,GlassLayer past,int dx,int dy){
    import std.math : abs;
    if(dx||dy)return now;
    float diff=0;
    foreach(c;0..3)diff+=abs(now.reflection[c]-past.reflection[c]);
    if(!(diff<.06f&&abs(now.transmission-past.transmission)<.15f))return now;
    float w=.6f*(1-diff/.06f);
    now.transmission+=w*(past.transmission-now.transmission);
    foreach(c;0..3)now.reflection[c]+=w*(past.reflection[c]-now.reflection[c]);
    return now;
}
unittest{
    auto a=GlassLayer(.5f,[0f,0f,0f]),b=GlassLayer(.6f,[0f,0f,0f]);
    assert(stabilizeGlass(a,b,0,0).transmission>.5f);
    assert(stabilizeGlass(a,b,1,0)==a);
}
/// Project observed RGB onto the local background-to-foreground segment.
float strandOpacity(KeyRGB pixel,KeyRGB plate,KeyRGB foreground,float fallback,bool liftOnly=true){
    import std.algorithm : clamp;
    float dot=0,norm=0;
    foreach(c;0..3){
        float d=foreground[c]-plate[c];
        dot+=(pixel[c]-plate[c])*d;
        norm+=d*d;
    }
    if(norm<.03f)return fallback;
    float a=clamp(dot/norm,0f,1f),err=0;
    foreach(c;0..3){
        float e=pixel[c]-plate[c]-a*(foreground[c]-plate[c]);
        err+=e*e;
    }
    if(liftOnly&&a<fallback)return fallback;
    return fallback+(a-fallback)*clamp(1-err/.006f,0f,1f);
}
unittest{
    KeyRGB b=[0f,0f,0f],f=[1f,1f,1f],p=[.5f,.5f,.5f];
    assert(strandOpacity(p,b,f,.8f)==.8f);
    assert(strandOpacity(p,b,f,0)==.5f&&strandOpacity(p,b,b,.2f)==.2f);
}
/// Fit linear reflected radiance after a checkerboard refraction search.
GlassLayer fitGlassPatch(const(KeyRGB)[] obs,const(KeyRGB)[] plate,int w,
    int x,int y,RefractedBlock ray){
    enforce(w>=8&&obs.length==plate.length&&obs.length<=int.max&&obs.length%w==0);
    foreach(q;[long(x),long(x)+ray.dx])enforce(q>=0&&q+8<=w);
    foreach(q;[long(y),long(y)+ray.dy])enforce(q>=0&&q+8<=obs.length/w);
    KeyRGB[32] a,b;
    foreach(j;0..32){
        int i=(y+j/4)*w+x+2*(j%4)+(j/4)%2;
        a[j]=obs[i];b[j]=plate[i+ray.dy*w+ray.dx];
    }
    return separateGlass(a,b);
}
unittest{
    KeyRGB[64] a,b;
    foreach(i;0..64){
        b[i][]=float(i)/64;
        a[i][]=float(i)/128+.1f;
    }
    auto g=fitGlassPatch(a,b,8,0,0,RefractedBlock(0,0,1));
    assert(g.transmission>.49f&&g.transmission<.51f);
}
/// Suppress small matte oscillations only when both color and alpha agree.
float steadyStrand(float now,float past,KeyRGB pixel,KeyRGB previous){
    import std.math : abs;
    float d=0;
    foreach(c;0..3)d+=abs(pixel[c]-previous[c]);
    if(!(d<.06f&&abs(now-past)<.12f))return now;
    return now+.65f*(1-d/.06f)*(past-now);
}
unittest{
    KeyRGB a=[0f,0f,0f];
    assert(steadyStrand(.55f,.5f,a,a)<.55f);
    assert(steadyStrand(.9f,.5f,a,a)==.9f);
}
/// Filter only the nonnegative detail above the plate/matte lower bound.
float steadyStrandDetail(float now,float lower,ref float history,KeyRGB pixel,KeyRGB previous){
    import std.algorithm : min,max;
    history=steadyStrand(max(0f,now-lower),history,pixel,previous);
    return min(1f,lower+history);
}
unittest{
    float history=.04f;
    KeyRGB p=[0f,0f,0f];
    assert(steadyStrandDetail(.9f,.9f,history,p,p)>.9f);
    assert(steadyStrandDetail(1f,1f,history,p,p)==1);
}
/// Choose an additive reflection term using separate validation pixels.
bool preferReflection(GlassLayer simple,GlassLayer rich,const(KeyRGB)[] obs,const(KeyRGB)[] plate){
    import std.math : abs;
    enforce(obs.length>0&&obs.length==plate.length);
    double plain=0,full=0;
    foreach(i,p;plate){
        auto a=simple.composite(p),b=rich.composite(p);
        foreach(c;0..3){
            plain+=abs(a[c]-obs[i][c]);
            full+=abs(b[c]-obs[i][c]);
        }
    }
    return full<plain*.95;
}
unittest{
    KeyRGB[1] b=[[0f,0f,0f]],a=[[.1f,.1f,.1f]];
    auto l=GlassLayer(1,b[0]),r=GlassLayer(1,a[0]);
    assert(preferReflection(l,r,a,b)&&!preferReflection(l,r,b,b));
}
/// Return the previous pixel minimizing 3x3 matte SAD plus displacement.
int strandSource(const(ubyte)[] prev,const(ubyte)[] cur,int w,int i){
    import std.math : abs;
    enforce(w>=7&&prev.length==cur.length&&cur.length%w==0&&cur.length<int.max&&i>=0&&i<cur.length);
    if(i%w<3||i%w>=w-3||i/w<3||i/w>=cur.length/w-3)return i;
    int best=i,score=int.max;
    foreach(y;-2..3)foreach(x;-2..3){
        int q=i+y*w+x,e=8*(abs(x)+abs(y));
        foreach(b;-1..2)foreach(a;-1..2)
            e+=abs(int(cur[i+b*w+a])-prev[q+b*w+a]);
        if(e<score){score=e;best=q;}
    }
    return best;
}
unittest{
    ubyte[100] a,b;
    a[54]=255;b[55]=255;
    assert(strandSource(a,b,10,55)==54);
}
/// Replace estimated transmitted light while preserving observed highlights.
KeyRGB swapTransmission(KeyRGB pixel,KeyRGB oldLight,KeyRGB newLight,float amount){
    import std.algorithm : clamp;
    KeyRGB outColor;
    foreach(c;0..3)outColor[c]=clamp(pixel[c]+amount*(newLight[c]-oldLight[c]),0f,1f);
    return outColor;
}
unittest{
    KeyRGB p=[.1f,.2f,.3f],b=[1f,1f,1f];
    assert(swapTransmission(p,b,b,.8f)==p);
    assert(swapTransmission(p,b,p,1)[0]==0);
}
/// Require reciprocal matte matches and improvement over zero motion.
float strandConfidence(const(ubyte)[] prev,const(ubyte)[] cur,int w,int i,int q){
    import std.math : abs;
    import std.algorithm : clamp;
    enforce(w>=7&&prev.length==cur.length&&cur.length%w==0&&cur.length<int.max&&i>=0&&i<cur.length&&q>=0&&q<cur.length);
    if(q==i||strandSource(cur,prev,w,q)!=i)return 0;
    int a=0,b=0;
    foreach(y;-1..2)foreach(x;-1..2){
        int j=y*w+x;
        a+=abs(int(cur[i+j])-prev[i+j]);
        b+=abs(int(cur[i+j])-prev[q+j]);
    }
    return clamp(1-float(b)/max(1,a),0f,1f)*clamp(1-b/450f,0f,1f);
}
unittest{
    ubyte[100] a,b;
    a[54]=255;b[55]=255;
    assert(strandConfidence(a,b,10,55,54)==1);
    assert(strandConfidence(a,b,10,55,55)==0);
}
/// Detect a dark, convex rim spanning the image using clipped valley contrast.
struct GlassRim {
    float center,top,curve,score;
    float edge(float x,int width)const{
        float u=(x-center)/width;
        return top+curve*u*u;
    }
}
GlassRim detectGlassRim(const(ubyte)[] rgb,int w){
    import std.algorithm : min,max;
    enforce(w>=64&&rgb.length<int.max&&rgb.length%w==0&&rgb.length/w%3==0&&rgb.length/w>=192);
    int h=cast(int)rgb.length/w/3;
    auto response=new short[w*h];
    for(int y=5;y<h-5;y++)for(int x=0;x<w;x+=4){
        int i=(y*w+x)*3+1;
        response[y*w+x]=cast(short)min(75,max(0,(int(rgb[i-15*w])+rgb[i+15*w])/2-rgb[i]));
    }
    auto best=GlassRim(w*.5f,0,0,0);
    int step=max(w/32,1);
    for(int cx=w/4;cx<=w*3/4;cx+=step)foreach(c;1..13){
        auto m=GlassRim(cx,0,h*c/12f,0);
        for(int y=5;y<h/2;y++){
            int sum;
            for(int x=0;x<w;x+=4){
                int row=y+cast(int)(m.edge(x,w)+.5f);
                if(row<h)sum+=response[row*w+x];
            }
            float score=sum*4f/w;
            if(score>best.score)best=GlassRim(cx,y,m.curve,score);
        }
    }
    return best;
}
unittest{
    auto rgb=new ubyte[64*64*3];rgb[]=200;
    rgb[3*64*14..3*64*16]=0;
    assert(detectGlassRim(rgb,64).score>20);
}
enum StrandMode { current, detail, aligned, steady }
/// Prefer stable full-alpha history only when the base matte is stationary.
StrandMode chooseStrand(float confidence,int delta,float rgbChange,bool conservative=false){
    if(conservative){
        if(rgbChange>=.06f)return StrandMode.current;
        if(confidence>=.5f)return StrandMode.aligned;
        if(delta==0&&rgbChange<.006f)return StrandMode.steady;
        return StrandMode.detail;
    }
    if(rgbChange>=.06f||delta>32)return StrandMode.current;
    if(confidence>=.65f)return StrandMode.aligned;
    if(delta<=1&&rgbChange<.02f)return StrandMode.steady;
    return StrandMode.detail;
}
unittest{
    assert(chooseStrand(.8f,5,.01f)==StrandMode.aligned);
    assert(chooseStrand(0,0,.01f)==StrandMode.steady);
    assert(chooseStrand(0,4,.01f)==StrandMode.detail);
    assert(chooseStrand(1,50,0)==StrandMode.current);
}
/// Smooth only nearby rim estimates. Reset on large changes or a weak fit.
GlassRim steadyRim(GlassRim now,GlassRim past,int w){
    import std.math : abs;
    enforce(w>0);
    if(!(now.score>=10&&past.score>=10))return now;
    foreach(x;[0,w/2,w-1])if(abs(now.edge(x,w)-past.edge(x,w))>w*.025f)return now;
    return GlassRim(past.center*.8f+now.center*.2f,past.top*.8f+now.top*.2f,
        past.curve*.8f+now.curve*.2f,now.score);
}
unittest{
    auto a=GlassRim(100,40,60,20),b=GlassRim(100,42,60,20);
    assert(steadyRim(b,a,200).top<41);
    b.top=70;
    assert(steadyRim(b,a,200).top==70);
}
/// Use full-alpha history only for unstable low-opacity pixels with stable color.
float selectStrandHistory(float detail,float previousAlpha,KeyRGB pixel,KeyRGB previous,
                           float confidence,float lower){
    import std.math : abs;
    import std.algorithm : clamp;
    float difference=0;
    foreach(c;0..3)difference+=abs(pixel[c]-previous[c]);
    if(confidence>.25f||difference>=.025f||detail>.45f||abs(detail-previousAlpha)>.08f)return detail;
    float full=steadyStrand(detail,previousAlpha,pixel,previous);
    return clamp(.5f*(detail+full),lower*.95f,1f);
}
unittest{
    KeyRGB a=[0f,0f,0f];
    assert(selectStrandHistory(.1f,.05f,a,a,0,.1f)<.1f);
    assert(selectStrandHistory(.1f,.05f,a,a,1,.1f)==.1f);
}
/// Shape-free foreground proposals from a registered RGB plate.
/// A changed pixel is evidence of foreground, not proof of transparency.
ubyte[] plateRegion(const(ubyte)[] rgb,const(ubyte)[] plate,int w,int threshold=18){
    import std.math : abs;
    enforce(w>=5&&rgb.length==plate.length&&rgb.length<int.max&&rgb.length%w==0&&rgb.length/w%3==0&&rgb.length/w>=15&&threshold>0);
    int h=cast(int)rgb.length/w/3;
    auto diff=new int[w*h];
    foreach(i,ref value;diff)foreach(c;0..3)value+=abs(int(rgb[i*3+c])-plate[i*3+c]);
    auto mask=new ubyte[w*h];
    foreach(y;0..h)foreach(x;0..w){
        int sum,count;
        foreach(j;max(0,y-2)..min(h,y+3))foreach(i;max(0,x-2)..min(w,x+3)){
            sum+=min(240,diff[j*w+i]);++count;
        }
        mask[y*w+x]=sum>3L*threshold*count?255:0;
    }
    return mask;
}
unittest{
    ubyte[300] a,b;
    a[0..90]=255;
    assert(plateRegion(a,b,10)[0]==255&&plateRegion(a,b,10)[99]==0);
    assert(plateRegion(b,b,10)[0]==0);
}
/// Empirical risk by observed opacity, matte motion and correction magnitude.
/// Call observe on labeled clips only. Candidate order must remain constant.
struct StrandSelector {
    double[6][36] loss=0;
    long[36] count;
    static int bucket(float opacity,float motion,float corrected){
        int level=opacity<.03f?0:opacity<.4f?1:opacity<.95f?2:3;
        int movement=motion<.004f?0:motion<.05f?1:2;
        int lift=corrected-opacity<.01f?0:corrected-opacity<.12f?1:2;
        return (level*3+movement)*3+lift;
    }
    void observe(int bin,double[6] cost){
        enforce(bin>=0&&bin<36);
        ++count[bin];
        foreach(k,c;cost)loss[bin][k]+=c;
    }
    int choose(int bin,int fallback=4)const{
        enforce(bin>=0&&bin<36&&fallback>=0&&fallback<6);
        if(count[bin]<64)return fallback;
        int best=fallback;
        foreach(k;0..6)if(loss[bin][k]<loss[bin][best])best=k;
        return best;
    }
}
unittest{
    StrandSelector policy;
    assert(policy.choose(0)==4);
    foreach(i;0..64)policy.observe(0,[1.,1.,0.,1.,1.,1.]);
    assert(policy.choose(0)==2&&policy.choose(1)==4);
}
/// CLIP evidence is a relative similarity margin, not calibrated probability.
bool glassCandidate(double scene,double crop,double quality,double fraction){
    return scene>=-.01&&crop>=-.025&&quality>=.65&&fraction>=.012&&fraction<=.55;
}
unittest{
    assert(glassCandidate(.01,-.01,.8,.1));
    assert(!glassCandidate(-.1,.01,.9,.2));
}
/// Dense sharp detail within a scene classified as glass. Requires no clean plate.
ubyte[] glassDetail(const(ubyte)[] rgb,int w,double scene,int minimum=12){
    import std.math : abs;
    enforce(w>=9&&rgb.length<int.max&&rgb.length%w==0&&rgb.length/w%3==0&&rgb.length/w>=27&&minimum>0);
    int h=cast(int)rgb.length/w/3;
    auto mask=new ubyte[w*h];
    if(!(scene>=-.01))return mask;
    auto sums=new int[w*h];
    foreach(y;1..h-1)foreach(x;1..w-1){
        int i=y*w+x,s=0;
        foreach(c;0..3){
            int k=i*3+c;
            s+=abs(4*int(rgb[k])-rgb[k-3]-rgb[k+3]-rgb[k-3*w]-rgb[k+3*w]);
        }
        sums[i]=sums[i-1]+sums[i-w]-sums[i-w-1]+int(s>105);
    }
    foreach(y;1..h-1)foreach(x;1..w-1){
        int a=max(0,x-5),b=min(w-2,x+4),t=max(0,y-5),v=min(h-2,y+4);
        int hits=sums[v*w+b]+sums[t*w+a]-sums[t*w+b]-sums[v*w+a];
        if(hits*81>=minimum*(b-a)*(v-t))mask[y*w+x]=1;
    }
    return mask;
}
unittest{
    ubyte[300] blank;
    assert(glassDetail(blank,10,.1)[55]==0);
}
/// Limit candidate selection to bins with no increase in training edge cost.
int constrainedStrand(const ref StrandSelector temporal,const ref StrandSelector boundary,int bin,int base=4){
    enforce(bin>=0&&bin<36&&base>=0&&base<6);
    if(temporal.count[bin]<64||boundary.count[bin]<32)return base;
    int best=base;
    foreach(i;0..6){
        if(boundary.loss[bin][i]<=boundary.loss[bin][base]&&
           temporal.loss[bin][i]<temporal.loss[bin][best])best=i;
    }
    return best;
}
unittest{
    StrandSelector a,b;
    foreach(i;0..64){
        a.observe(1,[1.,2.,3.,4.,5.,6.]);
        b.observe(1,[6.,3.,4.,5.,4.,1.]);
    }
    assert(constrainedStrand(a,b,1)==1);
}
/// One frame of latency. Only lift a brief opacity dip supported on both sides.
float strandDip(float previous,float current,float next){
    import std.math : abs;
    import std.algorithm : min;
    float lift=min(previous,next)-current;
    if(!(lift>0&&lift<.08f&&abs(previous-next)<.03f))return current;
    return current+.5f*lift;
}
unittest{
    assert(strandDip(.4f,.36f,.41f)>.36f);
    assert(strandDip(.5f,.1f,.5f)==.1f);
}
/// Symmetric counterpart of strandDip for isolated positive spikes.
float strandMedianStep(float previous,float current,float next){
    if(current>previous&&current>next)
        return 1-strandDip(1-previous,1-current,1-next);
    return strandDip(previous,current,next);
}
unittest{
    assert(strandMedianStep(.4f,.45f,.4f)<.45f);
}
/// Grow weak detail only from patches containing a dense core of sharp edges.
ubyte[] supportedGlass(const(ubyte)[] rgb,int width,double scene,int radius=6){
    enforce(radius>=0&&radius<=32);
    auto weak=glassDetail(rgb,width,scene,5);
    auto strong=glassDetail(rgb,width,scene,22);
    int h=cast(int)weak.length/width;
    foreach(step;0..radius){
        auto next=strong.dup;
        foreach(y;1..h-1)foreach(x;1..width-1){
            int i=y*width+x;
            if(weak[i])next[i]|=strong[i-1]|strong[i+1]|strong[i-width]|strong[i+width];
        }
        strong=next;
    }
    return strong;
}
unittest{
    ubyte[300] image;
    assert(supportedGlass(image,10,.2)[55]==0);
}

/// Non-recursive three-sample filter. Pass raw estimates in chronological order.
float causalStrand(float older,float previous,float current,float limit=.025f,float weight=.25f){
    import std.math : abs;
    if(current>.04f&&current<.96f)return current+.03f*current*(1-current)*(current-.5f);
    if(abs(previous-older)>.02f||abs(current-previous)>limit)return current;
    if((current-previous)*(previous-older)>=0 && older!=previous)return current;
    return current+weight*(previous-current);
}
unittest{
    assert(causalStrand(.4f,.4f,1f)==1f);
    assert(causalStrand(.01f,.01f,.02f)<.02f);
    assert(strandBand(.1f,.2f,.3f)==.3f);
    assert(strandBand(.7f,.7f,.7f)>.7f);
}

float strandBand(float older,float previous,float current){
    if(current<.005f||current>.995f||(current>=.6f&&current<.8f))
        return causalStrand(older,previous,current);
    return current;
}

/// Require a nearby dark contour to reject bright background texture.
ubyte[] contourGlass(const(ubyte)[] rgb,int w,double scene,int radius){
    auto result=supportedGlass(rgb,w,scene,12);
    enforce(radius>=0&&radius<=32);
    int h=cast(int)result.length/w;
    auto sums=new int[(w+1)*(h+1)];
    foreach(y;0..h){
        int row=0;
        foreach(x;0..w){
            int i=3*(y*w+x);
            row+=int(rgb[i]+2*rgb[i+1]+rgb[i+2]<400);
            sums[(y+1)*(w+1)+x+1]=row+sums[y*(w+1)+x+1];
        }
    }
    foreach(y;0..h)foreach(x;0..w)if(result[y*w+x]){
        int a=max(0,x-radius),b=min(w,x+radius+1);
        int t=max(0,y-radius)*(w+1),v=min(h,y+radius+1)*(w+1);
        if(sums[v+b]-sums[v+a]-sums[t+b]+sums[t+a]<3)result[y*w+x]=0;
    }
    return result;
}
unittest{
    auto image=new ubyte[12*12*3];
    foreach(i,ref v;image)v=i%2?255:130;
    assert(contourGlass(image,12,.1,5)[66]==0);
}

/// Combine local semantic evidence with dark contours and connected detail.
ubyte[] semanticGlass(const(ubyte)[] rgb,int width,double scene,
    const(float)[] evidence,float threshold){
    auto detail=supportedGlass(rgb,width,scene,12);
    auto contour=contourGlass(rgb,width,scene,8);
    enforce(evidence.length==detail.length);
    foreach(i,ref p;detail)
        if(evidence[i]<threshold)p=contour[i];
    return detail;
}
unittest{
    auto image=new ubyte[12*12*3];
    foreach(i,ref v;image)v=i%2?255:130;
    auto e=new float[144];
    e[]=0;
    assert(semanticGlass(image,12,.1,e,-.03f)[66]==1);
    e[]=-.05f;
    assert(semanticGlass(image,12,.1,e,-.03f)[66]==0);
}

/// Scale causal correction by stationary evidence or a reversible motion match.
float motionStrand(float older,float previous,float current,float change,
                   float confidence,int distance){
    import std.algorithm : clamp;
    import std.math : abs;
    float trust=distance==0?clamp(1-8*change,0f,1f):
        clamp(confidence,0f,1f)/(1+.5f*distance);
    trust*=clamp(1-4*abs(current-previous),0f,1f);
    return current+trust*(strandBand(older,previous,current)-current);
}
unittest{
    assert(motionStrand(.7f,.7f,.7f,0,0,1)==.7f);
    assert(motionStrand(.7f,.7f,.7f,0,0,0)>.7f);
    assert(motionStrand(.7f,.7f,.7f,.5f,0,0)==.7f);
}

/// Multiscale local evidence for a binary transparent-object classifier.
alias GlassVector=float[13];
GlassVector[] glassVectors(const(ubyte)[] rgb,int w){
    import std.math : abs;
    enforce(w>=3&&rgb.length%3==0&&rgb.length/3%w==0&&rgb.length<int.max&&rgb.length/3/w>=3);
    int h=cast(int)(rgb.length/3/w);
    auto features=new GlassVector[w*h];
    foreach(ref v;features)v[]=0;
    auto prefix=new double[(w+1)*(h+1)];
    prefix[]=0;
    foreach(channel;0..4){
        foreach(y;0..h){
            double row=0;
            foreach(x;0..w){
                int i=y*w+x;
                int lap=0;
                if(x&&x<w-1&&y&&y<h-1)foreach(c;0..3){
                    int k=i*3+c;
                    lap+=abs(4*int(rgb[k])-rgb[k-3]-rgb[k+3]-rgb[k-3*w]-rgb[k+3*w]);
                }
                int light=rgb[3*i]+2*rgb[3*i+1]+rgb[3*i+2];
                row+=channel==0?lap>105:channel==1?lap>280:channel==2?light<400:light>920;
                prefix[(y+1)*(w+1)+x+1]=prefix[y*(w+1)+x+1]+row;
            }
        }
        foreach(j,r;[4,12,28])foreach(y;0..h)foreach(x;0..w){
            int a=max(0,x-r),b=min(w,x+r+1),t=max(0,y-r),v=min(h,y+r+1);
            int top=t*(w+1),bottom=v*(w+1);
            double hits=prefix[bottom+b]-prefix[bottom+a]-prefix[top+b]+prefix[top+a];
            features[y*w+x][3*channel+j]=cast(float)(hits/((b-a)*(v-t)));
        }
    }
    foreach(ref v;features)v[12]=1;
    return features;
}
struct GlassSegmenter {
    GlassVector weights=0;
    float probability(const ref GlassVector v)const{
        import std.math : exp;
        float score=0;
        foreach(i,x;v)score+=weights[i]*x;
        return 1f/(1f+exp(-score));
    }
    void train(const ref GlassVector v,bool target,float rate){
        auto delta=rate*(float(target)-probability(v));
        foreach(i,x;v)weights[i]+=delta*x;
    }
    ubyte[] segment(const(ubyte)[] rgb,int w,float threshold=.5f)const{
        auto features=glassVectors(rgb,w);
        auto mask=new ubyte[features.length];
        foreach(i,ref v;features)mask[i]=cast(ubyte)(probability(v)>=threshold);
        return mask;
    }
}
unittest{
    auto rgb=new ubyte[27];
    auto f=glassVectors(rgb,3);
    assert(f[4][6]==1&&f[4][0]==0);
    GlassSegmenter m;
    m.train(f[4],false,.1f);
    assert(m.segment(rgb,3)[4]==0);
}


/// Learn a bounded residual for each opacity, motion and estimator disagreement bin.
struct StrandResidual {
    double[60] residual=0;
    long[60] samples;
    double[60] robust=0;
    static int bin(float alpha,float change,float raw){
        return min(9,cast(int)(clamp(alpha,0f,1f)*10))*6+
            (change>.05f?3:0)+(raw<alpha-.01f?0:raw>alpha+.01f?2:1);
    }
    void observe(float alpha,float change,float raw,float target){
        int b=bin(alpha,change,raw);
        residual[b]+=target-alpha;
        robust[b]+=clamp(target-alpha,-.005f,.005f);
        ++samples[b];
    }
    float blendBoundary(const ref StrandResidual boundary,float alpha,float change,float raw,float motion)const{
        float weight=clamp(4*min(alpha,1-alpha)-.5f,0f,1f);
        float all=apply(alpha,change,raw,motion,true);
        return all+weight*(boundary.apply(alpha,change,raw,motion,true)-all);
    }
    float apply(float alpha,float change,float raw,float clipMotion,bool bounded=false)const{
        if(alpha<=.005f||alpha>=.995f)return alpha;
        int b=bin(alpha,change,raw);
        float bias=cast(float)((bounded?robust[b]:residual[b])/(samples[b]+512.0));
        float gain=1/(1+8*max(0f,clipMotion)+4*change);
        return clamp(alpha+gain*clamp(bias,-.02f,.02f),0f,1f);
    }
}
unittest{
    StrandResidual model;
    assert(model.apply(.4f,0,.4f,0)==.4f);
    foreach(i;0..1024)model.observe(.4f,0,.4f,.6f);
    assert(model.apply(.4f,0,.4f,0)>.41f);
    assert(model.apply(.4f,0,.4f,.2f)<model.apply(.4f,0,.4f,0));
}

/// RGB8 to foreground logits. OIHW weights followed by biases at each layer.
float[] glassNet(const(ubyte)[] rgb,int width,const(float)[] weights){
    enforce(weights.length==1401&&width>0&&rgb.length>0&&rgb.length%3==0&&
        rgb.length/3%width==0&&rgb.length/3<int.max/8);
    int n=cast(int)(rgb.length/3),h=n/width;
    auto src=new float[3*n];
    foreach(i;0..n)foreach(c;0..3)src[c*n+i]=rgb[3*i+c]/127.5f-1;
    int offset=0,channels=3;
    foreach(l,d;[1,2,4,1]){
        int radius=l==3?0:1,outputs=l==3?1:8;
        int side=2*radius+1;
        int bias=offset+side*side*channels*outputs;
        auto dst=new float[outputs*n];
        foreach(o;0..outputs){
            dst[o*n..(o+1)*n]=weights[bias+o];
            foreach(c;0..channels)foreach(y;-radius..radius+1)foreach(x;-radius..radius+1){
                float k=weights[offset++];
                foreach(j;max(0,-y*d)..min(h,h-y*d)){
                    int u=o*n+j*width,v=c*n+(j+y*d)*width+x*d;
                    foreach(i;max(0,-x*d)..min(width,width-x*d))dst[u+i]+=k*src[v+i];
                }
            }
        }
        if(l!=3)foreach(ref x;dst)x=max(0f,x);
        offset+=outputs;
        src=dst;
        channels=outputs;
    }
    return src;
}
unittest{
    float[1401] w;w[]=0;w[$-1]=2;
    assert(glassNet([ubyte(0),0,0],1,w)[0]==2);
}

/// Per-channel absolute Laplacian, replicated borders, 3x gain.
ubyte[] glassEdgeInput(const(ubyte)[] rgb,int w){
    import std.math : abs;
    enforce(w>0&&rgb.length%3==0&&rgb.length/3%w==0&&rgb.length<int.max);
    int h=cast(int)(rgb.length/3/w);
    auto result=new ubyte[rgb.length];
    foreach(y;0..h)foreach(x;0..w)foreach(c;0..3){
        int i=(y*w+x)*3+c;
        int e=4*int(rgb[i])-rgb[x?i-3:i]-rgb[x+1<w?i+3:i]-
            rgb[y?i-3*w:i]-rgb[y+1<h?i+3*w:i];
        result[i]=cast(ubyte)min(255,3*abs(e));
    }
    return result;
}
unittest{
    ubyte[6] line=[1,2,3,4,5,6];
    assert(glassEdgeInput(line,2)==[9,9,9,9,9,9]);
}

/// Discrete residual shifts with pairwise temporal costs. Bin 60 is fixed.
struct JointStrand {
    enum step=.001f;
    int[61] shifts;
    static int bucket(float alpha,float change,float raw){
        return alpha<=.005f||alpha>=.995f?60:StrandResidual.bin(alpha,change,raw);
    }
    float apply(float alpha,float change,float raw)const{
        return alpha+step*shifts[bucket(alpha,change,raw)];
    }
}
final class StrandCosts {
    private double[9][60] unary=0;
    private double[17][61][61] pair=0;
    void observe(int current,float error,bool mixed,int prior=-1,float previous=0){
        import std.math : abs;
        enforce(current>=0&&current<=60&&prior>=-1&&prior<=60);
        if(current<60)foreach(k;-4..5)
            unary[current][k+4]+=(mixed?1.:.05)*abs(error+JointStrand.step*k);
        if(prior>=0&&current!=prior)foreach(k;-8..9)
            pair[current][prior][k+8]+=abs(error-previous+JointStrand.step*k);
    }
    void add(StrandCosts other){
        foreach(i;0..60)foreach(j;0..9)unary[i][j]+=other.unary[i][j];
        foreach(i;0..61)foreach(j;0..61)foreach(k;0..17)pair[i][j][k]+=other.pair[i][j][k];
    }
    JointStrand fit(double temporalWeight)const{
        enforce(temporalWeight>=0);
        JointStrand result;
        foreach(pass;0..12){
            bool changed=false;
            foreach(i;0..60){
                double cost(int x){
                    double s=unary[i][x+4];
                    foreach(j,y;result.shifts)if(j!=i)
                        s+=temporalWeight*(pair[i][j][8+x-y]+pair[j][i][8+y-x]);
                    return s;
                }
                int choice=result.shifts[i];
                double best=cost(choice);
                foreach(x;-4..5){
                    auto s=cost(x);
                    if(s<best){best=s;choice=x;}
                }
                changed|=choice!=result.shifts[i];
                result.shifts[i]=choice;
            }
            if(!changed)break;
        }
        return result;
    }
}
unittest{
    auto costs=new StrandCosts;
    costs.observe(1,.003f,true,60,.003f);
    assert(costs.fit(0).shifts[1]==-3);
    assert(costs.fit(2).shifts[1]==0);
}

/// Describe clip activity from input masks only. Feed the opening frames.
struct StrandProfile {
    double motion=0,soft=0;
    long count;
    void observe(float alpha,float delta){
        motion+=delta;
        soft+=alpha>.05f&&alpha<.95f;
        count++;
    }
    double affinity(const ref StrandProfile other)const{
        import std.math : abs;
        enforce(count>0&&other.count>0);
        double d=100*abs(motion/count-other.motion/other.count)+
            10*abs(soft/count-other.soft/other.count);
        return 1/((.2+d)*(.2+d));
    }
    /// Return -1 when the validation advantage does not exceed the margin.
    int selectOrSkip(const(StrandProfile)[] profiles,const(double[])[] losses,double margin=0)const{
        enforce(margin>=0);
        auto best=select(profiles,losses);
        double sum=0;
        foreach(i,ref p;profiles)sum+=affinity(p)*(losses[i][best]+margin);
        return sum<0?cast(int)best:-1;
    }
    /// Loss rows contain validation errors relative to the uncorrected model.
    size_t select(const(StrandProfile)[] profiles,const(double[])[] losses)const{
        enforce(profiles.length&&profiles.length==losses.length&&losses[0].length);
        auto sum=new double[losses[0].length];sum[]=0;
        foreach(i,ref p;profiles){
            enforce(losses[i].length==sum.length);
            double w=affinity(p);
            foreach(j,v;losses[i])sum[j]+=w*v;
        }
        size_t best;
        foreach(j,x;sum)if(x<sum[best])best=j;
        return best;
    }
}
unittest{
    StrandProfile a,b;
    a.observe(.5f,.1f);b.observe(0,0);
    assert(a.select([a,b],[[1.,0.],[0.,1.]])==1);
    assert(b.select([a,b],[[1.,0.],[0.,1.]])==0);
    assert(a.selectOrSkip([a],[[0.,1.]])==-1);
    assert(a.selectOrSkip([a],[[-.01,1.]])==0);
    assert(a.selectOrSkip([a],[[-.01,1.]],.02)==-1);
}

/// Use a second model only inside a supported region.
ubyte[] glassUnion(const(float)[] original,const(float)[] extra,const(ubyte)[] support,float firstThreshold=0,float extraThreshold=0){
    enforce(original.length==extra.length&&original.length==support.length);
    auto output=new ubyte[original.length];
    foreach(i,ref p;output)p=cast(ubyte)(support[i]&&(original[i]>=firstThreshold||extra[i]>=extraThreshold));
    return output;
}
unittest{
    assert(glassUnion([1f,-1f,1f],[-1f,1f,1f],[ubyte(1),1,0])==[1,1,0]);
}

/// Suppress isolated responses and restore bounded holes by 4-connectivity.
ubyte[] cleanGlass(const(ubyte)[] mask,int w,int minArea,int maxHole,bool fillFirst=false){
    enforce(w>=2&&mask.length%w==0&&mask.length<int.max&&minArea>=0&&maxHole>=0);
    auto result=mask.dup;
    int n=cast(int)mask.length;
    auto queue=new int[n];
    auto seen=new bool[n];
    foreach(value;fillFirst?[0,1]:[1,0]){
        seen[]=false;
        foreach(i;0..n)if(!seen[i]&&result[i]==value){
            bool border=false;
            int end=1;
            queue[0]=i;seen[i]=true;
            for(int j=0;j<end;++j){
                int k=queue[j];
                border|=k<w||k>=n-w||k%w==0||k%w==w-1;
                foreach(d;[-w,w,-1,1]){
                    if((d==-1&&k%w==0)||(d==1&&k%w==w-1))continue;
                    long q=long(k)+d;
                    if(q>=0&&q<n&&!seen[q]&&result[q]==value){
                        seen[q]=true;queue[end++]=cast(int)q;
                    }
                }
            }
            if(value?end<minArea:!border&&end<=maxHole)
                foreach(k;queue[0..end])result[k]=cast(ubyte)(1-value);
        }
    }
    return result;
}
unittest{
    ubyte[] a=[1,1,1,0,1,1,0,1,0,0,1,1,1,0,0];
    auto b=cleanGlass(a,5,2,1);
    assert(b[6]==1&&b[4]==0&&b[3]==0);
}


/// Causal filter of the correction residual. Reset at cuts and invalid motion.
float strandResidual(float alpha,float corrected,float previous,float retention){
    import std.algorithm : clamp;
    enforce(retention>=0&&retention<=1);
    if(alpha<=0||alpha>=1)return alpha;
    return clamp(corrected+(previous-(corrected-alpha))*retention,0f,1f);
}
unittest{
    assert(strandResidual(.5f,.75f,0,.5f)==.625f);
    assert(strandResidual(0,.2f,.2f,.5f)==0);
}

/// One synchronous pass, binary mask, preserve the outermost ring.
ubyte[] voteGlass(const(ubyte)[] mask,int w,int keep,int add){
    enforce(w>=3&&mask.length%w==0&&keep>=0&&keep<=add&&add<=9);
    auto outMask=mask.dup;
    foreach(i,p;mask){
        if(i<w||i>=mask.length-w||i%w==0||i%w==w-1)continue;
        int votes=0;
        foreach(k;[i-w,i,i+w])votes+=mask[k-1]+mask[k+1]+mask[k];
        outMask[i]=cast(ubyte)(votes>=(p?keep:add));
    }
    return outMask;
}
unittest{
    ubyte[] a=[0,0,0,0,1,0,0,0,0];
    assert(!voteGlass(a,3,2,6)[4]&&a[4]);
}

/// Veto unsupported additions while preserving the component removal decision.
ubyte[] verifyGlass(const(ubyte)[] original,const(ubyte)[] proposed,
                    const(float)[] a,const(float)[] b,float floorScore){
    enforce(original.length==proposed.length&&a.length==b.length&&a.length==original.length);
    auto result=proposed.dup;
    foreach(i,ref v;result)if(!original[i]&&!(a[i]>=floorScore||b[i]>=floorScore))v=0;
    return result;
}
unittest{
    ubyte[] a=[1,0,0],b=[1,1,1];
    assert(verifyGlass(a,b,[-3f,-3f,-1f],[-2f,-3f,-3f],-2)==[1,0,1]);
}

/// Compare both validation losses against no correction. Index zero is baseline.
size_t strandChoice(const(double[2])[] errors){
    enforce(errors.length>0);
    size_t best;
    double gain=0;
    foreach(i,e;errors){
        if(e[0]>=errors[0][0]||e[1]>=errors[0][1])continue;
        double g=min(1-e[0]/errors[0][0],1-e[1]/errors[0][1]);
        if(g>gain){gain=g;best=i;}
    }
    return best;
}
unittest{
    double[2][] losses=[[1.,1.],[1.1,.5],[.95,.95],[.99,.7]];
    assert(strandChoice(losses)==2&&strandChoice(losses[0..2])==0);
}

/// No ground truth input. Compare against an independent alpha estimate on mixed
/// pixels and measure flicker on low-motion pixels across adjacent frames.
struct StrandProxy {
    double boundary=0,change=0;
    long mixed,stable;
    void observe(float current,float reference,float previous,float delta,bool hasPrevious,float referenceStep=0){
        import std.math : abs;
        if(reference>.05f&&reference<.95f){
            boundary+=abs(current-reference);
            ++mixed;
        }
        if(hasPrevious&&delta<.05f){
            change+=abs(current-previous-referenceStep);
            ++stable;
        }
    }
    double[2] errors()const{
        return [mixed?boundary/mixed:0.,stable?change/stable:0.];
    }
}
unittest{
    StrandProxy p;
    p.observe(.5f,.75f,0,0,false);
    p.observe(.75f,.75f,.5f,0,true);
    assert(p.errors()==[.125,.25]);
}

/// Raw RGB input for models trained without the Laplacian preprocessor.
ubyte[] glassRGBMask(const(ubyte)[] rgb,int width,const(float)[] weights,float threshold=0){
    return glassLogitMask(glassNet(rgb,width,weights),threshold);
}
ubyte[] glassLogitMask(const(float)[] logits,float threshold){
    auto mask=new ubyte[logits.length];
    foreach(i,v;logits)mask[i]=cast(ubyte)(v>=threshold);
    return mask;
}
unittest{
    float[1401] w;w[]=0;w[$-1]=-.1f;
    assert(glassRGBMask([ubyte(0),0,0],1,w)==[0]);
}

/// Reliability of estimated mixed pixels from other clips. The target never
/// supplies labels to confidence(). Smooth sparse cells toward the global rate.
struct StrandReliability {
    long[60] counts,hits;
    long total,correct;
    static int cell(float alpha,float delta,float raw){
        return StrandResidual.bin(alpha,delta,raw);
    }
    void observe(float alpha,float delta,float raw,float target){
        import std.math : abs;
        if(alpha<=.05f||alpha>=.95f)return;
        int i=cell(alpha,delta,raw);
        bool ok=abs(alpha-target)<=.1f;
        counts[i]++;hits[i]+=ok;total++;correct+=ok;
    }
    double prior()const{return (correct+1.)/(total+2.);}
    double confidence(float alpha,float delta,float raw)const{
        enforce(alpha>.05f&&alpha<.95f);
        auto i=cell(alpha,delta,raw);
        return (hits[i]+32*prior())/(counts[i]+32.);
    }
}
unittest{
    StrandReliability table;
    assert(table.confidence(.5f,0,.5f)==.5);
    table.observe(.5f,0,.5f,.5f);
    assert(table.confidence(.5f,0,.5f)>table.prior());
}

/// Smooth RGB CNN evidence with a clipped square mean, plus an optional
/// center prior for framed objects. The penalty is in logit units.
float[] glassContext(const(float)[] logits,int w,int radius,float penalty,double outerRadiusSquared=double.infinity,float fallbackOffset=0){
    enforce(w>0&&logits.length>0&&logits.length%w==0&&logits.length<int.max&&radius>=0&&radius<=w&&penalty>=0);
    int h=cast(int)(logits.length/w);
    auto sums=new double[(size_t(w)+1)*(h+1)];
    sums[]=0;
    size_t stride=size_t(w)+1;
    foreach(y;0..h){
        double row=0;
        foreach(x;0..w){
            row+=logits[y*w+x];
            sums[(y+1)*stride+x+1]=sums[y*stride+x+1]+row;
        }
    }
    auto result=new float[logits.length];
    foreach(y;0..h)foreach(x;0..w){
        auto l=max(0,x-radius),r=min(long(w),long(x)+radius+1);
        auto t=max(0,y-radius)*stride,b=min(long(h),long(y)+radius+1)*stride;
        double mean=(sums[b+r]-sums[b+l]-sums[t+r]+sums[t+l])/((r-l)*((b-t)/stride));
        double u=(2.*x+1)/w-1,v=(2.*y+1)/h-1;
        result[y*w+x]=u*u+v*v>outerRadiusSquared?logits[y*w+x]-fallbackOffset:
            cast(float)(mean-penalty*(u*u+v*v));
    }
    return result;
}
unittest{
    assert(glassContext([1f,2f,3f],3,1,0)==[1.5f,2f,2.5f]);
    assert(glassContext([1f],1,0,1)==[1f]);
}

/// Per-clip change of absolute boundary error. A negative sum favors the shift.
struct StrandAudit {
    double[60] difference=0;
    long[60] count;
    void observe(const ref JointStrand model,float alpha,float delta,float raw,float target){
        import std.math : abs;
        if(alpha<=.05f||alpha>=.95f||target*255<=12||target*255>=243)return;
        int i=JointStrand.bucket(alpha,delta,raw);
        difference[i]+=abs(model.apply(alpha,delta,raw)-target)-abs(alpha-target);
        count[i]++;
    }
}
JointStrand guardedStrand(JointStrand model,const(StrandAudit)[] clips,int required,long minimum){
    enforce(required>0&&required<=clips.length&&minimum>0);
    foreach(i;0..60){
        int votes;
        foreach(ref c;clips)votes+=c.count[i]>=minimum&&c.difference[i]<0;
        if(votes<required)model.shifts[i]=0;
    }
    return model;
}
unittest{
    JointStrand m;
    int i=JointStrand.bucket(.5f,0,.5f);
    m.shifts[i]=1;
    StrandAudit a,b;
    a.observe(m,.5f,0,.5f,.6f);
    b.observe(m,.5f,0,.5f,.4f);
    assert(guardedStrand(m,[a,b],2,1).shifts[i]==0);
    assert(guardedStrand(m,[a,b],1,1).shifts[i]==1);
}

/// Causal correction only after two mutually consistent estimates. Never
/// extrapolate, cross the previous estimate or follow large alpha changes.
float steadyStrand(float value,float previous,float older,float ceiling,float step){
    import std.math : abs;
    enforce(ceiling>0&&step>=0);
    if(value<=.05f||value>=.95f||abs(previous-older)>ceiling*.25f||
       abs(value-previous)>ceiling)return value;
    return value+clamp(previous-value,-step,step);
}
unittest{
    assert(steadyStrand(.51f,.5f,.5f,.02f,.02f)==.5f);
    assert(steadyStrand(.51f,.5f,.2f,.02f,.02f)==.51f);
}

/// Dampen short excursions toward transparency or opacity when the preceding
/// estimate is closer to the interior. Preserve exact zeros and ones.
float fringeHold(float alpha,float previous,float step,float band=.04f){
    enforce(step>=0&&band>0&&band<.5f);
    if(alpha>0&&alpha<band&&previous>alpha)return min(band,min(previous,alpha+step));
    if(alpha<1&&alpha>1-band&&previous<alpha)return max(1-band,max(previous,alpha-step));
    return alpha;
}
unittest{
    assert(fringeHold(.03f,.1f,.1f)==.04f);
    assert(fringeHold(.97f,.5f,.1f)==.96f);
    assert(fringeHold(0,.5f,.1f)==0&&fringeHold(.5f,1,.1f)==.5f);
}

/// Prefer the previous estimate only if an alternate current estimate agrees
/// with the direction. This protects the interior, not the full-image MAE.
float supportedFringe(float alpha,float previous,float alternate,float step,float band=.04f){
    auto candidate=fringeHold(alpha,previous,step,band);
    return (candidate-alpha)*(alternate-alpha)>0?candidate:alpha;
}
unittest{
    assert(supportedFringe(.02f,.05f,.01f,.01f)==.02f);
    assert(supportedFringe(.02f,.05f,.08f,.01f)>.02f);
    auto v=glassContext([1f,1f,1f],3,1,1,.25,.5f);
    assert(v==[.5f,1f,.5f]);
}

/// Combine a direction-supported fringe with removal of weak persistent
/// leakage where the base matte and its previous sample are exactly clear.
float cleanFringe(float alpha,float previous,float alternate,float base,float priorBase,
                  float floorAlpha,float step){
    enforce(floorAlpha>=0&&floorAlpha<=.04f);
    if(base==0&&priorBase==0&&alpha<=floorAlpha&&previous<=floorAlpha)
        return max(0f,alpha-step);
    return supportedFringe(alpha,previous,alternate,step);
}
unittest{
    assert(cleanFringe(.002f,0,.002f,0,0,.004f,.004f)==0);
    assert(cleanFringe(.002f,0,.002f,1,0,.004f,.004f)==.002f);
}
