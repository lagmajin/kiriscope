module kiriscope.layers;
import std.algorithm : min, max, sort;
import std.exception : enforce;

/// Cropped straight RGBA. The origin is relative to the uncropped input.
struct MaskLayer {
    int x,y,width,height,area;
    ubyte[] rgba;
}

/// Apply a soft mask to straight RGBA alpha. Integer division matches Pillow.
ubyte[] maskedRGBA(const(ubyte)[] source,const(ubyte)[] mask,bool inverse=false){
    enforce(source.length%4==0&&source.length/4==mask.length);
    auto dst=source.dup;
    foreach(i,m;mask)dst[4*i+3]=cast(ubyte)(source[4*i+3]*(inverse?255-m:m)/255);
    return dst;
}

/// Split thresholded masks with 8-connectivity. Ties use raster discovery order.
/// Only retained components get RGBA buffers, cropped to their padded bounds.
MaskLayer[] splitLayers(const(ubyte)[] source,const(ubyte)[] mask,int width,
                        ubyte threshold=128,int minimum=1,int limit=16,int padding=0){
    enforce(width>0&&mask.length&&mask.length%width==0&&mask.length<int.max&&
            source.length%4==0&&source.length/4==mask.length);
    enforce(minimum>0&&limit>0&&padding>=0);
    int n=cast(int)mask.length,h=n/width;
    int[] labels=new int[n],queue=new int[n];
    struct Region { int label,area,left,top,right,bottom; }
    Region[] regions;
    int label;
    foreach(seed;0..n){
        if(labels[seed]||mask[seed]<threshold)continue;
        labels[seed]=++label;
        queue[0]=seed;
        Region r=Region(label,1,width,h,0,0);
        for(int head=0;head<r.area;head++){
            int i=queue[head],x=i%width,y=i/width;
            r.left=min(r.left,x);r.right=max(r.right,x+1);
            r.top=min(r.top,y);r.bottom=max(r.bottom,y+1);
            foreach(v;max(0,y-1)..min(h,y+2))foreach(u;max(0,x-1)..min(width,x+2)){
                int j=v*width+u;
                if(!labels[j]&&mask[j]>=threshold){
                    labels[j]=label;
                    queue[r.area++]=j;
                }
            }
        }
        if(r.area>=minimum)regions~=r;
    }
    regions.sort!((a,b)=>a.area==b.area?a.label<b.label:a.area>b.area);
    MaskLayer[] layers;
    foreach(r;regions[0..min(regions.length,limit)]){
        int x=max(0,r.left-padding),y=max(0,r.top-padding);
        int w=cast(int)min(long(width),long(r.right)+padding)-x;
        int rows=cast(int)min(long(h),long(r.bottom)+padding)-y;
        auto pixels=new ubyte[size_t(w)*rows*4];
        foreach(v;0..rows)foreach(u;0..w){
            size_t i=(v+y)*width+u+x,j=size_t(v*w+u)*4;
            pixels[j..j+4]=source[i*4..i*4+4];
            if(labels[i]!=r.label)pixels[j+3]=0;
        }
        layers~=MaskLayer(x,y,w,rows,r.area,pixels);
    }
    return layers;
}
unittest{
    auto src=new ubyte[32];src[]=127;
    ubyte[] mask=[128,0,0,255,0,255,0,0];
    auto a=splitLayers(src,mask,4,128,1,1,1);
    assert(a.length==1&&a[0].area==2&&a[0].width==3&&a[0].rgba[3]==127&&a[0].rgba[7]==0);
    assert(maskedRGBA(src,mask)[3]==63&&maskedRGBA(src,mask,true)[3]==63);
    assert(splitLayers(src,mask,4,128,3).length==0);
}

/// Apply uniform fog in scene-linear premultiplied RGBA. Coverage mode adds
/// no light outside the layer. Medium mode includes fog opacity in the result.
enum FogAlpha { coverage, medium }
void compositeFog(float[] rgba,float[3] color,float transmission,FogAlpha policy){
    enforce(rgba.length%4==0&&transmission>=0&&transmission<=1);
    float fraction=1-transmission;
    foreach(i;0..rgba.length/4){
        auto p=rgba[i*4..i*4+4];
        float amount=policy==FogAlpha.medium?fraction:fraction*p[3];
        foreach(c;0..3)p[c]=p[c]*transmission+color[c]*amount;
        if(policy==FogAlpha.medium)p[3]=p[3]*transmission+fraction;
    }
}
unittest{
    float[] v=[0,0,0,0,2,0,0,1];
    compositeFog(v,[1f,0f,0f],.5f,FogAlpha.coverage);
    assert(v[0]==0&&v[4]==1.5f);
    compositeFog(v,[1f,0f,0f],.5f,FogAlpha.medium);
    assert(v[0]==.5f&&v[3]==.5f);
}
