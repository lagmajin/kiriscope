module kiriscope.regions;
import kiriscope.mat;
import std.exception : enforce;
import std.algorithm : min, max;
import std.math : isFinite, floor, abs;

struct Region {
    int label,x,y,width,height;
    size_t area;
    double centerX=0,centerY=0;
}
struct Components {
    Mat!int labels;
    /// Foreground only. Region i has label i+1. Background pixels have label 0.
    Region[] regions;
}

private int root(int[] parent,int x){
    while(parent[x]!=x){
        parent[x]=parent[parent[x]];
        x=parent[x];
    }
    return x;
}

/// Two-pass union-find. Stable labels in raster order, independent of the stride.
Components connectedComponents(const Mat8 mask,int connectivity=8){
    int w=mask.width,h=mask.height;
    enforce(mask.channels==1 && (connectivity==4||connectivity==8) && w<=(int.max-1)/h);
    auto labels=Mat!int(w,h);
    int[] parent=[0];
    foreach(y;0..h){
        auto m=mask.row(y),row=labels.row(y);
        auto prev=y?labels.row(y-1):null;
        foreach(x;0..w)if(m[x]){
            int label=x?row[x-1]:0;
            if(y){
                int r=connectivity==8?1:0;
                foreach(k;max(0,x-r)..min(w,x+1+r))if(prev[k]){
                    int p=root(parent,prev[k]);
                    if(!label)label=p;
                    else{
                        label=root(parent,label);
                        parent[max(label,p)]=min(label,p);
                        label=min(label,p);
                    }
                }
            }
            if(!label){label=cast(int)parent.length;parent~=label;}
            row[x]=label;
        }
    }
    int count=0;
    foreach(i;1..parent.length){
        if(parent[i]==i)parent[i]=++count;
        else parent[i]=parent[parent[i]];
    }
    auto regions=new Region[count];
    foreach(y;0..h){
        foreach(x,ref id;labels.row(y))if(id){
            id=parent[id];
            auto r=&regions[id-1];
            int u=cast(int)x;
            if(!r.area){r.label=id;r.x=u;r.y=y;}
            r.width=max(r.x+r.width,u+1)-min(u,r.x);
            r.x=min(u,r.x);r.height=y-r.y+1;
            r.area++;r.centerX+=u;r.centerY+=y;
        }
    }
    foreach(ref r;regions){r.centerX/=r.area;r.centerY/=r.area;}
    return Components(labels,regions);
}

/// Padded summed-area table. The top row and left column are zero.
Mat64f integralImage(T)(const Mat!T src){
    enforce(src.channels==1 && src.width<int.max && src.height<int.max);
    auto sat=Mat64f(src.width+1,src.height+1);
    sat.row(0)[]=0;
    foreach(y;0..src.height){
        auto above=sat.row(y),current=sat.row(y+1);
        current[0]=0;
        double sum=0;
        foreach(i,v;src.row(y)){
            sum+=v;
            current[i+1]=above[i+1]+sum;
        }
    }
    return sat;
}

double rectSum(const Mat64f sat,int x,int y,int width,int height){
    enforce(sat.channels==1 && x>=0 && y>=0 && width>=0 && height>=0 &&
            x<sat.width-width && y<sat.height-height);
    return sat[y+height,x+width]-sat[y,x+width]-sat[y+height,x]+sat[y,x];
}

/// Exact Euclidean distance to the nearest zero pixel, infinity if none exists.
/// Each pass builds a lower envelope of parabolas, skipping infinite inputs.
Mat32f distanceTransform(const Mat8 mask){
    import std.math : sqrt;
    enforce(mask.channels==1);
    int w=mask.width,h=mask.height,n=max(w,h);
    auto tmp=Mat64f(w,h);
    auto dst=Mat32f(w,h);
    auto values=new double[n];
    auto centers=new int[n];
    auto starts=new double[n];
    foreach(axis;0..2){
        int size=axis?h:w;
        foreach(line;0..(axis?w:h)){
            int count;
            foreach(i;0..size){
                double v=axis?tmp[i,line]:(mask[line,i]?double.infinity:0.0);
                if(!isFinite(v))continue;
                double start=-double.infinity;
                while(count){
                    int p=centers[count-1];
                    start=((v-values[count-1])/(i-p)+double(i)+p)*0.5;
                    if(start>starts[count-1])break;
                    count--;
                }
                starts[count]=count?start:-double.infinity;
                centers[count]=i;values[count]=v;count++;
            }
            int j=0;
            foreach(i;0..size){
                while(j+1<count && starts[j+1]<=i)j++;
                double v=count?values[j]+(double(i)-centers[j])^^2:double.infinity;
                if(axis)dst[i,line]=cast(float)sqrt(v);
                else tmp[line,i]=v;
            }
        }
    }
    return dst;
}

unittest {
    import std.exception : assertThrown;
    auto m=Mat8(6,4).roi(1,0,4,3);
    m.row(0)[]=[1,0,1,0];
    m.row(1)[]=[1,1,1,0];
    m.row(2)[]=[0,0,0,1];
    auto a=m.connectedComponents(4),b=m.connectedComponents();
    assert(a.regions.length==2 && b.regions.length==1);
    assert(a.regions[0].area==5 && a.regions[0].centerX==1);
    assert(b.regions[0].width==4 && b.regions[0].height==3);
    assert(a.labels[2,3]==2 && a.labels[0,2]==1);
    auto s=m.integralImage;
    assert(s.rectSum(0,0,4,3)==6 && s.rectSum(1,1,2,1)==2);
    assertThrown(s.rectSum(1,0,4,3));
    m.fill(1);
    assert(m.distanceTransform[0,0]==float.infinity);
    m[0,0]=0;
    assert(abs(m.distanceTransform[2,3]-3.6055513)<1e-5);
}
