/// CPU ports of ArtifactCore d66e511a. All buffers are row-major.
module kiriscope.studio;
import std.algorithm : min,max,clamp;
import std.math : sqrt,abs,isFinite;
import std.exception : enforce;

enum KeyView { composite, matte, color, status }
enum SpillMode { off, dominant, luma, neutral }
struct StudioKey {
    float[3] color=[0,1,0];
    float tolerance=.28f, softness=.12f, black=0, white=1, recovery=0;
    float strength=.7f, choke=0, blur=0, wrap=0, wrapWidth=4;
    SpillMode spill=SpillMode.dominant;
    KeyView view=KeyView.composite;
    bool bgra,premultiplied;
}
private float safe(float x,float fallback=0){return isFinite(x)?x:fallback;}
private float luma(float r,float g,float b){return r*.299f+g*.587f+b*.114f;}
private float[4] straight(const(float)[] src,size_t i,bool premul){
    float[4] c=src[4*i..4*i+4];
    c[3]=clamp(safe(c[3]),0f,1f);
    if(!isFinite(c[0])||!isFinite(c[1])||!isFinite(c[2]))c[]=0;
    else if(premul)foreach(j;0..3)c[j]=c[3]>1e-6f?c[j]/c[3]:0;
    return c;
}

/// Separate source and destination. Reuse a workspace per concurrent operation.
struct KeyWorkspace {
    private float[] plane,tmp;
    void apply(const(float)[] src,float[] dst,int w,StudioKey p=StudioKey.init){
        enforce(w>0&&src.length&&src.length==dst.length&&src.length%(4L*w)==0&&src.length<int.max);
        enforce(src.ptr+src.length<=dst.ptr||dst.ptr+dst.length<=src.ptr,"overlapping key buffers");
        int n=cast(int)(src.length/4),h=n/w;
        int ri=p.bgra?2:0,bi=2-ri;
        foreach(j;0..3)p.color[j]=clamp(safe(p.color[j],j==1?1:0),0f,1f);
        auto k=p.color;
        float ky=luma(k[0],k[1],k[2]),cb=(k[2]-ky)*.564f,cr=(k[0]-ky)*.713f;
        float tol=clamp(safe(p.tolerance,.28f),0f,1f);
        float end=tol+max(.0001f,safe(p.softness,.12f));
        float black=clamp(safe(p.black),0f,1f),white=clamp(safe(p.white,1),0f,1f);
        if(white<black+.0001f)white=min(1f,black+.0001f);
        float span=max(.0001f,white-black),strength=clamp(safe(p.strength,.7f),0f,1f);
        float recovery=clamp(safe(p.recovery),0f,1f);
        float choke=clamp(safe(p.choke),-1f,1f),blur=clamp(safe(p.blur),0f,2f),wrap=clamp(safe(p.wrap),0f,1f);
        bool finish=abs(choke)>.0001f||blur>.0001f||wrap>.0001f;
        int dominant=k[1]>=max(k[0],k[2])?1:k[0]>=k[2]?ri:bi;
        foreach(i;0..n){
            auto d=dst[4*i..4*i+4];
            if(!isFinite(src[4*i])||!isFinite(src[4*i+1])||!isFinite(src[4*i+2])){d[]=0;continue;}
            auto c=straight(src,i,p.premultiplied);
            float y=luma(c[ri],c[1],c[bi]),u=(c[bi]-y)*.564f-cb,v=(c[ri]-y)*.713f-cr;
            float chroma=sqrt(u*u+v*v),light=abs(y-ky)*.35f;
            float t=clamp((sqrt(chroma*chroma+light*light)-tol)/(end-tol),0f,1f);
            float raw=t*t*(3-2*t),a=clamp((raw-black)/span,0f,1f);
            if(recovery>.0001f&&a>0&&a<1)a+=(raw-a)*recovery;
            float amount=(1-a)*strength;
            if(p.spill!=SpillMode.off&&amount>0&&a<.999f){
                if(p.spill==SpillMode.luma)foreach(j;0..3)c[j]+=(y-c[j])*amount;
                else{
                    float x=c[(dominant+1)%3],z=c[(dominant+2)%3];
                    float goal=p.spill==SpillMode.neutral?(x+z)*.5f:max(x,z);
                    if(c[dominant]>goal){
                        c[dominant]-=(c[dominant]-goal)*amount;
                        if(p.spill==SpillMode.neutral)c[dominant]=max(goal,c[dominant]);
                    }
                }
                foreach(j;0..3)c[j]=max(0f,c[j]);
            }
            d[3]=1;
            final switch(p.view){
                case KeyView.matte:d[0..3]=a;break;
                case KeyView.color:d[0..3]=c[0..3];break;
                case KeyView.status:d[ri]=1-a;d[1]=a;d[bi]=.15f*(1-abs(2*a-1));break;
                case KeyView.composite:
                    d[3]=a*c[3];
                    foreach(j;0..3)d[j]=p.premultiplied&&!finish?c[j]*d[3]:c[j];
                    break;
            }
        }
        if(!finish||p.view!=KeyView.composite)return;
        plane.length=n;tmp.length=n;
        foreach(i;0..n)plane[i]=dst[4*i+3];
        int at(int x,int y){return clamp(y,0,h-1)*w+clamp(x,0,w-1);}
        if(abs(choke)>.0001f){
            int r=max(1,cast(int)(abs(choke)*3+.5f));
            // A square min/max filter is separable, including replicated edges.
            foreach(pass;0..2){
                foreach(y;0..h)foreach(x;0..w){
                    float a=plane[y*w+x];
                    foreach(j;-r..r+1){
                        if(j==0)continue;
                        float v=plane[pass?at(x,y+j):at(x+j,y)];
                        a=choke>0?min(a,v):max(a,v);
                    }
                    tmp[y*w+x]=a;
                }
                auto s=tmp;tmp=plane;plane=s;
            }
        }
        int radius=cast(int)(clamp(safe(p.wrapWidth,4),1f,16f)+.5f);
        foreach(y;0..h)foreach(x;0..w){
            int i=y*w+x;
            float a=plane[i];
            if(blur>.0001f){
                float sum=0;
                foreach(j;-1..2)foreach(l;-1..2)sum+=plane[at(x+l,y+j)];
                a+=(sum/9-a)*(blur*.5f);
            }
            a=clamp(a,0f,1f);
            dst[4*i+3]=a;
            if(wrap>.0001f&&a>.001f&&a<.98f){
                float[3] ambient=0;
                for(int j=-radius;j<=radius;j+=2)for(int l=-radius;l<=radius;l+=2){
                    auto c=straight(src,at(x+l,y+j),p.premultiplied);
                    foreach(z;0..3)ambient[z]+=c[z];
                }
                foreach(z;0..3){
                    ref v=dst[4*i+z];
                    v=max(0f,v+(ambient[z]/((radius+1)*(radius+1))-v)*((1-a)*wrap));
                }
            }
            if(p.premultiplied)foreach(z;0..3)dst[4*i+z]*=a;
        }
    }
}
unittest{
    KeyWorkspace ws;
    float[] src=[0,1,0,1,1,0,0,.5f];
    auto dst=new float[8];
    ws.apply(src,dst,2);
    assert(dst[3]==0&&dst[7]==.5f);
    StudioKey p;p.choke=1;ws.apply(src,dst,2,p);
    assert(dst[7]==0);
}

struct MaskPoint { double x=0,y=0; }
struct MaskSegment {
    MaskPoint end,control1,control2;
    bool cubic;
}
private double squaredDistance(MaskPoint a,MaskPoint b){
    double x=a.x-b.x,y=a.y-b.y;
    return x*x+y*y;
}
private MaskPoint mixPoint(MaskPoint a,MaskPoint b,float t){
    return MaskPoint(a.x+(b.x-a.x)*t,a.y+(b.y-a.y)*t);
}

/// One editable subpath. Close by making the last endpoint equal to start.
struct PathWorkspace {
    private MaskPoint[] poly;
    private float[] lengths;
    void sample(MaskPoint start,const(MaskSegment)[] segments,MaskPoint[] dst){
        enforce(segments.length&&dst.length>=2);
        size_t count=1;
        foreach(ref s;segments)count+=s.cubic?8:1;
        poly.length=count;lengths.length=count;
        poly[0]=start;
        size_t n=1;
        foreach(ref s;segments){
            auto a=poly[n-1];
            if(!s.cubic){poly[n++]=s.end;continue;}
            foreach(j;1..9){
                float t=j*.125f,u=1-t,tt=t*t,uu=u*u;
                float w0=uu*u,w1=3*uu*t,w2=3*u*tt,w3=tt*t;
                poly[n++]=MaskPoint(w0*a.x+w1*s.control1.x+w2*s.control2.x+w3*s.end.x,
                                    w0*a.y+w1*s.control1.y+w2*s.control2.y+w3*s.end.y);
            }
        }
        if(squaredDistance(poly[$-1],start)<.0001)poly[$-1]=start;
        lengths[0]=0;
        foreach(i;1..count)
            lengths[i]=cast(float)(lengths[i-1]+sqrt(squaredDistance(poly[i-1],poly[i])));
        if(lengths[$-1]<1e-6f){dst[]=start;return;}
        // Output distances are monotone, so a single cursor visits each edge once.
        size_t hi=1;
        foreach(i,ref p;dst){
            float d=cast(float)i/(dst.length-1)*lengths[$-1];
            while(hi+1<count&&lengths[hi]<d)++hi;
            float span=lengths[hi]-lengths[hi-1];
            float t=span>1e-6f?clamp((d-lengths[hi-1])/span,0f,1f):0;
            p=mixPoint(poly[hi-1],poly[hi],t);
        }
    }
}

/// Returns whether the renderer should close the interpolated contour.
bool morphMask(const(MaskPoint)[] a,const(MaskPoint)[] b,float t,MaskPoint[] dst){
    enforce(dst.length>=2&&dst.length==min(a.length,b.length)&&isFinite(t));
    bool closed=dst.length>=3&&(squaredDistance(a[0],a[$-1])<.0001||squaredDistance(b[0],b[$-1])<.0001);
    foreach(i,ref p;dst)p=mixPoint(a[i],b[i],t);
    return closed;
}
unittest{
    PathWorkspace s;
    MaskPoint[3] a,b;
    s.sample(MaskPoint(),[MaskSegment(MaskPoint(4,0))],a[]);
    assert(a[1].x==2);
    s.sample(MaskPoint(),[MaskSegment(MaskPoint())],b[]);
    assert(morphMask(a[],b[],.5f,a[])&&a[1].x==1);
}

struct StudioBox {float cx=0,cy=0,halfW=0,halfH=0;}
struct StudioMatch {float x=0,y=0,confidence=0;bool valid;}
/// Float BGRA with the same channel order as ImageF32x4_RGBA.toCVMat().
struct NccWorkspace {
    private float[] patch,scores;
    private double[] search,columns,squares,corr;
    private static float gray(const(float)[] frame,int i){
        return frame[4*i]*.114f+frame[4*i+1]*.587f+frame[4*i+2]*.299f;
    }
    StudioMatch track(const(float)[] prev,const(float)[] next,int w,StudioBox inner,StudioBox outer,bool subpixel=true){
        if(w<=0||!prev.length||prev.length!=next.length||prev.length%(4L*w)||prev.length>int.max)return StudioMatch.init;
        int h=cast(int)(prev.length/(4L*w));
        foreach(box;[inner,outer]){
            if(!(abs(box.cx)<1e8f&&abs(box.cy)<1e8f&&box.halfW>0&&box.halfH>0&&
                 box.halfW<1e8f&&box.halfH<1e8f))return StudioMatch.init;
        }
        int x=cast(int)(inner.cx-inner.halfW),y=cast(int)(inner.cy-inner.halfH);
        int a=cast(int)(2*inner.halfW),b=cast(int)(2*inner.halfH);
        int u=max(0,cast(int)(outer.cx-outer.halfW)),v=max(0,cast(int)(outer.cy-outer.halfH));
        int sw=min(w-u,cast(int)(2*outer.halfW)),sh=min(h-v,cast(int)(2*outer.halfH));
        if(a<=4||b<=4||x<0||y<0||x+a>w||y+b>h||sw<=a||sh<=b)return StudioMatch.init;
        int cols=sw-a+1,rows=sh-b+1;
        patch.length=a*b;search.length=sw*sh;scores.length=cols*rows;
        double sum=0,sq=0;
        foreach(j;0..b)foreach(i;0..a){
            double z=patch[j*a+i]=gray(prev,(j+y)*w+i+x);
            sum+=z;sq+=z*z;
        }
        foreach(j;0..sh)foreach(i;0..sw)search[j*sw+i]=gray(next,(j+v)*w+i+u);
        double mean=sum/(a*b),energy=sq-sum*mean;
        float peak=-2;
        int px=0,py=0;
        columns.length=sw;squares.length=sw;corr.length=cols;
        columns[]=0;squares[]=0;
        foreach(j;0..rows){
            // Retain column sums between adjacent search rows.
            if(j)foreach(i;0..sw){
                auto z=search[(j-1)*sw+i];
                columns[i]-=z;squares[i]-=z*z;
            }
            foreach(r;(j?j+b-1:0)..j+b)foreach(i;0..sw){
                auto z=search[r*sw+i];
                columns[i]+=z;squares[i]+=z*z;
            }
            // Accumulate neighboring candidates together in contiguous lanes.
            int lane=0;
            for(;lane+8<=cols;lane+=8){
                double[8] accum=0;
                foreach(r;0..b)foreach(c;0..a){
                    double p=patch[r*a+c];
                    auto base=(j+r)*sw+c+lane;
                    static foreach(l;0..8)accum[l]+=p*search[base+l];
                }
                static foreach(l;0..8)corr[lane+l]=accum[l];
            }
            foreach(i;lane..cols){
                double dot=0;
                foreach(r;0..b)foreach(c;0..a)dot+=double(patch[r*a+c])*search[(j+r)*sw+i+c];
                corr[i]=dot;
            }
            double s=0,ss=0;
            foreach(i;0..a){s+=columns[i];ss+=squares[i];}
            foreach(i;0..cols){
                if(i){
                    s+=columns[i+a-1]-columns[i-1];
                    ss+=squares[i+a-1]-squares[i-1];
                }
                double variance=ss-s*s/(a*b);
                float score=energy<=double.epsilon*a*b?1:variance<=0?0:
                    cast(float)clamp((corr[i]-mean*s)/sqrt(energy*variance),-1.,1.);
                scores[j*cols+i]=score;
                if(score>peak){peak=score;px=i;py=j;}
            }
        }
        StudioMatch m=StudioMatch(u+px+a/2,v+py+b/2,clamp(peak,0f,1f));
        if(subpixel&&px>0&&py>0&&px+1<cols&&py+1<rows){
            float offset(int step){
                int i=py*cols+px;
                float lo=scores[i-step],hi=scores[i+step],den=2*(2*peak-lo-hi);
                return abs(den)>1e-6f?(hi-lo)/den:0;
            }
            m.x+=offset(1);m.y+=offset(cols);
        }
        m.valid=m.confidence>.3f&&isFinite(m.x)&&isFinite(m.y);
        return m;
    }
}
/// Move the template and its search box together after a valid frame.
void advanceBoxes(ref StudioBox inner,ref StudioBox outer,StudioMatch m){
    if(!m.valid)return;
    outer.cx+=m.x-inner.cx;outer.cy+=m.y-inner.cy;
    inner.cx=m.x;inner.cy=m.y;
}
unittest{
    NccWorkspace ws;
    auto a=new float[24*24*4];a[]=0;
    auto b=a.dup;
    a[4*(12*24+12)]=1;b[4*(12*24+14)]=1;
    auto inner=StudioBox(12,12,4,4),outer=StudioBox(12,12,8,8);
    auto m=ws.track(a,b,24,inner,outer);
    assert(m.valid&&abs(m.x-14)<.001f);
    advanceBoxes(inner,outer,m);
    assert(outer.cx==14);
    assert(!ws.track(a,b,24,StudioBox.init,outer).valid);
}



enum VertexChannel { position, incoming, outgoing }
enum MaskEase { step, linear, bezier }
private struct MaskKey { double time; MaskPoint value; MaskEase ease; }

/// Tangents are relative to the vertex. Time-Bezier follows the original
/// linear fallback. At an internal key Step uses the preceding segment.
struct MaskCurve {
    MaskPoint initial;
    private MaskKey[] keys;
    void put(double time,MaskPoint value,MaskEase ease=MaskEase.bezier){
        if(!isFinite(time)||!isFinite(value.x)||!isFinite(value.y))return;
        size_t index;
        foreach(ref k;keys){
            if(abs(k.time-time)<.0001){k.value=value;k.ease=ease;return;}
            if(k.time<time)++index;
        }
        keys=keys[0..index]~MaskKey(time,value,ease)~keys[index..$];
    }
    bool erase(double time){
        foreach(i,k;keys)if(abs(k.time-time)<.0001){
            keys=keys[0..i]~keys[i+1..$];
            return true;
        }
        return false;
    }
    MaskPoint sample(double time)const{
        if(!keys.length)return initial;
        if(time<=keys[0].time)return keys[0].value;
        if(time>=keys[$-1].time||!isFinite(time))return keys[$-1].value;
        size_t low=0,high=keys.length-1;
        while(high-low>1){
            auto mid=low+(high-low)/2;
            if(keys[mid].time<time)low=mid;else high=mid;
        }
        auto a=keys[low],b=keys[high];
        if(a.ease==MaskEase.step)return a.value;
        double t=(time-a.time)/(b.time-a.time);
        return MaskPoint(a.value.x+(b.value.x-a.value.x)*t,a.value.y+(b.value.y-a.value.y)*t);
    }
}

struct RotoContour {
    private struct Vertex {int id;MaskCurve[3] curves;}
    private Vertex[] vertices;
    private int lastId;
    bool closed=true;
    size_t length()const{return vertices.length;}
    int idAt(size_t i)const{enforce(i<length);return vertices[i].id;}
    int insertAfter(int after,MaskPoint position,MaskPoint incoming=MaskPoint.init,MaskPoint outgoing=MaskPoint.init){
        enforce(lastId<int.max);
        Vertex v;
        v.id=++lastId;
        foreach(i,p;[position,incoming,outgoing])
            v.curves[i].initial=MaskPoint(isFinite(p.x)?p.x:0,isFinite(p.y)?p.y:0);
        size_t index=length;
        foreach(i,item;vertices)if(item.id==after){index=i+1;break;}
        vertices=vertices[0..index]~v~vertices[index..$];
        return v.id;
    }
    bool removeVertex(int id){
        foreach(i,item;vertices)if(item.id==id){
            vertices=vertices[0..i]~vertices[i+1..$];return true;
        }
        return false;
    }
    ref MaskCurve channel(int id,VertexChannel which){
        enforce(cast(uint)which<3);
        foreach(ref v;vertices)if(v.id==id)return v.curves[which];
        throw new Exception("Unknown contour vertex");
    }
    /// Write cubic segments in path order and return the start point.
    MaskPoint segmentsAt(double time,MaskSegment[] segments)const{
        enforce(length>=2&&segments.length==(closed?length:length-1));
        auto first=vertices[0].curves[0].sample(time),a=first;
        foreach(i,ref seg;segments){
            auto j=(i+1)%length;
            auto b=vertices[j].curves[0].sample(time);
            auto u=vertices[i].curves[2].sample(time),v=vertices[j].curves[1].sample(time);
            seg=MaskSegment(b,MaskPoint(a.x+u.x,a.y+u.y),MaskPoint(b.x+v.x,b.y+v.y),true);
            a=b;
        }
        return first;
    }
}
unittest{
    RotoContour r;
    auto a=r.insertAfter(0,MaskPoint(1,2)),b=r.insertAfter(a,MaskPoint(5,6));
    int c=r.insertAfter(a,MaskPoint());
    assert(r.idAt(1)==c&&r.idAt(2)==b&&r.removeVertex(c));
    r.channel(a,VertexChannel.position).put(1,MaskPoint(5,6));
    r.channel(a,VertexChannel.position).put(0,MaskPoint(1,2));
    r.channel(a,VertexChannel.outgoing).put(0,MaskPoint(2,1));
    MaskSegment[2] seg;
    assert(r.segmentsAt(.5,seg[])==MaskPoint(3,4));
    assert(seg[0].control1==MaskPoint(5,5)&&seg[1].end==MaskPoint(3,4));
    assert(r.channel(a,VertexChannel.position).erase(1));
}
