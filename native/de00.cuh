// Included by accelerate.cu. Keep tetrahedral interpolation in FP32 and
// compute D65 Lab, CIEDE2000 and the reduction in FP64.
namespace de00 {
__device__ double linear(double x){return x<=.04045?x/12.92:pow((x+.055)/1.055,2.4);}
__device__ double curve(double x){return x>216./24389?cbrt(x):(841./108)*x+4./29;}
__device__ double3 lab(const float* p,bool p3){
    double r=linear(p[0]),g=linear(p[1]),b=linear(p[2]);
    double x=p3?.486570949*r+.265667693*g+.198217285*b:.412390799*r+.357584339*g+.180480788*b;
    double y=p3?.228974564*r+.691738522*g+.079286914*b:.212639006*r+.715168679*g+.072192315*b;
    double z=p3?.045113382*g+1.043944369*b:.019330819*r+.119194780*g+.950532152*b;
    double fy=curve(y);
    return make_double3(116*fy-16,500*(curve(x/.950455927)-fy),200*(fy-curve(z/1.089057751)));
}
constexpr double rad=3.14159265358979323846/180;
__device__ double ratio(double c){
    double t=c/25,u=t*t,v=u*u*u*t;
    return sqrt(v/(1+v));
}
__device__ double hue(double a,double b){
    if(!a&&!b)return 0;
    double h=atan2(b,a)/rad;
    return h<0?h+360:h;
}
__device__ double difference(double3 x,double3 y){
    double c1=sqrt(x.y*x.y+x.z*x.z),c2=sqrt(y.y*y.y+y.z*y.z);
    double scale=1+.5*(1-ratio((c1+c2)/2)),a=x.y*scale,b=y.y*scale;
    c1=sqrt(a*a+x.z*x.z);c2=sqrt(b*b+y.z*y.z);
    double h1=hue(a,x.z),h2=hue(b,y.z),dh=h2-h1,h=h1+h2;
    if(!c1||!c2)dh=0;
    else{
        if(fabs(dh)>180){dh+=dh>0?-360:360;h+=h<360?360:-360;}
        h/=2;
    }
    double l=(x.x+y.x)/2-50,c=(c1+c2)/2;
    double t=1-.17*cos((h-30)*rad)+.24*cos(2*h*rad)+.32*cos((3*h+6)*rad)-.20*cos((4*h-63)*rad);
    double dl=(y.x-x.x)/(1+.015*l*l/sqrt(20+l*l));
    double dc=(c2-c1)/(1+.045*c);
    double dH=2*sqrt(c1*c2)*sin(dh*rad/2)/(1+.015*c*t);
    double q=(h-275)/25,rt=-2*ratio(c)*sin(60*rad*exp(-q*q));
    return sqrt(dl*dl+dc*dc+dH*dH+rt*dc*dH);
}
__global__ void evaluate(const float* cube,const float* map,int n,const float* probes,
                         const float* truth,int count,bool p3,double2* blocks){
    int lane=threadIdx.x,id=blockIdx.x*256+lane;
    double e=0;
    if(id<count){
        int stride[]={1,n,n*n},base=0;
        float f[3],out[3];
        #pragma unroll
        for(int a=0;a<3;a++){
            float s=probes[3*id+a],v=s*(n-1);
            if(map){
                float u=s*128;
                int k=min(127,int(u));
                const float* m=map+129*a;
                v=m[k]+(u-k)*(m[k+1]-m[k]);
            }
            int j=min(n-2,int(v));base+=stride[a]*j;f[a]=v-j;
        }
        #pragma unroll
        for(int i=0;i<3;i++){
            int a=i&1;
            if(f[a]<f[a+1]){
                float tmp=f[a];f[a]=f[a+1];f[a+1]=tmp;
                int k=stride[a];stride[a]=stride[a+1];stride[a+1]=k;
            }
        }
        int b=base+stride[0],d=b+stride[1];
        for(int j=0;j<3;j++)out[j]=cube[3*base+j]*(1-f[0])+cube[3*b+j]*(f[0]-f[1])+
            cube[3*d+j]*(f[1]-f[2])+cube[3*(d+stride[2])+j]*f[2];
        e=difference(lab(out,p3),lab(truth+3*id,p3));
    }
    __shared__ double2 buf[256];
    buf[lane]=make_double2(e,e);
    __syncthreads();
    for(int k=128;k;k>>=1){
        if(lane<k){
            buf[lane].x+=buf[lane+k].x;
            buf[lane].y=fmax(buf[lane].y,buf[lane+k].y);
        }
        __syncthreads();
    }
    if(!lane)blocks[blockIdx.x]=buf[0];
}
struct Workspace{
    Allocation<float> cube,map,probes,truth;
    Allocation<double2> blocks;
};
}
KAPI de00::Workspace* kiri_de00_open(){return new(std::nothrow) de00::Workspace;}
KAPI void kiri_de00_close(de00::Workspace* s){delete s;}
KAPI int kiri_de00(de00::Workspace* s,const float* cube,const float* map,int n,
                   const float* probes,const float* truth,int count,int p3,double2* output){
    if(!s||!cube||n<2||n>129||!probes||!truth||count<1||count>INT_MAX/3||!output)return -1;
    try{
        int blocks=(count+255)/256;
        s->cube.upload(cube,3*n*n*n);
        if(map)s->map.upload(map,387);
        s->probes.upload(probes,3*count);s->truth.upload(truth,3*count);
        s->blocks.resize(blocks);
        de00::evaluate<<<blocks,256>>>(s->cube.p,map?s->map.p:nullptr,n,s->probes.p,s->truth.p,count,p3,s->blocks.p);
        if(cudaGetLastError())return -2;
        s->blocks.read(output,blocks);return 0;
    }catch(...){return -3;}
}
