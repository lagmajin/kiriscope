module kiriscope.portable;
import kiriscope.compute : Context,Backend,ResidentLK;
import kiriscope.spectral : SpectrumValue;
import kiriscope.mat : Mat64f,Mat8;
import kiriscope.features : OrbPoint,BinaryMatch,pattern;
import std.math : round;
import std.exception : enforce;

/// Single-precision compute through Vulkan or DirectX 12.
final class PortableVision {
    private alias Step=Context.VisionStep;
    private Context ctx,orb,spectrum;
    private int fftWidth,fftHeight;
    bool fusedPyramid=true;
    private Backend device;
    private string library;
    private int[2] limits;
    private int width,height;
    private bool paired;
    private bool closed;
    bool sharedMemory=true;
    bool batchOrb=true;
    bool cooperativeDescriptors=true;
    bool pairedButterflies=true;
    bool groupedRadices=true;
    bool foldTranspose=true;
    bool radixFive=false;
    bool tripleTranspose=true;
    bool fuseFirstStage=true;
    bool directFinalFive=true;
    bool optimizeUHD=true;
    bool scatterRows=true,scatterColumns=true;
    bool fixedRows=true,fixedColumns=true;
    bool parallelSelection=true;
    bool transposeColumns=true;
    this(Backend backend,string path){
        enforce(backend==Backend.vulkan || backend==Backend.directX12);
        device=backend;library=path;
        ctx=Context.open(backend,path);
    }
    void close(){
        if(closed)return;
        if(orb !is null)orb.close();
        if(spectrum !is null)spectrum.close();
        ctx.close();closed=true;
    }

    private Step[] plan(int w,int h,bool cosine,bool inverse){
        enforce(w>0 && h>0 && w<=16384 && h<=16384 && long(w)*h<=(1<<24));
        Step[] steps;
        if(cosine)steps~=Step(23,w,h,inverse);
        uint pairedFlag=pairedButterflies?0x80000000u:0;
        if(directFinalFive)pairedFlag|=0x08000000u;
        if(fuseFirstStage)pairedFlag|=0x10000000u;
        if(radixFive || (optimizeUHD && w==3840 && h==2160))pairedFlag|=0x20000000u;
        if(groupedRadices)pairedFlag|=0x40000000u;
        foreach(axis;0..2){
            int n=axis?h:w;
            bool flip=axis==1 && transposeColumns && sharedMemory && n>1024 && n<=4096 && w>=256;
            int tail=n;
            foreach(f;[2,3,5,7])while(tail%f==0)tail/=f;
            if(sharedMemory && n<=1024 && tail==1){
                if(n>1)steps~=Step(38,w,h,pairedFlag|cast(uint)(axis|(inverse?2:0)));
                continue;
            }
            // DIT: transform interleaved subsequences, then combine globally.
            if(sharedMemory && n>1024 && n<=4096 && tail==1){
                int parts=(n+1023)/1024;
                while(n%parts)parts++;
                int flags=(flip?0:axis)|(inverse?2:0);
                if(flip){
                    if(foldTranspose && steps.length && steps[$-1].op==53)
                        steps[$-1].op=54; // Finish row FFT and transpose all four outputs.
                    else steps~=Step(41,w,h,0);
                }
                int tw=flip?h:w,th=flip?w:h;
                uint schedule=optimizeUHD && w==3840 && h==2160 && directFinalFive && groupedRadices &&
                    (axis?fixedColumns:fixedRows)?0x04000000u:0;
                if(schedule && (axis?scatterColumns:scatterRows))schedule|=0x02000000u;
                steps~=Step(38,tw,th,schedule|pairedFlag|cast(uint)(((parts-1)<<2)|flags));
                steps~=Step(flip?(tripleTranspose && parts==3?55:41):(groupedRadices && !axis && parts==4?53:22),tw,th,cast(uint)(((n/parts)<<18)|(parts<<2)|flags));
                continue;
            }
            for(int span=1;span<n;){
                int remaining=n/span,r=2;
                while(r<remaining && remaining%r)r++;
                steps~=Step(22,w,h,cast(uint)((span<<18)|(r<<2)|(inverse?2:0)|axis));
                span*=r;
            }
        }
        if(cosine)steps~=Step(24,w,h,inverse);
        return steps;
    }
    private void transform(uint[] data,int w,int h,bool cosine,bool inverse){
        ctx.visionRun(data,data,plan(w,h,cosine,inverse));
    }
    /// Upload a row-major interleaved complex plane. Independent of one-shot calls.
    void stageSpectrum(float[] samples,int w,int h){
        enforce(!closed && w>0 && h>0 && w<=16384 && h<=16384 &&
                2L*w*h==samples.length && samples.length<=(1u<<25));
        if(spectrum is null)spectrum=Context.open(device,library);
        spectrum.spectrumUpload(cast(uint[])samples,cast(uint)samples.length);
        fftWidth=w;fftHeight=h;
    }
    void residentFFT(bool inverse=false){
        enforce(!closed && fftWidth>0);
        spectrum.spectrumApply(plan(fftWidth,fftHeight,false,inverse));
    }
    /// Multiply unshifted complex bins by a Gaussian or its complement.
    /// Sigma is measured in cycles per pixel. Call after residentFFT().
    void frequencyFilter(float sigma,bool highPass=false){
        applyGain(sigma,highPass?1:0);
    }
    /// Unit amount unsharp masking in the unshifted spectrum.
    void frequencySharpen(float sigma){applyGain(sigma,2);}
    void frequencyBand(float lower,float upper){
        enforce(lower>=1e-6f && lower<upper && upper<=1);
        enforce(!closed && fftWidth>0);
        // Dimensions fit in 16 bits. Pack the second FP32 coefficient in the spare halves.
        float a=.5f/(lower*lower),b=.5f/(upper*upper);
        uint bits=*cast(uint*)&a;
        spectrum.spectrumApply([Step(52,fftWidth|(bits<<16),fftHeight|(bits&0xffff0000u),*cast(uint*)&b)]);
    }
    private void applyGain(float sigma,int mode){
        enforce(sigma>=1e-6f && sigma<=1.0f,"Expected sigma in [1e-6,1]");
        float scale=0.5f/(sigma*sigma);
        enforce(!closed && fftWidth>0);
        spectrum.spectrumApply([Step(mode==2?51:47+mode,fftWidth,fftHeight,*cast(uint*)&scale)]);
    }
    void readSpectrum(float[] samples){
        enforce(!closed && fftWidth>0 && samples.length==2L*fftWidth*fftHeight);
        spectrum.spectrumRead(cast(uint[])samples);
    }
    /// Interleaved real/imaginary FP32 pairs, row-major.
    void fft32InPlace(float[] samples,int w,int h,bool inverse=false){
        enforce(w>0 && h>0 && w<=16384 && h<=16384 && 2L*w*h==samples.length);
        transform(cast(uint[])samples,w,h,false,inverse);
    }
    void fft2InPlace(SpectrumValue[] samples,int w,int h,bool inverse=false){
        enforce(w>0 && h>0 && long(w)*h==samples.length && samples.length<=(1<<24));
        auto data=new float[2*samples.length];
        foreach(i,x;samples){data[i*2]=cast(float)x.re;data[i*2+1]=cast(float)x.im;}
        transform(cast(uint[])data,w,h,false,inverse);
        foreach(i,ref x;samples)x=SpectrumValue(data[2*i],data[2*i+1]);
    }
    Mat64f dct2(const Mat64f src,bool inverse=false){
        enforce(!src.empty && src.channels==1 && long(src.width)*src.height<=(1<<24));
        auto dst=src.clone();
        auto data=new float[dst.pixels.length*2];
        foreach(i,x;dst.pixels){data[2*i]=cast(float)x;data[2*i+1]=0;}
        transform(cast(uint[])data,src.width,src.height,true,inverse);
        foreach(i,ref x;dst.pixels)x=data[2*i];
        return dst;
    }

    /// Two persistent banks. Changing dimensions invalidates both banks.
    void stageOrb(int slot,const Mat8 src,int limit=500,int levels=4,int threshold=20){
        enforce(!closed && (slot==0 || slot==1) && !src.empty && src.channels==1);
        enforce(limit>0 && limit<=4096 && levels>0 && levels<=32 && threshold>=0 && threshold<=255);
        enforce(src.width<=16384 && src.height<=16384 && long(src.width)*src.height<=((1<<25)-180240)/4);
        if(orb is null)orb=Context.open(device,library);
        if(width!=src.width || height!=src.height){
            width=src.width;height=src.height;limits[]=0;
        }
        limits[slot]=0;paired=false;
        int n=width*height;
        auto input=new uint[1026+(n+3)/4];
        input[0]=width;input[1]=height;
        foreach(i,q;pattern){input[2+2*i]=cast(uint)q.x;input[3+2*i]=cast(uint)q.y;}
        auto pixels=cast(ubyte[])input[1026..$];
        foreach(y;0..height)pixels[y*width..(y+1)*width]=src.row(y)[];
        orb.orbUpload(input,180240+4*n);
        double factor=1;
        foreach(l;0..levels){
            int w=cast(int)round(width/factor),h=cast(int)round(height/factor);
            if(l && (w<33 || h<33))break;
            uint param=slot|((limit-1)<<1)|(threshold<<13)|(l<<21)|((levels-1)<<26);
            if(w<33 || h<33){orb.orbDispatch(29,w,h,param);break;}
            if(!parallelSelection)param|=0x80000000u;
            if(batchOrb)orb.orbDispatch(cooperativeDescriptors?(fusedPyramid?43:42):39,w,h,param);
            else foreach(op;29..36)orb.orbDispatch(op,w,h,param);
            factor*=1.2;
        }
        limits[slot]=limit;
    }
    /// Detect and seed a rolling Lucas-Kanade stream. Null means no corners.
    /// Close the stream before changing the staged ORB dimensions.
    ResidentLK trackOrb(const Mat8 first,int limit=500,int levels=4,int threshold=20){
        stageOrb(0,first,limit,levels,threshold);
        uint[1] count;
        orb.orbDownload(count[]);
        enforce(count[0]<=limit);
        return count[0]?new ResidentLK(orb,width,height,count[0]):null;
    }
    void pairOrb(int maxDistance=64){
        enforce(!closed && limits[0] && limits[1] && maxDistance>=0 && maxDistance<=256);
        paired=false;
        if(batchOrb)orb.orbDispatch(40,1,1,maxDistance);
        else{
            orb.orbDispatch(36,1,1,0);
            orb.orbDispatch(37,1,1,maxDistance);
        }
        paired=true;
    }
    BinaryMatch[] readMatches(){
        enforce(paired && !closed);
        auto buf=new uint[16+2*limits[0]];
        orb.orbDownload(buf,true);
        enforce(buf[2]<=limits[0]);
        auto result=new BinaryMatch[buf[2]];
        foreach(i,ref m;result){
            uint packed=buf[17+i*2];
            m=BinaryMatch(buf[16+i*2],packed&65535,cast(int)(packed>>16));
        }
        return result;
    }
    OrbPoint[] readPoints(int slot){
        enforce(!closed && (slot==0 || slot==1) && limits[slot]>0);
        int start=8208+slot*4096*12;
        auto buf=new uint[start+12*limits[slot]];
        orb.orbDownload(buf);
        enforce(buf[slot]<=limits[slot]);
        auto result=new OrbPoint[buf[slot]];
        auto fp=cast(float[])buf;
        foreach(i,ref p;result){
            auto j=start+i*12;
            p=OrbPoint(fp[j],fp[j+1],fp[j+2],cast(int)(buf[j+3]>>8),cast(int)(buf[j+3]&255));
            foreach(k;0..4)p.bits[k]=buf[j+4+2*k]|(ulong(buf[j+5+2*k])<<32);
        }
        return result;
    }
    OrbPoint[] detectOrb(Mat8 src,int limit=500,int levels=4,int threshold=20){
        stageOrb(0,src,limit,levels,threshold);
        return readPoints(0);
    }

    BinaryMatch[] matchOrb(const(OrbPoint)[] a,const(OrbPoint)[] b,bool mutual=true,int maxDistance=256){
        enforce(a.length<=65535 && b.length<=65535 && maxDistance>=0 && maxDistance<=256);
        if(!a.length || !b.length)return null;
        auto data=new uint[8*(a.length+b.length)];
        size_t cursor;
        foreach(points;[a,b])foreach(ref p;points)foreach(word;p.bits){
            data[cursor++]=cast(uint)word;data[cursor++]=cast(uint)(word>>32);
        }
        auto indices=new uint[a.length+b.length];
        ctx.visionRun(data,indices,[Step(28,cast(uint)indices.length,1,cast(uint)a.length)]);
        BinaryMatch[] pairs;
        foreach(i,v;indices[0..a.length]){
            uint j=v&65535;
            if((v>>16)<=maxDistance && (!mutual || (indices[a.length+j]&65535)==i))
                pairs~=BinaryMatch(i,j,cast(int)(v>>16));
        }
        return pairs;
    }
}
