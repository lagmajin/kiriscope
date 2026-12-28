import kiriscope;
import kiriscope.compute : Backend;
import std.stdio : writeln;

void main(){
    auto a=Mat8(128,128);
    uint seed=5;
    foreach(ref p;a.pixels){
        seed=seed*1664525+1013904223;
        p=cast(ubyte)(seed>>24);
    }
    auto f=new VectorFilters;
    Mat8 small,sharp,mask;
    f.resizeInto(a,small,64,64);
    f.convolveInto(small,sharp,[0.,-1.,0.,-1.,5.,-1.,0.,-1.,0.],3);
    f.morphInto(sharp,mask,2,true);
    auto points=detectOrb(a);
    auto pairs=matchOrb(points,detectOrb(small),true,64);
    writeln("cross-scale matches ",pairs.length);

    auto plane=Mat64f(64,64);
    auto z=new SpectrumValue[4096];
    foreach(i,p;mask.pixels){
        plane.pixels[i]=p;
        z[i]=SpectrumValue(p,0);
    }
    fft2InPlace(z,64,64);
    auto coeff=dct2(plane);
    writeln("DC ",z[0]," / ",coeff.pixels[0]);

    // Only pass trusted backend binaries. Omit candidates to run on CPU.
    auto video=new GrayVideo([DeviceLibrary(Backend.cuda,"build/kiri_cuda.dll")]);
    scope(exit)video.close();
    Mat8 output;
    video.push(small,output,true);
    video.push(sharp,output);
    writeln(video.backend," ",video.trials);
}
