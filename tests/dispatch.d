import kiriscope;
import kiriscope.compute : Context,Backend;
import std.exception : enforce;
import std.stdio : writeln;

void main(){
    auto f=new AutoFilter("build/kiri_filters.dll",1);
    scope(exit)f.close();
    auto devices=[DeviceLibrary(Backend.cuda,"build/kiri_cuda.dll"),
                  DeviceLibrary(Backend.vulkan,"build/kiri_vk.dll"),
                  DeviceLibrary(Backend.directX12,"build/kiri_dx12.dll")];
    uint seed=143;
    foreach(c;1..5){
        auto src=Mat8(47,37,c).roi(1,2,43,31);
        foreach(y;0..src.height)foreach(ref p;src.row(y)){
            seed=1664525*seed+1013904223;p=cast(ubyte)(seed>>24);
        }
        auto dst=Mat8(47,37,c).roi(2,1,43,31);
        double[] k=[0.,1.,0.,2.,-5.,4.,0.,-1.,0.];
        foreach(i;0..(c==1?6:5)){
            f.process(src,dst,cast(FilterKind)i,2,57,15,i==1?k:null,i==1?3:0);
            enforce(f.trials.length==2 && !f.trials[1].failure.length && f.trials[1].maxError==0);
        }
        if(c<3)continue;
        foreach(d;devices){
            auto pipe=new AsyncColorVideo([d],3,64,1);
            scope(exit)pipe.close();
            auto refPipe=new ColorVideo(null,64,1);
            scope(exit)refPipe.close();
            Mat8[3] expected;
            foreach(i;0..3){
                src.row(0)[]=cast(ubyte)(i*50);
                enforce(pipe.submit(src,i==2));
                refPipe.push(src,expected[i],i==2);
            }
            foreach(i;0..3){
                enforce(pipe.receive(dst));
                enforce(imageError(expected[i],dst)<=1);
            }
            enforce(!pipe.trials[1].failure.length && pipe.trials[1].maxError<=1);
        }
    }
    auto frame=Image(320,180,3);
    foreach(ref p;frame.pixels){seed=1664525*seed+1013904223;p=cast(ubyte)(seed>>24);}
    auto graph=new AutoContext!Mat8((Context ctx,ref Mat8 dst){
        auto result=ctx.upload(frame).gray.edges.threshold(120).download();
        dst=Mat8.wrap(result.pixels,320,180);
    },&imageError,devices);
    scope(exit)graph.close();
    Mat8 output;
    graph.process(output);
    foreach(t;graph.trials){writeln(t);enforce(!t.failure.length && t.maxError==0);}
    writeln("dispatch passed");
}
