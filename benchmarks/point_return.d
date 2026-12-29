import kiriscope.anchorflow,kiriscope.mat,kiriscope.compute,kiriscope.tracking;
import std.stdio,std.file,std.math,std.algorithm,std.datetime.stopwatch,std.exception;
extern(C) void* seqOpen();
extern(C) void seqClose(void*);
extern(C) int seqSeed(void*,int,int,ubyte*,float*,int);
extern(C) int seqStep(void*,int,int,int,ubyte*,float*);
enum w=512,h=288,n=w*h;
void main(string[] args){
    // Only read the two known little-endian array records. Never unpickle code.
    auto f=File(args[1],"rb");
    auto log=File("build/point_return.csv","w"),details=File("build/point_errors.csv","w");
    log.writeln("clip,method,points,us,returns,within4,within8,wrong4,missing,hidden_reports,hidden,visible_correct4,visible");
    details.writeln("clip,method,query,frame,found,error_px");
    auto ctx=Context.open(Backend.cuda,"build/kiri_cuda.dll");
    scope(exit)ctx.close();
    foreach(name;["libby","bmx-trees"]){
        int len=name=="libby"?49:80;
        auto raw=cast(ubyte[])read("build/"~name~".gray");
        enforce(raw.length==len*n);
        auto xy=new float[25*len*2],occ=new ubyte[25*len];
        void block(T)(T[] a){
            uint[1] bytes;
            enforce(f.rawRead(bytes[]).length==1 && bytes[0]==a.length*T.sizeof);
            enforce(f.rawRead(a).length==a.length);
        }
        f.seek((name=="libby"?2148076939L:1889779655L)-4);
        block(xy);f.seek(33,SEEK_CUR);block(occ);
        Point truth(int j){return Point(xy[2*j]*w-.5,xy[2*j+1]*h-.5);}
        Point[] seeds;
        int[] ids;
        float[] init;
        foreach(j;0..25)if(!occ[j*len]){
            auto p=truth(j*len);
            enforce(p.x>=6 && p.x<w-6 && p.y>=6 && p.y<h-6);
            seeds~=p;ids~=j;init~=cast(float)p.x;init~=cast(float)p.y;
        }
        auto first=Mat8.wrap(raw[0..n],w,h),mask=Mat8(w,h);
        mask.pixels[]=1;
        foreach(mode;0..14){
            double[] times;
            foreach(rep;0..4){
                auto cv=mode==0?seqOpen():null;
                scope(exit)if(cv)seqClose(cv);
                auto lk=mode==1?new ResidentLK(ctx,w,h,seeds):null;
                scope(exit)if(lk !is null)lk.close();
                if(mode==0)enforce(cv && seqSeed(cv,w,h,first.pixels.ptr,init.ptr,cast(int)ids.length)==ids.length);
                if(lk !is null)lk.start(first.pixels);
                auto bank=mode>=2?new PatchMemory(first,mask,seeds):null;
                if(mode>=3){bank.contextCheck=true;bank.jointMotion=mode>=5 && mode<8;bank.adaptContext=mode>=8;bank.compactContext=mode>=11;
                    bank.minCorrelation=[.72,.55,.45,.50,.55,.55,.60,.65,.55,.60,.65][mode-3];}
                auto temp=new float[3*ids.length];
                auto flow=new FlowResult[ids.length];
                int count,good,near,miss,hidden,fp,visible,correct;
                long ns;
                foreach(t;1..len){
                    auto frame=Mat8.wrap(raw[t*n..(t+1)*n],w,h);
                    auto clock=StopWatch(AutoStart.yes);
                    if(mode==0){
                        enforce(seqStep(cv,1,w,h,frame.pixels.ptr,temp.ptr)==ids.length);
                        foreach(i,ref p;flow)p=FlowResult(Point(temp[3*i],temp[3*i+1]),0,temp[3*i+2]!=0);
                    }else if(mode==1){lk.advance(frame.pixels);lk.download(flow);}
                    else bank.advance(frame,flow,mode==4?28:20);
                    ns+=clock.peek.total!"nsecs";
                    foreach(i,id;ids){
                        int j=id*len+t;
                        auto p=flow[i];
                        if(occ[j]){hidden++;fp+=p.found;continue;}
                        auto q=truth(j);
                        double d=hypot(p.position.x-q.x,p.position.y-q.y);
                        ++visible;correct+=p.found && d<=4;
                        if(!occ[j-1])continue;
                        count++;miss+=!p.found;good+=p.found && d<=4;near+=p.found && d<=8;
                        if(rep==3)details.writefln("%s,%d,%d,%d,%s,%.4f",name,mode,id,t,p.found,p.found?d:-1.);
                    }
                }
                if(rep)times~=ns/1000./(len-1);
                if(rep==3){
                    sort(times);
                    log.writefln("%s,%d,%d,%.2f,%d,%d,%d,%d,%d,%d,%d,%d,%d",name,mode,ids.length,times[1],count,good,near,count-miss-good,miss,fp,hidden,correct,visible);
                    log.flush();
                }
            }
        }
    }
}
