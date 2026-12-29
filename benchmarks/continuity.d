import kiriscope;
import kiriscope.anchorflow;
import kiriscope.compute : Backend,Context;
import std.file : read;
import std.stdio,std.math,std.algorithm,std.datetime.stopwatch,std.exception;
extern(C) void* seqOpen();
extern(C) void seqClose(void*);
extern(C) int seqStep(void*,int,int,int,const(ubyte)*,float*);
extern(C) double queueAsyncRef(int,int,int,ubyte*,ubyte*,int);
extern(C) double queueRef(int,int,int,ubyte*,ubyte*);

enum lib="build/kiri_cuda.dll",accel="build/kiri_accel.dll";
enum w=640,h=360;
void tracks(bool live,bool probe=false){
    auto diag=File("build/gap_"~(probe?"probe":live?"live":"translation")~".csv","w");
    diag.writeln("name,method,prior,both,median_displacement,clean_comparable,within_2px");
    auto log=File(probe?"build/reentry.csv":live?"build/roundtrip.csv":"build/continuity.csv","w");
    if(!live)log.writeln("clip,method,frames,us_per_frame,seeds,visible_slots,correct,wrong,hidden_slots,false_visible,returns,first_correct,searches,reseeds");
    if(live)log.writeln("clip,method,frames,us_per_frame,seeds,final_correct,final_wrong,final_missing,hidden_slots,false_visible,first_reported,searches,reseeds");
    auto ctx=Context.open(Backend.cuda,lib);
    scope(exit)ctx.close();
    foreach(name;["bear","backpack","paragliding-launch"]){
        auto raw=cast(ubyte[])read("build/"~name~(live?".full.gray":".gray"));
        auto first=Mat8.wrap(raw[0..w*h],w,h);
        auto next=Mat8(w,h);
        auto readFrame=read("build/"~(name=="bear"?"backpack":"bear")~".gray");
        foreach(mode;probe?[-1,1,2]:[0,-2,1,2]){
            auto refImpl=mode==2?seqOpen():null;
            scope(exit)if(refImpl)seqClose(refImpl);
            auto gpu=mode==0?new CudaVision(accel):null;
            scope(exit)if(gpu !is null)gpu.close();
            auto plain=mode==0?gpu.trackOrb(first,ctx):null;
            scope(exit)if(plain !is null)plain.close();
            auto anchored=mode!=0 && mode!=2?new CudaAnchorFlow(ctx,accel,first,500,30,mode!=-1,mode!=-2 && mode!=-1):null;
            scope(exit)if(anchored !is null)anchored.close();
            Point[] origin;
            auto tmp=new float[1500];
            AnchorConsensus gate;
            if(mode==0){
                foreach(p;gpu.readPoints(0))origin~=Point(p.x,p.y);
            }else if(anchored !is null)origin=anchored.origins.dup;
            else{
                enforce(refImpl !is null);
                int n=seqStep(refImpl,0,w,h,first.pixels.ptr,tmp.ptr);
                enforce(n>=8);
                foreach(i;0..n)origin~=Point(tmp[3*i],tmp[3*i+1]);
                gate=AnchorConsensus(origin);gate.retain(first);
            }
            auto outFlow=new FlowResult[origin.length],matched=outFlow.dup;
            void step(int op,FlowResult[] dest){
                enforce(seqStep(refImpl,op,w,h,next.pixels.ptr,tmp.ptr)==origin.length);
                foreach(i,ref p;dest)p=FlowResult(Point(tmp[3*i],tmp[3*i+1]),0,tmp[3*i+2]!=0);
            }
            long ns;
            auto pre=outFlow.dup;
            int ok,wrong,hidden,falseVisible,slots,returns,firstOK,searches,reseeds;
            bool lastHidden;
            int end=cast(int)(raw.length/(w*h))-1;
            int frames=live?2*end:300;
            enforce(!live || end>=50);
            foreach(i;1..frames+1){
                int x=abs(i%80-40)-40,y=22-abs(i%44-22);
                int phase=i%100;
                bool blocked=probe?(i>=frames-20 && i<frames):live?(i>=end-10 && i<end+10):(phase>=56 && phase<76);
                next.pixels[]=0;
                if(blocked){
                    auto distractor=cast(ubyte[])readFrame;
                    next.pixels[]=distractor[0..w*h];
                }else if(probe && i==frames){
                    x=-11;y=7;
                    foreach(row;y..h)next.row(row)[0..w+x]=first.row(row-y)[-x..w];
                }else if(live){
                    size_t offset=(end-abs(i-end))*w*h;
                    next.pixels[]=raw[offset..offset+w*h];
                    x=y=0;
                }else foreach(row;y..h)next.row(row)[0..w+x]=first.row(row-y)[-x..w];
                auto timer=StopWatch(AutoStart.yes);
                if(mode==0){plain.advance(next.pixels);plain.download(outFlow);}
                else if(anchored !is null)anchored.advance(next,outFlow);
                else{
                    step(1,outFlow);
                    if(gate.needsAnchor(outFlow,next)){
                        ++searches;step(2,matched);
                        bool restored=gate.restore(outFlow,matched,next);
                        if(restored || gate.suspended){
                            if(restored)++reseeds;
                            foreach(j,p;gate.seeds()){
                                tmp[3*j]=cast(float)p.x;tmp[3*j+1]=cast(float)p.y;
                            }
                            step(restored?3:4,null);
                        }
                    }
                }
                ns+=timer.peek.total!"nsecs";
                if(live && i==end-11)pre[]=outFlow[];
                if(live && !probe && i==end+10){
                    int both,prior;
                    double[] errors;
                    foreach(j,p;pre)if(p.found){
                        prior++;
                        if(outFlow[j].found){
                            auto q=outFlow[j].position;
                            errors~=sqrt((q.x-p.position.x)^^2+(q.y-p.position.y)^^2);
                            both++;
                        }
                    }
                    sort(errors);
                    // Same source frame reached without the masked detour.
                    // A consistency check, not manual ground truth.
                    int comparable,consistent;
                    if(anchored !is null){
                        auto clean=new CudaAnchorFlow(ctx,accel,first,500,30,true,mode==1);
                        scope(exit)clean.close();
                        enforce(clean.origins==origin);
                        auto refTrack=new FlowResult[origin.length];
                        foreach(j;1..end-10+1)
                            clean.advance(Mat8.wrap(raw[j*w*h..(j+1)*w*h],w,h),refTrack);
                        foreach(j,q;outFlow)if(q.found && refTrack[j].found){
                            comparable++;
                            auto r=refTrack[j].position;
                            consistent+=(q.position.x-r.x)^^2+(q.position.y-r.y)^^2<=4;
                        }
                    }
                    diag.writefln("%s,%d,%d,%d,%.6f,%d,%d",name,mode,prior,both,both?errors[$/2]:-1,comparable,consistent);
                }
                int hits;
                foreach(j,p;outFlow){
                    if(blocked){hidden++;falseVisible+=p.found;continue;}
                    if(live && i!=frames){hits+=p.found;continue;}
                    double tx=origin[j].x+x,ty=origin[j].y+y;
                    if(tx<0 || ty>=h)continue;
                    slots++;
                    if(!p.found)continue;
                    if((p.position.x-tx)^^2+(p.position.y-ty)^^2<=4){ok++;hits++;}
                    else wrong++;
                }
                if(lastHidden&&!blocked){returns++;firstOK+=hits;}
                lastHidden=blocked;
            }
            if(anchored !is null){searches=anchored.searches;reseeds=anchored.reseeds;if(!live)enforce(firstOK>0);}
            if(live)log.writefln("%s,%s,%d,%.2f,%d,%d,%d,%d,%d,%d,%d,%d,%d",name,
                mode==-2?"translation":mode<0?"previous":["lk","anchor","opencv_cuda"][mode],frames,ns/1000./frames,origin.length,
                ok,wrong,slots-ok-wrong,hidden,falseVisible,firstOK,searches,reseeds);
            else log.writefln("%s,%s,%d,%.2f,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d",name,
                mode==-2?"translation":mode<0?"previous":["lk","anchor","opencv_cuda"][mode],frames,ns/1000./frames,origin.length,
                slots,ok,wrong,hidden,falseVisible,returns,firstOK,searches,reseeds);
            log.flush();
        }
    }
}
void video(){
    enum width=1280,height=720,bytes=width*height*4,n=12;
    auto src=new ubyte[n*bytes],gold=src.dup,result=src.dup,baseline=src.dup;
    foreach(i,ref v;src)v=cast(ubyte)(i*13+i/31+(i/bytes)*5);
    auto ctx=Context.open(Backend.cuda,lib);scope(exit)ctx.close();
    ctx.recycleIntermediates=true;
    auto pipe=ctx.video(width,height);scope(exit)pipe.close();
    auto queue=new CudaVideoQueue(lib,width,height);scope(exit)queue.close();
    auto asyncGold=src.dup;
    auto batch=new CudaPinnedBatch(lib,bytes,n);
    scope(exit)batch.close();
    batch.input[]=src[];
    auto pinned=batch.output.dup,pinnedGold=src.dup;
    double[5][6] times;
    foreach(rep;0..6)foreach(k;0..6){
        int mode=(k+rep)%6;
        double us;
        if(mode==5){
            us=queueAsyncRef(width,height,n,batch.input.ptr,batch.output.ptr,1);enforce(us>0);
            pinnedGold[]=batch.output[];
        }else if(mode==4){
            auto timer=StopWatch(AutoStart.yes);
            queue.process(batch,64,true);
            us=timer.peek.total!"nsecs"/1000.;
            pinned[]=batch.output[];
        }else if(mode==3){
            us=queueAsyncRef(width,height,n,src.ptr,asyncGold.ptr,0);enforce(us>0);
        }else if(mode==0){
            us=queueRef(width,height,n,src.ptr,gold.ptr);enforce(us>0);
        }else{
            auto t=StopWatch(AutoStart.yes);
            foreach(i;0..n){
                auto input=src[bytes*i..bytes*(i+1)];
                if(mode==1)pipe.upload(input).blur().temporalDownload(baseline[bytes*i..bytes*(i+1)],64,i==0);
                else{
                    queue.submit(input,64,i==0);
                    if(i)queue.receive(result[bytes*(i-1)..bytes*i]);
                }
            }
            if(mode==2)queue.receive(result[$-bytes..$]);
            us=t.peek.total!"nsecs"/1000.;
        }
        if(rep)times[mode][rep-1]=us/n;
    }
    enforce(baseline==result && asyncGold==gold && pinned==baseline && pinnedGold==gold);
    long sum;int peak;
    foreach(i,v;result){int d=abs(int(v)-gold[i]);sum+=d;peak=max(peak,d);}
    auto log=File("build/async_video.csv","w");
    log.writeln("backend,us_per_frame,mae,max");
    foreach(i,ref t;times){
        sort(t[]);
        log.writefln("%s,%.2f,%.9g,%d",["opencv_cuda","sync","queue","opencv_async","pinned","opencv_pinned"][i],t[2],(i==1 || i==2 || i==4)?double(sum)/result.length:0,(i==1 || i==2 || i==4)?peak:0);
    }
    enforce(peak<=3);
}
void natural(string root,bool restart,int start=0,bool memory=false){
    import std.conv : to;
    enum w=512,h=288,n=w*h;
    auto log=File(memory?"build/memory.csv":start?"build/key"~start.to!string~".csv":restart?"build/natural_lost.csv":"build/natural.csv","w");
    log.writeln("clip,method,us,initial,on_object,off_object,recovered_on,recovered_off,window_on,window_off,window_total_on,window_total_off,window_distinct_on,window_sustained_on");
    auto ctx=Context.open(Backend.cuda,lib);
    scope(exit)ctx.close();
    foreach(name;["bmx-trees","libby"]){
        auto raw=cast(ubyte[])read("build/"~name~".gray");
        if(start && name!="libby")continue;
        auto first=Mat8.wrap(raw[start*n..start*n+n],w,h);
        auto next=Mat8(w,h);
        auto rgb=memory?cast(ubyte[])read("build/"~name~".rgb"):null;
        auto masks=cast(ubyte[])read(root~"/"~name~".multi");
        enforce(masks.length==2*raw.length);
        foreach(mode;memory?[1,9,14,16,18,20,22,2,120]:[1,3,4,5,6,7,8,9,10,2]){
            bool cv=mode==2 || mode==120;
            auto refImpl=cv?seqOpen():null;
            scope(exit)if(refImpl)seqClose(refImpl);
            auto anchored=cv?null:new CudaAnchorFlow(ctx,accel,mode>=9 && start?Mat8.wrap(raw[0..n],w,h):first);
            scope(exit)if(anchored !is null)anchored.close();
            if(mode>=3 && !cv){
                if(mode>=9){
                    if(start)CudaAnchorFlow.reanchor(anchored,ctx,accel,first);
                    anchored.verifySupport(true);
                }
                anchored.partialInterval=mode>=12?3:mode>=9?mode-6:mode;
                anchored.localRestart=restart;
            }
            Point[] origin;
            auto tmp=new float[1500];
            AnchorConsensus gate;
            if(anchored !is null)origin=anchored.origins.dup;
            else{
                enforce(refImpl !is null);
                int size=seqStep(refImpl,0,w,h,first.pixels.ptr,tmp.ptr);
                enforce(size>=8);
                foreach(i;0..size)origin~=Point(tmp[3*i],tmp[3*i+1]);
                gate=AnchorConsensus(origin);gate.retain(first);
            }
            auto outFlow=new FlowResult[origin.length],matched=outFlow.dup;
            void step(int op,FlowResult[] dest){
                enforce(seqStep(refImpl,op,w,h,next.pixels.ptr,tmp.ptr)==origin.length);
                foreach(i,ref p;dest)p=FlowResult(Point(tmp[3*i],tmp[3*i+1]),0,tmp[3*i+2]!=0);
            }
            long ns;int searches,reseeds;

            bool inside(Point p,size_t frame){
                int x=cast(int)round(p.x),y=cast(int)round(p.y);
                return x>=0 && y>=0 && x<w && y<h && masks[frame*2*n+y*w+x]!=0;
            }
            auto bank=mode>=12?new PatchMemory(first,Mat8.wrap(masks[0..n],w,h),origin,rgb[0..3*n]):null;
            int initial,onTarget,offTarget,back,bad,win,miss,totalOn,totalOff;
            int distinct,persistent;
            auto noted=new bool[origin.length],prior=noted.dup;
            auto missing=new int[origin.length];
            foreach(p;origin)initial+=inside(p,start);
            foreach(i;start+1..raw.length/n){
                next.pixels[]=raw[i*n..i*n+n];
                auto timer=StopWatch(AutoStart.yes);
                if(anchored !is null)anchored.advance(next,outFlow);
                else{
                    step(1,outFlow);
                    if(gate.needsAnchor(outFlow,next)){
                        ++searches;step(2,matched);
                        bool restored=gate.restore(outFlow,matched,next);
                        if(restored || gate.suspended){
                            if(restored)++reseeds;
                            foreach(j,p;gate.seeds()){
                                tmp[3*j]=cast(float)p.x;tmp[3*j+1]=cast(float)p.y;
                            }
                            step(restored?3:4,null);
                        }
                    }
                }
                if(bank !is null)bank.advance(next,outFlow,mode%100,rgb[i*3*n..(i+1)*3*n]);
                ns+=timer.peek.total!"nsecs";

                foreach(j,p;outFlow)if(inside(origin[j],start)){
                    if(!p.found){prior[j]=false;++missing[j];continue;}
                    bool ok=inside(p.position,i);
                    persistent+=prior[j] && ok;
                    prior[j]=false;
                    onTarget+=ok;offTarget+=!ok;
                    if(missing[j]>=2){back+=ok;bad+=!ok;}
                    // Eight frames after local minima in annotated visible area.
                    if(name=="bmx-trees" ? (i>17 && i<=25)||(i>68 && i<=76) : i>34 && i<=42){
                        totalOn+=ok;totalOff+=!ok;
                        if(missing[j]>=2){
                            win+=ok;miss+=!ok;
                            if(ok){prior[j]=true;distinct+=!noted[j];noted[j]=true;}
                        }
                    }
                    missing[j]=0;
                }
            }
            log.writefln("%s,%d,%.2f,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d",name,mode,ns/1000./(raw.length/n-start-1),initial,onTarget,offTarget,back,bad,win,miss,totalOn,totalOff,distinct,persistent);
        }
    }
}
void main(string[] args){if(args.length==3 && args[1]=="memory"){natural(args[2],true,0,true);return;}if(args.length==3 && args[1]=="keys"){foreach(start;[20,24,26,28,30,32])natural(args[2],true,start);return;}if(args.length==3 && args[1]=="natural"){natural(args[2],false);natural(args[2],true);return;}if(args.length>1 && args[1]=="video")video();else if(args.length>1)tracks(true,args[1]=="probe");else{tracks(false);video();}}
