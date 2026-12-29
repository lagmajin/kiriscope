import kiriscope;
import std.stdio,std.algorithm,std.math,std.exception,std.datetime.stopwatch;
void main(string[] args){
    auto profiles=new ColorProfiles("build/kiri_profiles.dll");
    scope(exit)profiles.close();
    auto cube=ColorCube.identity(33);
    auto original=cube.rgb.dup;
    profiles.icc(cube.rgb,args[1],args[1]);
    double diff=0;
    foreach(i,x;cube.rgb)diff=max(diff,abs(x-original[i]));
    writeln("ICC identity max ",diff);
    enforce(diff==0);
    cube.rgb[]=original[];
    enum config="ocio://default";
    enum src="Linear Rec.709 (sRGB)";
    enum dst="ACEScg";
    profiles.ocio(cube.rgb,config,src,dst);
    auto b=new NvBridge("build/kiri_nv.dll",args[2],NvTarget.directX12);
    scope(exit)b.close();
    b.setDisplay(DisplaySettings(DisplayMode.linear709));
    NvFrame f;enforce(b.next(f));
    auto frame=b.download();
    float[] samples;
    for(int i=0;i<f.width*f.height;i+=97)samples~=frame.pixels[i*4..i*4+3];
    profiles.ocio(samples,config,src,dst);
    b.setCube(cube);
    double[9] times;
    foreach(ref t;times){
        auto timer=StopWatch(AutoStart.yes);
        b.refresh();t=timer.peek.total!"nsecs"/1000.;
    }
    sort(times[]);
    auto result=b.download();
    double peak=0,total=0;
    foreach(i,v;samples){
        double e=abs(result.pixels[(i/3)*97*4+i%3]-v);
        enforce(isFinite(e));peak=max(peak,e);total+=e;
    }
    writeln("OCIO GPU us ",times[4]," max ",peak," MAE ",total/samples.length);
    enforce(peak<0.001);
    b.setCube();
    enforce(b.download().pixels==frame.pixels);
    b.setDisplay(DisplaySettings(DisplayMode.sRGB));
    frame=b.download();
    samples.length=0;
    for(int j=3;j<f.width*f.height;j+=211)samples~=frame.pixels[j*4..j*4+3];
    auto choices=File("build/choices.csv","w");
    choices.writeln("sampled,mean_limit,peak_limit,ms,accepted,edge,adaptive,mean,peak");
    foreach(sampled;[false,true])foreach(limits;[[.001,.02],[.0003,.005],[.00015,.003],[.00001,.0001]]){
        auto sw=StopWatch(AutoStart.yes);
        auto choice=profiles.selectICC(args[1],args[3],limits[0],limits[1],129,RenderingIntent.relative,sampled?samples:null);
        choices.writefln("%s,%s,%s,%.3f,%s,%d,%s,%.9g,%.9g",sampled,limits[0],limits[1],sw.peek.total!"usecs"/1000.,
            choice.accepted,choice.cube.edge,choice.cube.remap.length>0,choice.meanError,choice.peakError);
        choices.flush();
        if(choice.accepted){
            choice.cube.validate();
            enforce(choice.meanError<=limits[0] && choice.peakError<=limits[1]);
        }else enforce(choice.cube.rgb.length==0);
    }
    enforce(collectException(profiles.selectICC(args[1],args[3],-1,.01)) !is null);
    enforce(profiles.selectICC(args[1],args[1],1e-5,1e-5).cube.edge==17);
    bool de00=args.length>4 && args[4]=="de00";
    string prefix=de00?"build/de00":"build/perceptual";
    auto labLog=File(prefix~".csv","w");
    labLog.writeln("mean_limit,peak_limit,ms,accepted,edge,adaptive,mean,peak");
    auto metric=de00?CubeMetric.de00DisplayP3:CubeMetric.labDisplayP3;
    CubeChoice selected;
    if(de00){
        auto gpuScore=new CudaCubeEvaluator("build/kiri_accel.dll");
        scope(exit)gpuScore.close();
        auto tuner=new CudaCubeEvaluator("build/kiri_accel.dll",true);
        scope(exit)tuner.close();
        auto fallback=new CudaCubeEvaluator("build/missing-evaluator.dll",true);
        scope(exit)fallback.close();
        enforce(fallback.fallbackReason.length);
        auto small=File("build/small_icc.csv","w");
        small.writeln("limit,trial,batch,ms,edge,adaptive");
        auto reuse=File("build/probe_reuse.csv","w");
        reuse.writeln("mean_limit,rep,reuse,ms,accepted,edge,mean,peak");
        auto comparisons=File("build/reject.csv","w");
        comparisons.writeln("rep,sparse,ms,mean,peak");
        auto coldLog=File("build/de00_cold.csv","w");
        coldLog.writeln("mean_limit,peak_limit,rep,prefix_samples,ms");
        auto log=File("build/de00_auto.csv","w");
        log.writeln("mean_limit,peak_limit,full_ms,early_ms,gpu_ms,auto_ms,cold_ms,cpu_calls,gpu_calls,calibrations,accepted,edge,mean,peak,mean_delta,peak_delta");
        foreach(pair;[[.2,2.0],[.05,.6],[.03,.4]]){
            double[5][4] elapsedMs;
            double cold=0;
            auto beforeCPU=tuner.cpuCalls,beforeGPU=tuner.gpuCalls,beforeTrials=tuner.calibrations;
            double meanDelta=0,peakDelta=0;
            CubeChoice reference;
            foreach(rep;0..6)foreach(order;0..4){
                int fast=(rep+order)%4;
                auto clock=StopWatch(AutoStart.yes);
                auto c=profiles.selectICC(args[1],args[3],pair[0],pair[1],129,RenderingIntent.relative,
                                          samples,metric,fast!=0,fast==2?gpuScore:fast==3?tuner:null);
                if(!rep && fast==3)cold=clock.peek.total!"usecs"/1000.;
                if(rep)elapsedMs[fast][rep-1]=clock.peek.total!"usecs"/1000.;
                if(!rep && !order)reference=c;
                meanDelta=max(meanDelta,abs(c.meanError-reference.meanError));
                peakDelta=max(peakDelta,abs(c.peakError-reference.peakError));
                enforce(c.accepted==reference.accepted && c.cube.edge==reference.cube.edge &&
                        meanDelta<1e-6 && peakDelta<1e-6 &&
                        c.cube.rgb==reference.cube.rgb && c.cube.remap==reference.cube.remap);
            }
            foreach(rep;0..7)foreach(order;0..2){
                profiles.reuseProbes=(rep+order)%2!=0;
                auto timer=StopWatch(AutoStart.yes);
                auto picked=profiles.selectICC(args[1],args[3],pair[0],pair[1],129,
                    RenderingIntent.relative,samples,metric,true,tuner);
                auto ms=timer.peek.total!"usecs"/1000.;
                enforce(picked.accepted==reference.accepted && picked.cube.rgb==reference.cube.rgb &&
                    picked.cube.remap==reference.cube.remap && abs(picked.peakError-reference.peakError)<1e-6 &&
                    abs(picked.meanError-reference.meanError)<1e-6);
                if(rep)reuse.writefln("%s,%d,%s,%.3f,%s,%d,%.10g,%.10g",pair[0],rep,
                    profiles.reuseProbes,ms,picked.accepted,picked.cube.edge,picked.meanError,picked.peakError);
            }
            profiles.reuseProbes=true;
            if(pair[0]==.2){
                foreach(limits;[[.2,2.],[1.,10.]]){
                    auto gold=profiles.selectICC(args[1],args[3],limits[0],limits[1],17,
                        RenderingIntent.relative,samples,metric,false);
                    foreach(rep;0..13)foreach(order;0..2){
                        profiles.batchFirst=(rep+order)%2!=0;
                        auto timer=StopWatch(AutoStart.yes);
                        auto result17=profiles.selectICC(args[1],args[3],limits[0],limits[1],17,
                            RenderingIntent.relative,samples,metric,true,tuner);
                        double ms=timer.peek.total!"usecs"/1000.;
                        enforce(result17.accepted==gold.accepted && result17.cube.rgb==gold.cube.rgb &&
                            result17.cube.remap==gold.cube.remap && abs(result17.meanError-gold.meanError)<1e-6 &&
                            abs(result17.peakError-gold.peakError)<1e-6);
                        if(rep)small.writefln("%s,%d,%s,%.4f,%d,%s",limits[0],rep,profiles.batchFirst,
                            ms,result17.cube.edge,result17.cube.remap.length!=0);
                    }
                }
                profiles.batchFirst=true;
            }
            if(pair[0]==.03){
                foreach(rep;0..7)foreach(order;0..2){
                    profiles.sparseScreen=(rep+order)%2!=0;
                    auto timer=StopWatch(AutoStart.yes);
                    auto reject=profiles.selectICC(args[1],args[3],pair[0],pair[1],129,
                        RenderingIntent.relative,samples,metric,true,tuner);
                    auto ms=timer.peek.total!"usecs"/1000.;
                    enforce(!reject.accepted && !reject.cube.rgb.length &&
                            abs(reject.meanError-reference.meanError)<1e-6 &&
                            abs(reject.peakError-reference.peakError)<1e-6);
                    if(rep)comparisons.writefln("%d,%s,%.3f,%.10g,%.10g",rep,profiles.sparseScreen,ms,
                        reject.meanError,reject.peakError);
                }
                profiles.sparseScreen=true;
            }
            foreach(rep;0..6)foreach(order;0..2){
                tuner.resetTimings();
                tuner.calibrationSamples=(rep+order)%2 ? 512 : 0;
                auto clock=StopWatch(AutoStart.yes);
                auto check=profiles.selectICC(args[1],args[3],pair[0],pair[1],129,
                    RenderingIntent.relative,samples,metric,true,tuner);
                coldLog.writefln("%s,%s,%d,%d,%.3f",pair[0],pair[1],rep,tuner.calibrationSamples,
                    clock.peek.total!"usecs"/1000.);
                enforce(check.accepted==reference.accepted && check.cube.edge==reference.cube.edge &&
                        check.cube.rgb==reference.cube.rgb && check.cube.remap==reference.cube.remap &&
                        abs(check.meanError-reference.meanError)<1e-6 &&
                        abs(check.peakError-reference.peakError)<1e-6);
            }
            tuner.calibrationSamples=512;
            if(pair[0]==.2){
                auto cpu=profiles.selectICC(args[1],args[3],pair[0],pair[1],129,RenderingIntent.relative,samples,metric,true,fallback);
                enforce(cpu.cube.rgb==reference.cube.rgb && !fallback.gpuCalls);
            }
            foreach(ref t;elapsedMs)sort(t[]);
            log.writefln("%s,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d,%d,%s,%d,%.9g,%.9g,%.9g,%.9g",pair[0],pair[1],elapsedMs[0][2],elapsedMs[1][2],elapsedMs[2][2],elapsedMs[3][2],cold,
                tuner.cpuCalls-beforeCPU,tuner.gpuCalls-beforeGPU,tuner.calibrations-beforeTrials,
                reference.accepted,reference.cube.edge,reference.meanError,reference.peakError,meanDelta,peakDelta);
        }
    }
    foreach(limits;[[.2,2.0],[.05,.6],[.03,.4],[.001,.01]]){
        auto sw=StopWatch(AutoStart.yes);
        auto choice=profiles.selectICC(args[1],args[3],limits[0],limits[1],129,RenderingIntent.relative,samples,metric);
        labLog.writefln("%s,%s,%.3f,%s,%d,%s,%.9g,%.9g",limits[0],limits[1],sw.peek.total!"usecs"/1000.,
            choice.accepted,choice.cube.edge,choice.cube.remap.length>0,choice.meanError,choice.peakError);
        labLog.flush();
        if(choice.accepted){
            enforce(choice.metric==metric && choice.meanError<=limits[0] && choice.peakError<=limits[1]);
            if(limits[0]==.05)selected=choice;
        }else enforce(!choice.cube.rgb.length);
    }
    auto labCheck=File(prefix~"_check.csv","w");
    labCheck.writeln("frame,mean,peak");
    auto report=File("build/icc.csv","w");
    report.writeln("frame,edge,adaptive,us,max_rgb,mae_rgb");
    foreach(i;0..144){
        if(i)enforce(b.next(f));
        if(i!=0 && i!=72 && i!=143)continue;
        b.setCube();
        frame=b.download();
        samples.length=0;
        for(int j=0;j<f.width*f.height;j+=97)samples~=frame.pixels[j*4..j*4+3];
        profiles.icc(samples,args[1],args[3]);
        if(selected.accepted){
            b.setCube(selected.cube);
            result=b.download();
            double mean=0,largest=0;
            for(size_t j=0;j<samples.length;j+=3){
                auto pos=j/3*97*4;
                double err=perceptualError(samples[j..j+3],result.pixels[pos..pos+3],metric);
                enforce(isFinite(err));mean+=err;largest=max(largest,err);
            }
            labCheck.writefln("%s,%.9g,%.9g",i,3*mean/samples.length,largest);
        }
        foreach(size;[17,33,49,65,81,97,129])foreach(adaptive;[false,true]){
            if(adaptive && size==129)continue;
            if(adaptive)cube=profiles.adaptiveICC(args[1],args[3],size);
            else{
                cube=ColorCube.identity(size);
                profiles.icc(cube.rgb,args[1],args[3]);
            }
            b.setCube(cube);
            foreach(ref t;times){
                auto timer=StopWatch(AutoStart.yes);
                b.refresh();t=timer.peek.total!"nsecs"/1000.;
            }
            sort(times[]);
            result=b.download();peak=0;total=0;
            foreach(j,v;samples){
                double e=abs(result.pixels[(j/3)*97*4+j%3]-v);
                enforce(isFinite(e));peak=max(peak,e);total+=e;
            }
            report.writefln("%s,%s,%s,%.2f,%.9g,%.9g",i,size,adaptive,times[4],peak,total/samples.length);
            report.flush();
            if(size>=65)enforce(peak<0.01 && total/samples.length<0.001);
        }
    }
}
