module kiriscope.profiles;
import kiriscope.accelerate : NativePlugin;
import std.algorithm : canFind;
import std.exception : enforce;
import std.math : isFinite;
import std.path : absolutePath;
import std.string : toStringz,fromStringz;
import std.utf : toUTF16z;

enum RenderingIntent : uint { perceptual, relative, saturation, absolute }

struct ColorCube {
    int edge;
    float[] rgb;
    static ColorCube identity(int size=33){
        enforce(size>=2 && size<=129);
        auto cube=ColorCube(size,new float[3*size*size*size]);
        size_t i;
        foreach(z;0..size)foreach(y;0..size)foreach(x;0..size)
            foreach(c;[x,y,z])cube.rgb[i++]=float(c)/(size-1);
        return cube;
    }
    void validate() const {
        enforce(edge>=2 && edge<=129 && rgb.length==3*edge*edge*edge);
        foreach(x;rgb)enforce(isFinite(x));
    }
}

/// Bake one or more transforms by applying them in order to ColorCube.identity().rgb.
final class ColorProfiles {
    private NativePlugin dll;
    private alias ICC=extern(C) int function(const(wchar)*,const(wchar)*,uint,float*,int,char*);
    private alias OCIO=extern(C) int function(const(char)*,const(char)*,const(char)*,float*,int,char*);
    this(string path){dll=new NativePlugin(path);}
    void close(){if(dll)dll.close();dll=null;}
    private void checkInput(float[] rgb,string[] names...){
        enforce(dll !is null && rgb.length && rgb.length%3==0 && rgb.length<=int.max);
        foreach(v;rgb)enforce(isFinite(v));
        foreach(name;names)enforce(name.length && !name.canFind(char(0)));
    }
    /// Windows ICM uses normalized unsigned 16-bit RGB.
    void icc(float[] rgb,string src,string dst,RenderingIntent intent=RenderingIntent.relative){
        checkInput(rgb,src,dst);
        char[512] error;
        enforce(!dll.symbol!ICC("kiri_icc")(src.absolutePath.toUTF16z,dst.absolutePath.toUTF16z,
            intent,rgb.ptr,cast(int)(rgb.length/3),error.ptr),error.ptr.fromStringz.idup);
    }
    void ocio(float[] rgb,string config,string src,string dst){
        checkInput(rgb,config,src,dst);
        char[512] error;
        enforce(!dll.symbol!OCIO("kiri_ocio")(config.toStringz,src.toStringz,dst.toStringz,
            rgb.ptr,cast(int)(rgb.length/3),error.ptr),error.ptr.fromStringz.idup);
    }
}

unittest {
    auto c=ColorCube.identity(2);
    c.validate();
    assert(c.rgb[3..6]==[1f,0f,0f] && c.rgb[12..15]==[0f,0f,1f]);
}
