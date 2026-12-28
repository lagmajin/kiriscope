module kiriscope.maskarchive;
import std.exception : enforce;
import std.algorithm : sort;
import std.utf : validate;

/// A complete post-command snapshot. Empty keys are valid after deletion.
struct MaskRevision {
    string label;
    int frame, selection=-1;
    immutable(ubyte)[][int] keys;
}

struct MaskArchive {
    uint width, height, frames, cursor;
    MaskRevision[] revisions;

    private void checkHeader() const {
        enforce(width && height && frames && frames<=int.max && cursor<=revisions.length &&
            cast(ulong)width*height<=uint.max && revisions.length<=uint.max, "Invalid mask archive");
    }
    private void checkRevision(ref const MaskRevision r) const {
        enforce(r.label.length && r.label.length<=uint.max && r.frame>=0 && r.frame<frames &&
                (r.selection == -1 || (r.selection in r.keys) !is null), "Invalid mask selection");
        validate(r.label);
        foreach(t,m;r.keys) enforce(t>=0 && t<frames && m.length==width*height,"Invalid mask key");
    }

    /// Little-endian KMA1. Cursor counts applied commands, remaining commands are redoable.
    ubyte[] encode() const { return serialize(false); }

    /// KMA2 stores changed byte runs or a raw plane, whichever is smaller.
    ubyte[] encodeDelta() const { return serialize(true); }

    private ubyte[] serialize(bool delta) const {
        checkHeader();
        ubyte[] bytes;
        void put(uint v) {
            foreach(i;0..4) bytes~=cast(ubyte)(v>>(8*i));
        }
        put(delta?0x32414d4b:0x31414d4b);put(width);put(height);put(frames);put(cursor);
        put(cast(uint)revisions.length);
        foreach(index,ref r;revisions) {
            checkRevision(r);
            put(cast(uint)r.label.length);
            bytes~=cast(const(ubyte)[])r.label;
            put(r.frame);put(cast(uint)r.selection);put(cast(uint)r.keys.length);
            foreach(t;r.keys.keys.sort) {
                put(t);
                auto plane=r.keys[t];
                if(delta) {
                    const(ubyte)[] old;
                    if(index && t in revisions[index-1].keys) old=revisions[index-1].keys[t];
                    // No predecessor means an all-zero plane.
                    bool changed(size_t i){return plane[i]!=(old.length?old[i]:0);}
                    size_t start=bytes.length;
                    put(0);
                    uint runs;
                    for(size_t i=0;i<plane.length && bytes.length-start<=plane.length;){
                        if(!changed(i)){++i;continue;}
                        auto first=i++;
                        while(i<plane.length && changed(i))++i;
                        put(cast(uint)first);put(cast(uint)(i-first));
                        bytes~=plane[first..i];
                        ++runs;
                    }
                    if(bytes.length-start<=plane.length){
                        foreach(j;0..4)bytes[start+j]=cast(ubyte)(runs>>(8*j));
                        continue;
                    }
                    bytes.length=start;
                    put(uint.max);
                }
                bytes~=plane;
            }
        }
        return bytes;
    }

    static MaskArchive decode(const(ubyte)[] bytes, size_t maxPlaneBytes=64*1024*1024,
                              size_t maxDecodedBytes=1024*1024*1024) {
        const(ubyte)[] take(uint n) {
            enforce(n<=bytes.length,"Truncated mask archive");
            auto part=bytes[0..n];bytes=bytes[n..$];return part;
        }
        uint get() {
            auto v=take(4);
            return v[0]|(v[1]<<8)|(v[2]<<16)|(v[3]<<24);
        }
        auto magic=get();
        bool delta=magic==0x32414d4b;
        enforce(delta||magic==0x31414d4b,"Unknown mask archive version");
        MaskArchive a;
        a.width=get();a.height=get();a.frames=get();
        auto cursor=get(),count=get();
        a.checkHeader();
        enforce(cursor<=count && count<=bytes.length/17,"Invalid command count");
        foreach(i;0..count) {
            MaskRevision r;
            r.label=cast(string)take(get()).idup;
            r.frame=cast(int)get();r.selection=cast(int)get();
            auto n=get();
            enforce(n<=a.frames,"Too many keys");
            foreach(k;0..n) {
                auto t=cast(int)get();
                enforce(t>=0 && t<a.frames && t !in r.keys,"Invalid key index");
                uint size=a.width*a.height;
                enforce(size<=maxPlaneBytes,"Plane exceeds decode limit");
                auto runs=delta?get():uint.max;
                if(runs!=uint.max)enforce(runs<=size&&runs<=bytes.length/9,"Invalid run count");
                immutable(ubyte)[] old;
                if(i && t in a.revisions[i-1].keys) old=a.revisions[i-1].keys[t];
                if(!runs && old.length){r.keys[t]=old;continue;}
                enforce(size<=maxDecodedBytes,"Decoded masks exceed limit");
                maxDecodedBytes-=size;
                if(runs==uint.max){r.keys[t]=take(size).idup;continue;}
                auto plane=old.length?old.dup:new ubyte[size];
                uint end;
                foreach(j;0..runs){
                    uint first=get(),len=get();
                    enforce(first>=end&&first<size&&len&&len<=size-first,"Invalid run");
                    end=first+len;
                    plane[first..end]=take(len);
                }
                r.keys[t]=plane.idup;
            }
            a.checkRevision(r);
            a.revisions~=r;
        }
        enforce(!bytes.length,"Trailing archive data");
        a.cursor=cursor;
        return a;
    }
}

unittest {
    import std.exception : assertThrown;
    MaskArchive a=MaskArchive(2,1,8,0);
    MaskRevision r=MaskRevision("追加",2,2);
    r.keys[2]=[cast(ubyte)1,cast(ubyte)2].idup;
    a.revisions~=r;
    auto b=a.encode();
    assert(MaskArchive.decode(b)==a);
    foreach(i;0..b.length) assertThrown(MaskArchive.decode(b[0..i]));
    assertThrown(MaskArchive.decode(b~cast(ubyte)0));
    b[0]=0;
    assertThrown(MaskArchive.decode(b));
    a.cursor=2;
    assertThrown(a.encode());
}

unittest {
    import std.exception : assertThrown;
    MaskArchive a=MaskArchive(32,1,5,1);
    auto plane=new ubyte[32];
    MaskRevision r=MaskRevision("add",0,0);
    r.keys[0]=plane.idup;
    a.revisions~=r;
    r.keys=r.keys.dup;
    plane[3]=10;plane[27]=255;
    r.keys[0]=plane.idup;
    a.revisions~=r;
    a.revisions~=r;
    a.revisions~=MaskRevision("delete",0,-1);
    plane[]=255;
    r.keys=r.keys.dup;
    r.keys[0]=plane.idup;
    a.revisions~=r;
    auto b=a.encodeDelta();
    assert(MaskArchive.decode(b)==a);
    assertThrown(MaskArchive.decode(b,16));
    assertThrown(MaskArchive.decode(b,32,63));
    foreach(i;0..b.length)assertThrown(MaskArchive.decode(b[0..i]));
}
