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
    ubyte[] encode() const {
        checkHeader();
        ubyte[] bytes;
        void put(uint v) {
            foreach(i;0..4) bytes~=cast(ubyte)(v>>(8*i));
        }
        put(0x31414d4b);put(width);put(height);put(frames);put(cursor);
        put(cast(uint)revisions.length);
        foreach(ref r;revisions) {
            checkRevision(r);
            put(cast(uint)r.label.length);
            bytes~=cast(const(ubyte)[])r.label;
            put(r.frame);put(cast(uint)r.selection);put(cast(uint)r.keys.length);
            foreach(t;r.keys.keys.sort) {
                put(t);
                bytes~=r.keys[t];
            }
        }
        return bytes;
    }

    static MaskArchive decode(const(ubyte)[] bytes) {
        const(ubyte)[] take(uint n) {
            enforce(n<=bytes.length,"Truncated mask archive");
            auto part=bytes[0..n];bytes=bytes[n..$];return part;
        }
        uint get() {
            auto v=take(4);
            return v[0]|(v[1]<<8)|(v[2]<<16)|(v[3]<<24);
        }
        enforce(get()==0x31414d4b,"Unknown mask archive version");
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
                r.keys[t]=take(a.width*a.height).idup;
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
