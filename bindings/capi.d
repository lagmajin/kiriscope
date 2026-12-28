module capi;

import core.memory : GC;
import core.runtime : Runtime;
import kiriscope;
import kiriscope.compute;
import std.exception : enforce;
import std.string : fromStringz;

private struct Entry {
    Pipeline pipe;
    size_t bytes;
}
private class Session {
    Context ctx;
    Entry[ulong] nodes;
    ulong serial;

    Entry get(ulong id) {
        auto p = id in nodes;
        enforce(p !is null, "Unknown or expired node");
        return *p;
    }
    void put(Entry e, ulong* id) {
        enforce(id !is null, "Missing output");
        nodes[++serial] = e;
        *id = serial;
    }
}

private __gshared char[512] message;
private int guard(scope void delegate() action) nothrow {
    try {
        action();
        return 0;
    } catch (Throwable e) {
        auto n = e.msg.length < 511 ? e.msg.length : 511;
        message[0..n] = e.msg[0..n];
        message[n] = 0;
        return 1;
    }
}

extern(C) nothrow {
    int ks_init() {
        try { return Runtime.initialize() ? 0 : 1; }
        catch (Throwable t) { return 1; }
    }
    int ks_shutdown() {
        try { return Runtime.terminate() ? 0 : 1; }
        catch (Throwable t) { return 1; }
    }
    const(char)* ks_error() { return message.ptr; }
    int ks_open(uint backend, const(char)* path, Session* result) {
        return guard({
            enforce(result && backend <= Backend.cuda, "Invalid open arguments");
            auto s = new Session;
            s.ctx = Context.open(cast(Backend)backend, path ? path.fromStringz.idup : null);
            GC.addRoot(cast(void*)s);
            *result = s;
        });
    }
    int ks_close(Session s) {
        if (!s) return 0;
        return guard({
            s.ctx.close();
            s.nodes = null;
            GC.removeRoot(cast(void*)s);
        });
    }
    int ks_reset(Session s) {
        if (!s) return 1;
        return guard({ s.ctx.reset(); s.nodes = null; });
    }
    int ks_trim(Session s) {
        if (!s) return 1;
        return guard({ s.ctx.trim(); });
    }
    int ks_upload(Session s, const(ubyte)* p, size_t bytes, uint w, uint h, uint c, ulong* id) {
        return guard({
            enforce(s && p && id && w && h && (c == 1 || c == 3) &&
                    w <= bytes / h / c, "Invalid input buffer");
            auto a = Image(w,h,c);
            a.pixels[] = p[0..a.pixels.length];
            s.put(Entry(s.ctx.upload(a), cast(size_t)w*h), id);
        });
    }
    int ks_apply(Session s, ulong input, uint op, ubyte level, ulong* id) {
        return guard({
            enforce(s && id, "Invalid context or output");
            auto e = s.get(input);
            switch (op) {
                case 0: e.pipe = e.pipe.gray(); break;
                case 1: e.pipe = e.pipe.edges(); break;
                case 2: e.pipe = e.pipe.threshold(level); break;
                default: throw new Exception("Invalid filter");
            }
            s.put(e,id);
        });
    }
    int ks_execute(Session s, ulong id) {
        if (!s) return 1;
        return guard({ s.get(id).pipe.execute(); });
    }
    int ks_download(Session s, ulong id, ubyte* p, size_t bytes) {
        return guard({
            enforce(s && p, "Invalid output");
            auto e = s.get(id);
            enforce(bytes >= e.bytes, "Output too small");
            p[0..e.bytes] = e.pipe.download().pixels[];
        });
    }
}
