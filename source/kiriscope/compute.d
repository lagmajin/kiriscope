module kiriscope.compute;

import kiriscope : Image;
import std.exception : enforce;
import std.string : fromStringz, toStringz;

enum Backend { cpu, vulkan, directX12, cuda }

version (Windows) {
    import core.sys.windows.windows : LoadLibraryW, GetProcAddress, FreeLibrary, HMODULE;
    import std.utf : toUTF16z;
} else {
    import core.sys.posix.dlfcn;
}


private enum Op : uint { create, destroy, allocate, free, upload, dispatch, download }
private struct Request {
    Op op;
    uint w, h, sobel, level;
    void* src, dst;
    uint* host;
    char[512] error = 0;
}
private alias Run = extern(C) int function(void**, Request*);
private struct Slot { void* ptr; size_t capacity; bool busy; }
private enum Kind { input, gray, edges, threshold }
private class Node {
    Node parent;
    Kind kind;
    uint w, h, children;
    ubyte level;
    Image cpu;
    void* buffer;
    bool ready;
}
struct Stats {
    ulong allocations, reuses, uploads, dispatches, downloads, reservedBytes;
}


/// Synchronous, single-threaded execution context. Load only trusted libraries.
final class Context {
    private Run run;
    private bool closed;
    private void* device;
    private Slot[] pool;
    private ulong generation;
    private Stats counters;
    Stats stats() const { return counters; }
    version (Windows) private HMODULE handle;
    else private void* handle;

    private this() {}

    static Context open(Backend backend, string library = null) {
        auto ctx = new Context;
        if (backend == Backend.cpu) return ctx;
        import std.path : absolutePath;
        import std.algorithm : canFind;
        enforce(library.length && !library.canFind(cast(char)0),
                "Provide the backend library path");
        auto path = absolutePath(library);
        enforce(backend <= Backend.cuda, "Invalid backend");
        auto symbol = "kiriscope_v2_" ~ backendNames[backend];
        version (Windows) {
            ctx.handle = LoadLibraryW(path.toUTF16z);
            enforce(ctx.handle !is null, "Cannot load " ~ path);
            ctx.run = cast(Run)GetProcAddress(ctx.handle, symbol.toStringz);
        } else {
            ctx.handle = dlopen(path.toStringz, RTLD_NOW | RTLD_LOCAL);
            enforce(ctx.handle !is null, "Cannot load " ~ path ~ ": " ~ dlerror().fromStringz.idup);
            ctx.run = cast(Run)dlsym(ctx.handle, symbol.toStringz);
        }
        if (!ctx.run) {
            ctx.close();
            throw new Exception("Missing entry point " ~ symbol);
        }
        scope(failure) ctx.close();
        ctx.call(Request(Op.create));
        return ctx;
    }

    private enum backendNames = ["cpu", "vulkan", "dx12", "cuda"];

    private void* call(Request r) {
        auto code = run(&device, &r);
        enforce(code == 0, r.error.ptr.fromStringz.idup);
        return r.dst;
    }

    private void* acquire(uint w, uint h) {
        size_t bytes = size_t(w) * h * 4;
        size_t best = pool.length;
        foreach (i, slot; pool)
            if (!slot.busy && slot.capacity >= bytes &&
                (best == pool.length || slot.capacity < pool[best].capacity))
                best = i;
        if (best < pool.length) {
            pool[best].busy = true;
            counters.reuses++;
            return pool[best].ptr;
        }
        auto ptr = call(Request(Op.allocate, w, h));
        pool ~= Slot(ptr, bytes, true);
        counters.allocations++;
        counters.reservedBytes += bytes;
        return ptr;
    }

    /// Invalidate all graph handles and recycle storage after synchronous work.
    void reset() {
        enforce(!closed, "Closed context");
        generation++;
        foreach (ref slot; pool) slot.busy = false;
    }

    /// Free unused device buffers without invalidating the active graph.
    void trim() {
        enforce(!closed, "Closed context");
        size_t keep;
        foreach (slot; pool) {
            if (slot.busy) pool[keep++] = slot;
            else {
                call(Request(Op.free, 0, 0, 0, 0, slot.ptr));
                counters.reservedBytes -= slot.capacity;
            }
        }
        pool.length = keep;
    }

    void close() {
        if (closed) return;
        reset();
        trim();
        if (device) call(Request(Op.destroy));
        closed = true;
        run = null;
        if (handle !is null) {
            version (Windows) FreeLibrary(handle);
            else dlclose(handle);
            handle = null;
        }
    }

    Pipeline upload(const Image image) {
        enforce(!closed && image.width && image.height, "Closed context or empty image");
        auto n = new Node;
        auto w = n.w = image.width, h = n.h = image.height;
        if (run) {
            enforce(w <= 65535*16 && h <= 65535*16 && w <= (1u<<25)/h, "GPU image too large");
            auto input = new uint[w*h];
            auto pixels = image.pixels;
            foreach (i, ref p; input) {
                if (image.channels == 1) p = pixels[i] * 0x010101u;
                else p = pixels[3*i] | (pixels[3*i+1]<<8) | (pixels[3*i+2]<<16);
            }
            n.buffer = acquire(w,h);
            call(Request(Op.upload,w,h,0,0,null,n.buffer,input.ptr));
            counters.uploads++;
        } else {
            n.cpu = Image(w,h,image.channels);
            n.cpu.pixels[] = image.pixels[];
        }
        n.ready = true;
        return Pipeline(this,n,generation);
    }

    // Walk backwards to the nearest cached result, then execute in dependency order.
    private void evaluate(Node target) {
        Node[] path;
        for (auto n = target; !n.ready; n = n.parent) path ~= n;
        while (path.length) {
            auto src = path[$-1].parent;
            auto end = path.length;
            bool sobel;
            uint level = 256;
            // Keep branch points materialized. Fuse only gray -> Sobel -> threshold.
            do {
                auto n = path[--end];
                if (n.kind == Kind.edges) sobel = true;
                if (n.kind == Kind.threshold) level = n.level;
                if (!end || n.children > 1 || level != 256 ||
                    (sobel && path[end-1].kind == Kind.edges)) break;
            } while (true);
            auto dst = path[end];
            if (run) {
                dst.buffer = acquire(dst.w,dst.h);
                call(Request(Op.dispatch,dst.w,dst.h,sobel,level,src.buffer,dst.buffer));
                counters.dispatches++;
            } else {
                dst.cpu = sobel ? src.cpu.edges() : src.cpu.gray();
                if (level < 256) dst.cpu = dst.cpu.threshold(cast(ubyte)level);
            }
            dst.ready = true;
            path.length = end;
        }
    }
}

struct Pipeline {
    private Context ctx;
    private Node node;
    private ulong generation;

    private void check() {
        enforce(ctx !is null && !ctx.closed && generation == ctx.generation, "Expired graph");
    }

    private Pipeline append(Kind kind, ubyte level = 0) {
        check();
        auto child = new Node;
        child.parent = node;
        child.kind = kind;
        child.level = level;
        child.w = node.w;
        child.h = node.h;
        node.children++;
        return Pipeline(ctx,child,generation);
    }

    Pipeline gray() { return append(Kind.gray); }
    Pipeline edges() { return append(Kind.edges); }
    Pipeline threshold(ubyte value) { return append(Kind.threshold,value); }

    /// Materialize this result without a host transfer.
    Pipeline execute() {
        check();
        ctx.evaluate(node);
        return this;
    }

    Image download() {
        check();
        enforce(node.kind != Kind.input, "Expected an operation");
        execute();
        auto dst = Image(node.w,node.h);
        if (ctx.run) {
            auto output = new uint[node.w*node.h];
            ctx.call(Request(Op.download,node.w,node.h,0,0,node.buffer,null,output.ptr));
            ctx.counters.downloads++;
            foreach (i,p; output) dst.pixels[i] = cast(ubyte)p;
        } else dst.pixels[] = node.cpu.pixels[];
        return dst;
    }
}
