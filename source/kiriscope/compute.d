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

private alias Run = extern(C) int function(const(uint)*, uint*, uint, uint, uint, uint, char*);

/// Synchronous, single-threaded execution context. Load only trusted libraries.
final class Context {
    private Run run;
    private bool closed;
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
        auto symbol = "kiriscope_v1_" ~ backendNames[backend];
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
        return ctx;
    }

    private enum backendNames = ["cpu", "vulkan", "dx12", "cuda"];

    void close() {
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
        auto snapshot = Image(image.width, image.height, image.channels);
        snapshot.pixels[] = image.pixels[];
        return Pipeline(this, snapshot);
    }
}

/// Deferred gray -> optional Sobel -> optional threshold, fused on GPU.
struct Pipeline {
    private Context ctx;
    private Image src;
    private bool grayscale, sobel, binary;
    private ubyte level;

    Pipeline gray() {
        auto result = this;
        result.grayscale = true;
        return result;
    }

    Pipeline edges() {
        enforce(!sobel && !binary, "Sobel must precede threshold and occur once");
        auto result = gray();
        result.sobel = true;
        return result;
    }

    Pipeline threshold(ubyte value) {
        enforce(!binary, "Only one threshold per pipeline");
        auto result = gray();
        result.binary = true;
        result.level = value;
        return result;
    }

    Image download() {
        enforce(ctx !is null && !ctx.closed && grayscale, "Expected open context and an operation");
        if (!ctx.run) {
            auto a = sobel ? src.edges() : src.gray();
            return binary ? a.threshold(level) : a;
        }
        auto w = src.width, h = src.height;
        enforce(w <= 65535*16 && h <= 65535*16 && w <= (1u<<25)/h, "GPU image too large");
        auto input = new uint[w*h];
        auto output = new uint[w*h];
        auto pixels = src.pixels;
        foreach (i, ref p; input) {
            if (src.channels == 1) p = pixels[i] * 0x010101u;
            else p = pixels[3*i] | (pixels[3*i+1]<<8) | (pixels[3*i+2]<<16);
        }
        char[512] error;
        error[] = 0;
        auto rc = ctx.run(input.ptr, output.ptr, w, h, sobel, binary ? level : 256, error.ptr);
        enforce(rc == 0, error.ptr.fromStringz.idup);
        auto dst = Image(w,h);
        foreach (i,p; output) dst.pixels[i] = cast(ubyte)p;
        return dst;
    }
}
