module compute_tests;

import kiriscope;
import kiriscope.compute;
import std.exception : assertThrown;
import std.conv : to;
import std.stdio : writeln;

void main(string[] args) {
    auto backend = args.length > 1 ? to!Backend(args[1]) : Backend.cpu;
    auto ctx = Context.open(backend, args.length > 2 ? args[2] : null);
    scope(exit) ctx.close();
    foreach (channels; [1u, 3u]) foreach (width; [1u,17u,256u]) {
        auto image = Image(width, width == 1 ? 1 : 19, channels);
        foreach (i, ref p; image.pixels) p = cast(ubyte)(i*73 + i/11);
        auto chain = ctx.upload(image);
        auto expected = image.gray();
        image.pixels[] = 0;
        assert(chain.gray().download().pixels == expected.pixels);
        assert(chain.threshold(127).download().pixels == expected.threshold(127).pixels);
        assert(chain.edges().download().pixels == expected.edges().pixels);
        assert(chain.gray().edges().threshold(95).download().pixels ==
               expected.edges().threshold(95).pixels);
        assertThrown(chain.threshold(1).edges());
    }
    auto stale = ctx.upload(Image(1,1)).gray();
    ctx.close();
    assertThrown(stale.download());
    writeln(backend, " passed");
}
