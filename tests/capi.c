#include "kiriscope.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
static void check(int status) {
    if (status) {
        fprintf(stderr, "%s\n", ks_error());
        exit(1);
    }
}
int main(int argc, char **argv) {
    check(ks_init());
    ks_context *ctx = NULL;
    check(ks_open(argc > 1 ? KS_VULKAN : KS_CPU, argv[1], &ctx));
    uint8_t rgb[] = {255,0,0, 0,255,0, 0,0,255};
    uint8_t dst[3];
    ks_node input, gray, mask, edges;
    for (int i=0; i<50; i++) {
        check(ks_upload(ctx, rgb, sizeof rgb, 3, 1, 3, &input));
        check(ks_apply(ctx, input, KS_GRAY, 0, &gray));
        check(ks_apply(ctx, gray, KS_THRESHOLD, 100, &mask));
        check(ks_apply(ctx, gray, KS_EDGES, 0, &edges));
        check(ks_execute(ctx, mask));
        assert(ks_download(ctx, mask, dst, 2) != 0);
        check(ks_download(ctx, mask, dst, 3));
        assert(dst[0]==0 && dst[1]==255 && dst[2]==0);
        check(ks_download(ctx, edges, dst, 3));
        assert(dst[0]==255 && dst[1]==188 && dst[2]==255);
        check(ks_reset(ctx));
        assert(ks_execute(ctx, mask) != 0);
    }
    check(ks_trim(ctx));
    check(ks_close(ctx));
    check(ks_shutdown());
    puts("C ABI passed");
}
