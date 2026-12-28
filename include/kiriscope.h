#ifndef KIRISCOPE_H
#define KIRISCOPE_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct ks_context ks_context;
typedef uint64_t ks_node;
enum ks_backend { KS_CPU, KS_VULKAN, KS_DX12, KS_CUDA };
enum ks_filter { KS_GRAY, KS_EDGES, KS_THRESHOLD };
/* Single-threaded. Initialize once and close all contexts before shutdown.
   Status is zero on success. Node IDs are local to a context and expire on reset. */
int ks_init(void);
int ks_shutdown(void);
const char *ks_error(void);
int ks_open(unsigned backend, const char *library, ks_context **out);
int ks_close(ks_context *ctx);
int ks_reset(ks_context *ctx);
int ks_trim(ks_context *ctx);
/* Tightly packed gray8 or RGB8. Upload copies input before returning. */
int ks_upload(ks_context *ctx, const uint8_t *pixels, size_t bytes,
              unsigned w, unsigned h, unsigned channels, ks_node *out);
int ks_apply(ks_context *ctx, ks_node src, unsigned filter, uint8_t level, ks_node *out);
int ks_execute(ks_context *ctx, ks_node node);
/* Result is gray8, width * height bytes. */
int ks_download(ks_context *ctx, ks_node node, uint8_t *pixels, size_t bytes);
#ifdef __cplusplus
}
#endif
#endif
