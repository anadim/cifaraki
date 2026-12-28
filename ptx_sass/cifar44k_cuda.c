/*
 * Zero-Python, zero-PyTorch, zero-cuDNN, zero-liblzma CUDA Driver API runner
 * for final_44684 (W40 MiniResNet, 10-view / 1-view CIFAR-10 / CIFAR-10.1).
 *
 * Links only libc + libm; dynamically loads libcuda.so.1 via dlopen().
 * Executes hand-written SM70 PTX or precompiled SM70 SASS .cubin.
 */
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef EMBED_WEIGHTS
#include "embed_weights.h"
#endif
#ifdef EMBED_MODULE
#include "embed_module.h"
#endif

/* ---- Minimal CUDA Driver API types & dlopen bindings ---- */
typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef void *CUevent;
typedef uint64_t CUdeviceptr;

typedef struct {
    CUresult (*cuInit)(unsigned int);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuDeviceGetName)(char *, int, CUdevice);
    CUresult (*cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
    CUresult (*cuCtxDestroy_v2)(CUcontext);
    CUresult (*cuCtxSynchronize)(void);
    CUresult (*cuModuleLoadDataEx)(CUmodule *, const void *, unsigned int, int *, void **);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuModuleUnload)(CUmodule);
    CUresult (*cuMemAlloc_v2)(CUdeviceptr *, size_t);
    CUresult (*cuMemFree_v2)(CUdeviceptr);
    CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
    CUresult (*cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void **, void **);
    CUresult (*cuEventCreate)(CUevent *, unsigned int);
    CUresult (*cuEventRecord)(CUevent, CUstream);
    CUresult (*cuEventSynchronize)(CUevent);
    CUresult (*cuEventElapsedTime)(float *, CUevent, CUevent);
    CUresult (*cuEventDestroy_v2)(CUevent);
    CUresult (*cuGetErrorString)(CUresult, const char **);
} CudaAPI;

static CudaAPI cu;

static void cu_check(CUresult r, const char *ctx) {
    if (r != 0) {
        const char *msg = "unknown";
        if (cu.cuGetErrorString) cu.cuGetErrorString(r, &msg);
        fprintf(stderr, "CUDA Driver error %d (%s) at %s\n", r, msg ? msg : "?", ctx);
        exit(1);
    }
}

static void load_cuda_driver(void) {
    void *h = dlopen("libcuda.so.1", RTLD_NOW);
    if (!h) h = dlopen("libcuda.so", RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen(libcuda.so.1) failed: %s\n", dlerror()); exit(1); }
    #define LOAD(sym) do { *(void **)(&cu.sym) = dlsym(h, #sym); if (!cu.sym) { fprintf(stderr, "missing %s\n", #sym); exit(1); } } while (0)
    LOAD(cuInit); LOAD(cuDeviceGet); LOAD(cuDeviceGetName);
    LOAD(cuCtxCreate_v2); LOAD(cuCtxDestroy_v2); LOAD(cuCtxSynchronize);
    LOAD(cuModuleLoadDataEx); LOAD(cuModuleGetFunction); LOAD(cuModuleUnload);
    LOAD(cuMemAlloc_v2); LOAD(cuMemFree_v2);
    LOAD(cuMemcpyHtoD_v2); LOAD(cuMemcpyDtoH_v2); LOAD(cuLaunchKernel);
    LOAD(cuEventCreate); LOAD(cuEventRecord); LOAD(cuEventSynchronize);
    LOAD(cuEventElapsedTime); LOAD(cuEventDestroy_v2); LOAD(cuGetErrorString);
    #undef LOAD
}

/* ---- Pure-C LZMA1 (LZMA-alone) decoder (zero liblzma) ---- */
typedef struct { const uint8_t *src, *end; uint32_t range, code; } LzmaRC;
typedef struct { uint16_t choice, choice2, low[16][8], mid[16][8], high[256]; } LzmaLen;

static inline void rc_norm(LzmaRC *rc) {
    if (rc->range < 0x01000000u) {
        rc->range <<= 8;
        rc->code = (rc->code << 8) | (rc->src < rc->end ? *rc->src++ : 0);
    }
}
static inline uint32_t rc_bit(LzmaRC *rc, uint16_t *p) {
    uint32_t b = (rc->range >> 11) * (*p);
    if (rc->code < b) { rc->range = b; *p += (uint16_t)((2048u - *p) >> 5); rc_norm(rc); return 0; }
    rc->range -= b; rc->code -= b; *p -= (uint16_t)(*p >> 5); rc_norm(rc); return 1;
}
static inline uint32_t rc_direct(LzmaRC *rc, int n) {
    uint32_t res = 0;
    while (n--) {
        rc->range >>= 1; rc->code -= rc->range;
        uint32_t t = 0u - (rc->code >> 31);
        rc->code += rc->range & t;
        res = (res << 1) | (1u + t);
        rc_norm(rc);
    }
    return res;
}
static inline uint32_t rc_tree(LzmaRC *rc, uint16_t *p, int n) {
    uint32_t m = 1;
    for (int i = 0; i < n; i++) m = (m << 1) | rc_bit(rc, &p[m]);
    return m - (1u << n);
}
static inline uint32_t rc_tree_rev(LzmaRC *rc, uint16_t *p, int n) {
    uint32_t m = 1, s = 0;
    for (int i = 0; i < n; i++) { uint32_t b = rc_bit(rc, &p[m]); m = (m << 1) | b; s |= b << i; }
    return s;
}
static uint32_t rc_len(LzmaRC *rc, LzmaLen *l, uint32_t ps) {
    if (!rc_bit(rc, &l->choice)) return rc_tree(rc, l->low[ps], 3);
    if (!rc_bit(rc, &l->choice2)) return 8u + rc_tree(rc, l->mid[ps], 3);
    return 16u + rc_tree(rc, l->high, 8);
}

static uint8_t *lzma1_decode(const uint8_t *in, size_t in_len, size_t *out_len) {
    if (in_len < 18) return NULL;
    uint8_t prop = in[0];
    int lc = prop % 9, lp = (prop / 9) % 5, pb = prop / 45;
    uint64_t uncomp = 0;
    for (int i = 0; i < 8; i++) uncomp |= (uint64_t)in[5 + i] << (8 * i);

    size_t cap = (uncomp != ~0ULL && uncomp < (1ULL << 28)) ? (size_t)uncomp : 65536;
    uint8_t *out = (uint8_t *)malloc(cap);
    size_t pos = 0;

    LzmaRC rc = { in + 18, in + in_len, 0xFFFFFFFFu,
        ((uint32_t)in[14] << 24) | ((uint32_t)in[15] << 16) | ((uint32_t)in[16] << 8) | in[17] };

    uint16_t is_match[12][16], is_rep[12], is_rep_g0[12], is_rep_g1[12], is_rep_g2[12];
    uint16_t is_rep0_long[12][16], pos_slot[4][64], spec_pos[115], align[16];
    LzmaLen match_len, rep_len;
    size_t lit_cnt = (size_t)0x300u << (lc + lp);
    uint16_t *lit = (uint16_t *)malloc(lit_cnt * sizeof(uint16_t));

    #define INITP(a) do { uint16_t *_p = (uint16_t *)&(a); for (size_t _i = 0; _i < sizeof(a)/2; _i++) _p[_i] = 1024; } while (0)
    INITP(is_match); INITP(is_rep); INITP(is_rep_g0); INITP(is_rep_g1);
    INITP(is_rep_g2); INITP(is_rep0_long); INITP(pos_slot); INITP(spec_pos);
    INITP(align); INITP(match_len); INITP(rep_len);
    for (size_t i = 0; i < lit_cnt; i++) lit[i] = 1024;
    #undef INITP

    uint32_t state = 0, rep0 = 0, rep1 = 0, rep2 = 0, rep3 = 0;
    uint32_t pb_mask = (1u << pb) - 1u, lp_mask = (1u << lp) - 1u;

    while (uncomp == ~0ULL || pos < uncomp) {
        uint32_t ps = (uint32_t)pos & pb_mask;
        if (!rc_bit(&rc, &is_match[state][ps])) {
            uint8_t prev = pos ? out[pos - 1] : 0;
            uint32_t ls = (((uint32_t)pos & lp_mask) << lc) + (lc ? (prev >> (8 - lc)) : 0);
            uint16_t *p = &lit[ls * 0x300u];
            uint32_t m = 1;
            if (state < 7) {
                while (m < 0x100) m = (m << 1) | rc_bit(&rc, &p[m]);
            } else {
                uint32_t mb = out[pos - rep0 - 1], offs = 0x100;
                do {
                    uint32_t bm = (mb <<= 1) & offs;
                    uint32_t b = rc_bit(&rc, &p[offs + bm + m]);
                    m = (m << 1) | b;
                    offs &= ~(bm ^ (b << 8));
                } while (m < 0x100);
            }
            if (pos >= cap) { cap *= 2; out = (uint8_t *)realloc(out, cap); }
            out[pos++] = (uint8_t)m;
            state = state < 4 ? 0 : (state < 10 ? state - 3 : state - 6);
        } else {
            uint32_t len;
            if (rc_bit(&rc, &is_rep[state])) {
                if (!rc_bit(&rc, &is_rep_g0[state])) {
                    if (!rc_bit(&rc, &is_rep0_long[state][ps])) {
                        state = state < 7 ? 9 : 11;
                        if (pos >= cap) { cap *= 2; out = (uint8_t *)realloc(out, cap); }
                        out[pos] = out[pos - rep0 - 1]; pos++;
                        continue;
                    }
                } else {
                    uint32_t d;
                    if (!rc_bit(&rc, &is_rep_g1[state])) d = rep1;
                    else {
                        if (!rc_bit(&rc, &is_rep_g2[state])) d = rep2;
                        else { d = rep3; rep3 = rep2; }
                        rep2 = rep1;
                    }
                    rep1 = rep0; rep0 = d;
                }
                len = rc_len(&rc, &rep_len, ps) + 2;
                state = state < 7 ? 8 : 11;
            } else {
                rep3 = rep2; rep2 = rep1; rep1 = rep0;
                len = rc_len(&rc, &match_len, ps) + 2;
                state = state < 7 ? 7 : 10;
                uint32_t slot = rc_tree(&rc, pos_slot[len - 2 < 4 ? len - 2 : 3], 6);
                if (slot < 4) rep0 = slot;
                else {
                    int direct = (int)(slot >> 1) - 1;
                    rep0 = (2u | (slot & 1u)) << direct;
                    if (slot < 14) rep0 += rc_tree_rev(&rc, &spec_pos[rep0 - slot], direct);
                    else {
                        rep0 += rc_direct(&rc, direct - 4) << 4;
                        rep0 += rc_tree_rev(&rc, align, 4);
                        if (rep0 == 0xFFFFFFFFu) break;
                    }
                }
            }
            while (pos + len > cap) { cap *= 2; out = (uint8_t *)realloc(out, cap); }
            for (uint32_t i = 0; i < len; i++) { out[pos] = out[pos - rep0 - 1]; pos++; }
        }
    }
    free(lit);
    *out_len = pos;
    return out;
}

static float fp16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 113; while (!(m & 0x400u)) { m <<= 1; e--; } f = s | (e << 23) | ((m & 0x3FFu) << 13); }
    } else if (e == 31) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112u) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r;
}

typedef struct {
    uint32_t co, ci, ks, nnz;
    CUdeviceptr d_row, d_meta, d_val, d_bias;
} GpuLayer;

static GpuLayer glayers[22];

static CUdeviceptr gpu_upload(const void *src, size_t bytes) {
    CUdeviceptr d = 0;
    cu_check(cu.cuMemAlloc_v2(&d, bytes ? bytes : 4), "cuMemAlloc");
    if (bytes) cu_check(cu.cuMemcpyHtoD_v2(d, src, bytes), "cuMemcpyHtoD");
    return d;
}

static void unpack_and_upload_weights(const uint8_t *b, size_t blen) {
    static const uint32_t shapes[22][3] = {
        {40,3,3},
        {40,40,3},{40,40,3},{40,40,3},{40,40,3},{40,40,3},{40,40,3},
        {80,40,3},{80,80,3},{80,40,1},{80,80,3},{80,80,3},{80,80,3},{80,80,3},
        {160,80,3},{160,160,3},{160,80,1},{160,160,3},{160,160,3},{160,160,3},{160,160,3},
        {10,160,1}
    };
    const uint8_t *a = b + blen - 2985;
    uint16_t h[22]; uint32_t sum_h = 0;
    for (int y = 0; y < 22; y++) { h[y] = (uint16_t)(b[2*y] | (b[2*y+1] << 8)); sum_h += h[y]; }
    uint32_t u = (sum_h + 1) / 2;
    size_t e = blen - 2985 - u;
    const uint8_t *r = b + 44, *v = b + e;
    size_t j = 0, k = 0, p = 0;

    #define READ6() ({ \
        size_t _by = 176 + (p >> 3); \
        uint32_t _w = (uint32_t)a[_by] | ((_by + 1 < 2985) ? ((uint32_t)a[_by + 1] << 8) : 0u); \
        uint32_t _res = (_w >> (p & 7)) & 63u; p += 6; _res; })

    for (int y = 0; y < 22; y++) {
        uint32_t co = shapes[y][0], ci = shapes[y][1], ks = shapes[y][2];
        uint32_t row_len = ci * ks * ks, total = co * row_len;
        int8_t *q = (int8_t *)calloc(total, 1);
        uint32_t x = 0;
        for (int n = 0; n < h[y]; n++) {
            for (;;) { uint8_t z = r[j++]; x += z; if (z < 255) break; }
            q[x] = (int8_t)(((v[k >> 1] >> (4 * (k & 1))) & 15) - 8);
            k++; x++;
        }
        float l = fp16_to_f32((uint16_t)(a[y*8+0] | (a[y*8+1] << 8)));
        float H = fp16_to_f32((uint16_t)(a[y*8+2] | (a[y*8+3] << 8)));
        float B = fp16_to_f32((uint16_t)(a[y*8+4] | (a[y*8+5] << 8)));
        float T = fp16_to_f32((uint16_t)(a[y*8+6] | (a[y*8+7] << 8)));

        float *scale = (float *)calloc(co, sizeof(float));
        for (uint32_t o = 0; o < co; o++) {
            int any = 0;
            for (uint32_t t = 0; t < row_len; t++) if (q[o * row_len + t]) { any = 1; break; }
            if (any) scale[o] = (float)pow(2.0, (double)l + (double)READ6() * ((double)H - (double)l) / 63.0);
        }
        float *bias = (float *)malloc(co * sizeof(float));
        for (uint32_t o = 0; o < co; o++) bias[o] = (float)((double)B + (double)READ6() * ((double)T - (double)B) / 63.0);

        uint32_t *row_ptr = (uint32_t *)malloc((co + 1) * sizeof(uint32_t));
        uint32_t nnz = 0;
        for (uint32_t o = 0; o < co; o++) {
            row_ptr[o] = nnz;
            for (uint32_t t = 0; t < row_len; t++) if (q[o * row_len + t]) nnz++;
        }
        row_ptr[co] = nnz;
        uint32_t *meta = (uint32_t *)malloc((nnz ? nnz : 1) * sizeof(uint32_t));
        float *val = (float *)malloc((nnz ? nnz : 1) * sizeof(float));
        uint32_t idx = 0;
        for (uint32_t o = 0; o < co; o++) {
            for (uint32_t c = 0; c < ci; c++) {
                for (uint32_t ky = 0; ky < ks; ky++) {
                    for (uint32_t kx = 0; kx < ks; kx++) {
                        int8_t qv = q[(o * ci + c) * ks * ks + ky * ks + kx];
                        if (qv) {
                            meta[idx] = (y == 21) ? c : ((c << 4) | (ky << 2) | kx);
                            val[idx] = (float)qv * scale[o];
                            idx++;
                        }
                    }
                }
            }
        }
        glayers[y] = (GpuLayer){
            co, ci, ks, nnz,
            gpu_upload(row_ptr, (co + 1) * sizeof(uint32_t)),
            gpu_upload(meta, nnz * sizeof(uint32_t)),
            gpu_upload(val, nnz * sizeof(float)),
            gpu_upload(bias, co * sizeof(float))
        };
        free(scale); free(bias); free(row_ptr); free(meta); free(val); free(q);
    }
    #undef READ6
}

static uint8_t *read_file(const char *path, size_t *sz, int add_nul) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)n + (add_nul ? 1 : 0));
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { perror("fread"); exit(1); }
    if (add_nul) buf[n] = 0;
    fclose(f);
    *sz = (size_t)n;
    return buf;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static CUfunction fn_prep, fn_conv, fn_gap;

static void launch_conv(int layer_id, CUdeviceptr d_in, CUdeviceptr d_res, CUdeviceptr d_out,
                        uint32_t V, uint32_t hin, uint32_t hout, uint32_t stride, uint32_t pad, uint32_t relu) {
    GpuLayer *L = &glayers[layer_id];
    uint32_t bdim = (hout >= 16) ? 256u : 64u;
    uint32_t tiles = (hout * hout) / bdim;
    uint32_t vblks = (V + 3u) >> 2;
    void *args[] = {
        &d_in, &d_res, &d_out,
        &L->d_row, &L->d_meta, &L->d_val, &L->d_bias,
        &V, &L->ci, &L->co, &hin, &hout, &stride, &pad, &relu
    };
    cu_check(cu.cuLaunchKernel(fn_conv, L->co, tiles, vblks, bdim, 1, 1, 0, NULL, args, NULL), "sparse_conv2d");
}

static void run_batch(const uint8_t *h_imgs, uint8_t *h_preds, uint32_t B, uint32_t nviews,
                      CUdeviceptr d_u8, CUdeviceptr d_x, CUdeviceptr d_y, CUdeviceptr d_z, CUdeviceptr d_preds) {
    uint32_t V = B * nviews;
    cu_check(cu.cuMemcpyHtoD_v2(d_u8, h_imgs, (size_t)B * 3072u), "HtoD imgs");

    void *pargs[] = { &d_u8, &d_y, &nviews };
    cu_check(cu.cuLaunchKernel(fn_prep, B, nviews, 4, 256, 1, 1, 0, NULL, pargs, NULL), "prep_views");

    launch_conv(0, d_y, 0, d_x, V, 32, 32, 1, 1, 1);
    for (int b = 0; b < 3; b++) {
        launch_conv(1 + 2*b, d_x, 0,   d_y, V, 32, 32, 1, 1, 1);
        launch_conv(2 + 2*b, d_y, d_x, d_x, V, 32, 32, 1, 1, 1);
    }
    launch_conv(7, d_x, 0,   d_y, V, 32, 16, 2, 1, 1);
    launch_conv(9, d_x, 0,   d_z, V, 32, 16, 2, 0, 0);
    launch_conv(8, d_y, d_z, d_x, V, 16, 16, 1, 1, 1);
    for (int b = 0; b < 2; b++) {
        launch_conv(10 + 2*b, d_x, 0,   d_y, V, 16, 16, 1, 1, 1);
        launch_conv(11 + 2*b, d_y, d_x, d_x, V, 16, 16, 1, 1, 1);
    }
    launch_conv(14, d_x, 0,   d_y, V, 16, 8, 2, 1, 1);
    launch_conv(16, d_x, 0,   d_z, V, 16, 8, 2, 0, 0);
    launch_conv(15, d_y, d_z, d_x, V, 8,  8, 1, 1, 1);
    for (int b = 0; b < 2; b++) {
        launch_conv(17 + 2*b, d_x, 0,   d_y, V, 8, 8, 1, 1, 1);
        launch_conv(18 + 2*b, d_y, d_x, d_x, V, 8, 8, 1, 1, 1);
    }
    GpuLayer *fc = &glayers[21];
    void *gargs[] = { &d_x, &fc->d_row, &fc->d_meta, &fc->d_val, &fc->d_bias, &d_preds, &nviews };
    cu_check(cu.cuLaunchKernel(fn_gap, B, 1, 1, 160, 1, 1, 0, NULL, gargs, NULL), "gap_fc_argmax");

    cu_check(cu.cuMemcpyDtoH_v2(h_preds, d_preds, B), "DtoH preds");
}

int main(int argc, char **argv) {
    const char *mod_path = NULL, *weights_path = NULL, *imgs_path = NULL, *lbls_path = NULL, *dump_preds = NULL;
    uint32_t N = 0, nviews = 10, batch = 500, warmup = 1;
    int is_npy = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--module") && i + 1 < argc) mod_path = argv[++i];
        else if (!strcmp(argv[i], "--weights") && i + 1 < argc) weights_path = argv[++i];
        else if (!strcmp(argv[i], "--raw") && i + 3 < argc) { imgs_path = argv[++i]; lbls_path = argv[++i]; N = (uint32_t)atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--npy") && i + 2 < argc) { imgs_path = argv[++i]; lbls_path = argv[++i]; is_npy = 1; }
        else if (!strcmp(argv[i], "--views") && i + 1 < argc) nviews = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dump-preds") && i + 1 < argc) dump_preds = argv[++i];
        else { fprintf(stderr, "Usage: %s [--module file.ptx|.cubin] [--weights solver] (--raw imgs.u8 lbls.u8 N | --npy data.npy lbls.npy) [--views 1|10] [--batch B] [--warmup W]\n", argv[0]); return 1; }
    }
    if (!imgs_path) { fprintf(stderr, "Missing --raw or --npy dataset\n"); return 1; }

    /* Load dataset */
    size_t isz = 0, lsz = 0;
    uint8_t *raw_imgs = read_file(imgs_path, &isz, 0);
    uint8_t *raw_lbls = lbls_path ? read_file(lbls_path, &lsz, 0) : NULL;
    const uint8_t *imgs = raw_imgs;
    uint8_t *lbls = NULL;
    if (is_npy) {
        size_t ihdr = 10 + (size_t)(raw_imgs[8] | (raw_imgs[9] << 8));
        imgs = raw_imgs + ihdr;
        N = (uint32_t)((isz - ihdr) / 3072u);
        if (raw_lbls) {
            size_t lhdr = 10 + (size_t)(raw_lbls[8] | (raw_lbls[9] << 8));
            size_t elem_sz = (lsz - lhdr) / N;
            lbls = (uint8_t *)malloc(N);
            for (uint32_t i = 0; i < N; i++) lbls[i] = raw_lbls[lhdr + i * elem_sz];
        }
    } else if (raw_lbls) {
        lbls = raw_lbls;
    }

    /* Init CUDA Driver API */
    load_cuda_driver();
    cu_check(cu.cuInit(0), "cuInit");
    CUdevice dev = 0;
    cu_check(cu.cuDeviceGet(&dev, 0), "cuDeviceGet");
    char dev_name[128] = {0};
    cu_check(cu.cuDeviceGetName(dev_name, sizeof(dev_name), dev), "cuDeviceGetName");
    CUcontext ctx = NULL;
    cu_check(cu.cuCtxCreate_v2(&ctx, 0, dev), "cuCtxCreate");

    /* Load PTX or CUBIN module */
    const void *mod_data = NULL;
    uint8_t *mod_buf = NULL;
    size_t mod_sz = 0;
    if (mod_path) {
        mod_buf = read_file(mod_path, &mod_sz, 1);
        mod_data = mod_buf;
    } else {
#ifdef EMBED_MODULE
        mod_data = EMBED_MODULE_DATA;
        mod_sz = EMBED_MODULE_SIZE;
#else
        fprintf(stderr, "Must pass --module <file.ptx|.cubin>\n");
        return 1;
#endif
    }
    char err_log[8192] = {0};
    int opts[2] = { 5 /* CU_JIT_ERROR_LOG_BUFFER */, 6 /* CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES */ };
    void *opt_vals[2] = { err_log, (void *)(uintptr_t)sizeof(err_log) };
    CUmodule mod = NULL;
    CUresult mr = cu.cuModuleLoadDataEx(&mod, mod_data, 2, opts, opt_vals);
    if (mr != 0) {
        fprintf(stderr, "cuModuleLoadDataEx failed (%d):\n%s\n", mr, err_log);
        return 1;
    }
    cu_check(cu.cuModuleGetFunction(&fn_prep, mod, "prep_views"), "get prep_views");
    cu_check(cu.cuModuleGetFunction(&fn_conv, mod, "sparse_conv2d"), "get sparse_conv2d");
    cu_check(cu.cuModuleGetFunction(&fn_gap,  mod, "gap_fc_argmax"), "get gap_fc_argmax");

    /* Decode LZMA1 weights in pure C and upload sparse CSR to GPU */
    const uint8_t *w_comp = NULL;
    uint8_t *w_file = NULL;
    size_t w_comp_sz = 0;
    if (weights_path) {
        w_file = read_file(weights_path, &w_comp_sz, 0);
        w_comp = w_file;
    } else {
#ifdef EMBED_WEIGHTS
        w_comp = EMBED_WEIGHTS_DATA;
        w_comp_sz = EMBED_WEIGHTS_SIZE;
#else
        fprintf(stderr, "Must pass --weights <solver>\n");
        return 1;
#endif
    }
    double t_dec0 = now_sec();
    size_t w_raw_sz = 0;
    uint8_t *w_raw = lzma1_decode(w_comp, w_comp_sz, &w_raw_sz);
    unpack_and_upload_weights(w_raw, w_raw_sz);
    double t_dec_ms = (now_sec() - t_dec0) * 1000.0;
    free(w_raw);

    /* Allocate GPU activation workspace */
    if (batch > N) batch = N;
    uint32_t Vmax = batch * nviews;
    CUdeviceptr d_u8 = 0, d_x = 0, d_y = 0, d_z = 0, d_preds = 0;
    cu_check(cu.cuMemAlloc_v2(&d_u8,    (size_t)batch * 3072u), "alloc d_u8");
    cu_check(cu.cuMemAlloc_v2(&d_x,     (size_t)Vmax * 40u * 32u * 32u * sizeof(float)), "alloc d_x");
    cu_check(cu.cuMemAlloc_v2(&d_y,     (size_t)Vmax * 40u * 32u * 32u * sizeof(float)), "alloc d_y");
    cu_check(cu.cuMemAlloc_v2(&d_z,     (size_t)Vmax * 80u * 16u * 16u * sizeof(float)), "alloc d_z");
    cu_check(cu.cuMemAlloc_v2(&d_preds, (size_t)batch), "alloc d_preds");

    uint8_t *preds = (uint8_t *)malloc(N);

    /* Warmup */
    for (uint32_t w = 0; w < warmup; w++) {
        run_batch(imgs, preds, batch, nviews, d_u8, d_x, d_y, d_z, d_preds);
    }
    cu_check(cu.cuCtxSynchronize(), "sync after warmup");

    /* Timed full-dataset evaluation */
    CUevent ev0 = NULL, ev1 = NULL;
    cu_check(cu.cuEventCreate(&ev0, 0), "ev0");
    cu_check(cu.cuEventCreate(&ev1, 0), "ev1");
    cu_check(cu.cuEventRecord(ev0, NULL), "record ev0");
    double t0 = now_sec();

    for (uint32_t off = 0; off < N; off += batch) {
        uint32_t cur = (off + batch <= N) ? batch : (N - off);
        run_batch(imgs + (size_t)off * 3072u, preds + off, cur, nviews, d_u8, d_x, d_y, d_z, d_preds);
    }
    cu_check(cu.cuEventRecord(ev1, NULL), "record ev1");
    cu_check(cu.cuEventSynchronize(ev1), "sync ev1");
    double wall_ms = (now_sec() - t0) * 1000.0;
    float gpu_ms = 0.0f;
    cu_check(cu.cuEventElapsedTime(&gpu_ms, ev0, ev1), "elapsed");

    uint32_t correct = 0;
    if (lbls) {
        for (uint32_t i = 0; i < N; i++) if (preds[i] == lbls[i]) correct++;
    }
    const char *kind = (((const uint8_t *)mod_data)[0] == 0x7f && ((const uint8_t *)mod_data)[1] == 'E') ? "SASS-CUBIN" : "PTX";
    printf("GPU: %s | Module: %s (%zu B) | Weights: %zu->%zu B (decode+upload %.2f ms)\n",
           dev_name, kind, mod_sz, w_comp_sz, w_raw_sz, t_dec_ms);
    printf("Eval: N=%u views=%u batch=%u | Acc: %u/%u = %.2f%% | Wall: %.2f ms (%.1f img/s) | GPU: %.2f ms (%.1f img/s)\n",
           N, nviews, batch, correct, N, lbls ? (100.0 * correct / N) : 0.0,
           wall_ms, (1000.0 * N) / wall_ms, gpu_ms, (1000.0 * N) / gpu_ms);

    if (dump_preds) {
        FILE *fp = fopen(dump_preds, "wb");
        if (fp) { fwrite(preds, 1, N, fp); fclose(fp); }
    }

    cu.cuEventDestroy_v2(ev0); cu.cuEventDestroy_v2(ev1);
    cu.cuMemFree_v2(d_u8); cu.cuMemFree_v2(d_x); cu.cuMemFree_v2(d_y); cu.cuMemFree_v2(d_z); cu.cuMemFree_v2(d_preds);
    for (int y = 0; y < 22; y++) {
        cu.cuMemFree_v2(glayers[y].d_row); cu.cuMemFree_v2(glayers[y].d_meta);
        cu.cuMemFree_v2(glayers[y].d_val); cu.cuMemFree_v2(glayers[y].d_bias);
    }
    cu.cuModuleUnload(mod);
    cu.cuCtxDestroy_v2(ctx);
    free(preds); free(raw_imgs); if (is_npy) free(lbls); free(raw_lbls); free(mod_buf); free(w_file);
    return 0;
}
