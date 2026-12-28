/* Tiniest-34k, CIFAR-10.  cc -O3 cifar34k.c -lm -o cifar34k
 * ./cifar34k [--1view|--10view] [--logits] [--raw] [-j N] images [labels]
 * Reads ./solver, or build with -DEMBEDDED after: xxd -i <solver >solver.inc
 * Inputs: official test_batch, labeled CIFAR .bin, or uint8 Nx32x32x3
 * raw RGB / .npy (v1, C order). Optional labels: raw bytes or u1/i4 .npy.
 * --raw forces headerless RGB. With labels prints accuracy, otherwise one
 * class per line. --logits prints the unnormalized weighted sum instead.
 * Add -DUSE_PTHREADS -pthread to enable -j for batch scoring only.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifdef USE_PTHREADS
#include <pthread.h>
#endif

static void fail(const char *s)
{
    fprintf(stderr, "cifar34k: %s\n", s);
    exit(EXIT_FAILURE);
}

static void check(int ok)
{
    if (!ok) fail("invalid or truncated solver/data");
}

static FILE *open_file(const char *name)
{
    FILE *f = fopen(name, "rb");
    if (!f) { perror(name); exit(EXIT_FAILURE); }
    return f;
}

enum { BYTES = 32870, PARAMS = 97530, STREAMS = 19 };
static float weights[PARAMS];

typedef struct {
    const uint8_t *data;
    int pos, meta, used, at[STREAMS], end[STREAMS];
    int8_t symbols[100774];
} Decoder;

static unsigned byte(Decoder *d)
{
    check(d->pos < BYTES);
    return d->data[d->pos++];
}

/* Each 16-bit table stores all high bytes, then all low bytes. */
static unsigned word(const uint8_t *p, int n, int i)
{
    return p[i] * 256u + p[n+i];
}

static float half(Decoder *d)
{
    check(d->meta < 176);
    int h = word(d->data + 676, 176, d->meta++);
    int e = (h >> 10) & 31;
    check(e != 31);
    float v = ldexpf((h & 1023) + (e ? 1024 : 0), e ? e-25 : -24);
    return h & 32768 ? -v : v;
}

static void decode(Decoder *d)
{
    static const int count[] = {
        1152,426,88, 5840,18224,42272,12000, 3913,1820,931,3850,
        1512,637,1063,1367,740,375, 1400,3164
    };
    int h = 0, pos = 0;
    d->pos = 2*(338+176);
    for (int s = 0; s < STREAMS; s++) {
        int k = s == 0 ? 4 : s == 1 ? 10 : s == 2 ? 2 :
                s < 7 ? 11 : s < 17 ? 15 : 64;
        unsigned c[65] = {0};
        for (int j = 0; j < k; j++) c[j+1] = c[j] + word(d->data, 338, h++);
        check(c[k] == 4096);
        uint32_t x = 0;
        for (int i = 0; i < 4; i++) x = (x << 8) | byte(d);
        d->at[s] = pos;
        d->end[s] = pos + count[s];
        while (pos < d->end[s]) {
            unsigned r = x & 4095;
            int j = 0;
            while (c[j+1] <= r) j++;
            d->symbols[pos++] = j - (s >= 3 && s < 17 ? k/2 : 0);
            x = (x >> 12) * (c[j+1]-c[j]) + r - c[j];
            while (x < 8388608) x = (x << 8) | byte(d);
        }
        check(x == 8388608);
    }
    check(h == 338 && d->pos == BYTES);
}

static int take(Decoder *d, int s)
{
    check(d->at[s] < d->end[s]);
    return d->symbols[d->at[s]++];
}

/* Streams 0..2 choose a codebook per pointwise row, other row, or tensor.
 * A matrix is immediately followed by its bias vector in inference order. */
static void tensor(Decoder *d, int rows, int fan, int pointwise)
{
    float lo = half(d), step = half(d);
    int scales = 17 + take(d, 2);
    check(d->used + rows * (fan ? fan : 1) <= PARAMS);
    for (int i = 0; i < rows; i++) {
        float z = take(d, scales) * step + lo;
        if (!fan) weights[d->used++] = z;
        else {
            int s = pointwise ? 3 + take(d, 0) : 7 + take(d, 1);
            for (int j = 0; j < fan; j++) weights[d->used++] = take(d, s) * z;
        }
    }
    if (fan) tensor(d, rows, 0, 0);
}

static void load(void)
{
    Decoder *d = calloc(1, sizeof *d);
    if (!d) fail("out of memory");
#ifdef EMBEDDED
    static const uint8_t packed[] = {
#include "solver.inc"
    };
    check(sizeof packed == BYTES);
#else
    uint8_t *packed = malloc(BYTES);
    if (!packed) fail("out of memory");
    FILE *f = open_file("solver");
    check(fread(packed, 1, BYTES, f) == BYTES && getc(f) == EOF && !ferror(f));
    fclose(f);
#endif
    d->data = packed;
    decode(d);
    for (int n = 48; n <= 80; n += 32) {
        tensor(d, n, n == 48 ? 27 : 48, 0);
        for (int i = 0; i < 2; i++) tensor(d, n, 0, 0);
        for (int b = 0; b < 3; b++) {
            for (int i = 0; i < 3; i++) tensor(d, n/4, i ? 49 : 9, 0);
            for (int i = 0; i < 2; i++) tensor(d, n, 0, 0);
            tensor(d, 2*n, n, 1);
            tensor(d, n, n, 1);
            tensor(d, n, 0, 0);
        }
    }
    tensor(d, 10, 80, 0);
    check(d->used == PARAMS && d->meta == 176);
    for (int i = 0; i < STREAMS; i++) check(d->at[i] == d->end[i]);
#ifndef EMBEDDED
    free(packed);
#endif
    free(d);
}

enum { TILE = 16, MAP = 48*32*32, RGB = 3072 };
typedef struct {
    float a[MAP], b[MAP], scores[10];
    uint8_t image[RGB];
} Work;

/* One output plane, CHW. Clip each shifted row to avoid padded buffers.
 * A null kernel means 3x3 average pooling, including zeros in the divisor. */
static void plane(const float *restrict x, float *restrict y, int n, int in,
                  int k, int stride, int dil, const float *w, float bias)
{
    int side = n*stride, pad = (k-1)*dil/2;
    memset(y, 0, n*n*sizeof *y);
    for (int c = 0; c < in; c++, x += side*side) {
        for (int i = 0; i < k*k; i++) {
            float a = w ? w[c*k*k+i] : 1;
            if (!a) continue;
            int dy = (i/k)*dil - pad, dx = (i%k)*dil - pad;
            int l = dx < 0 ? (stride-1-dx)/stride : 0;
            int r = n - (dx > 0 ? dx/stride : 0);
            for (int j = 0; j < n; j++) {
                int row = j*stride + dy;
                if (row < 0 || row >= side) continue;
                const float *p = x + (row*side + stride*l + dx);
                float *q = y + j*n + l;
                if (stride == 1)
                    for (int t = 0; t < r-l; t++) q[t] += p[t]*a;
                else
                    for (int t = 0; t < r-l; t++) q[t] += p[2*t]*a;
            }
        }
    }
    for (int i = 0; i < n*n; i++) y[i] = w ? y[i]+bias : y[i]/9;
}

static void norm(float *restrict x, int area, int n, const float *w, float *restrict m)
{
    float *v = m + TILE;
    for (int p = 0; p < area; p += TILE) {
        memset(m, 0, 2*TILE*sizeof *m);
        for (int i = 0; i < n; i++)
            for (int t = 0; t < TILE; t++) m[t] += x[i*area+p+t];
        for (int t = 0; t < TILE; t++) m[t] /= n;
        for (int i = 0; i < n; i++)
            for (int t = 0; t < TILE; t++) {
                float a = x[i*area+p+t] - m[t];
                v[t] += a*a;
            }
        for (int t = 0; t < TILE; t++) v[t] = 1/sqrtf(v[t]/n + 1e-5f);
        for (int i = 0; i < n; i++)
            for (int t = 0; t < TILE; t++) {
                int j = i*area+p+t;
                x[j] = (x[j]-m[t])*v[t]*w[i] + w[n+i];
            }
    }
}

static void pointwise(const float *restrict x, float *restrict y,
                      int in, int out, const float *w)
{
    const float *bias = w + in*out;
    for (int i = 0; i < out; i++, y += TILE, w += in) {
        memset(y, 0, TILE*sizeof *y);
        for (int j = 0; j < in; j++)
            for (int t = 0; t < TILE; t++) y[t] += w[j]*x[j*TILE+t];
        for (int t = 0; t < TILE; t++) y[t] += bias[i];
    }
}

static const float *block(float *x, float *buf, int side, int n, const float *w)
{
    int q = n/4, area = side*side;
    for (int part = 1; part <= 3; part++) {
        int k = part == 1 ? 3 : 7;
        for (int c = 0; c < q; c++) {
            int off = (part*q+c)*area;
            const float *p = x + off;
            if (part == 3) {
                plane(p, buf, side, 1, 3, 1, 1, NULL, 0);
                p = buf;
            }
            plane(p, buf+off, side, 1, k, 1, part == 3 ? 3 : 1,
                  w+c*k*k, w[q*k*k+c]);
        }
        w += q*(k*k+1);
    }
    const float *pw1 = w + 2*n, *pw2 = pw1 + 2*n*(n+1), *rs = pw2 + n*(n+1);
    /* The first quarter bypasses filtering, leaving room in buf for the
     * current normalized tile and both gate halves, even at 16x16. */
    float *ab = buf + n*TILE;
    for (int p = 0; p < area; p += TILE) {
        for (int c = 0; c < n; c++)
            memcpy(buf+c*TILE, (c < q ? x : buf)+c*area+p, TILE*sizeof *x);
        norm(buf, TILE, n, w, ab);
        pointwise(buf, ab, n, 2*n, pw1);
        for (int i = 0; i < n*TILE; i++) {
            float a = ab[i];
            ab[i] = a*tanhf(expf(a < 4 ? a : 4))*ab[i+n*TILE];
        }
        pointwise(ab, buf, n, n, pw2);
        for (int c = 0; c < n; c++)
            for (int t = 0; t < TILE; t++) {
                int j = c*area+p+t;
                x[j] = buf[c*TILE+t] + x[j]*rs[c];
            }
    }
    return rs + n;
}

static int reflect(int x)
{
    return x < 0 ? -x : x > 31 ? 62-x : x;
}

static int predict(Work *s, int chw, int views)
{
    static const int mean[] = {125,123,114}, sd[] = {63,62,67};
    static const int shift[][2] = {{0,0},{-1,-1},{-1,1},{1,-1},{1,1}};
    memset(s->scores, 0, sizeof s->scores);
    for (int v = 0; v < views; v++) {
        for (int i = 0; i < 1024; i++) {
            int r = reflect(i/32 + shift[v/2][0]);
            int c = reflect((v%2 ? 31-i%32 : i%32) + shift[v/2][1]);
            int p = r*32+c;
            for (int j = 0; j < 3; j++) {
                int a = s->image[chw ? j*1024+p : 3*p+j];
                s->b[j*1024+i] = (float)(a-mean[j])/sd[j];
            }
        }
        const float *w = weights;
        for (int stage = 0; stage < 2; stage++) {
            int side = 32 >> stage, n = stage ? 80 : 48;
            int k = 3+stage, fan = 3*k*k;
            float *x = stage ? s->b : s->a, *buf = stage ? s->a : s->b;
            for (int i = 0; i < n; i++) {
                int group = stage ? i/5 : 0;
                plane(buf+group*RGB, x+i*side*side, side, 3, k, stage+1, 1,
                      w+i*fan, w[n*fan+i]);
            }
            w += n*(fan+1);
            norm(x, side*side, n, w, buf);
            w += 2*n;
            for (int i = 0; i < 3; i++) w = block(x, buf, side, n, w);
        }
        for (int i = 0; i < 80; i++) {
            double sum = 0;
            for (int p = 0; p < 256; p++) sum += s->b[i*256+p];
            s->a[i] = (float)(sum/256);
        }
        for (int i = 0; i < 10; i++) {
            float sum = 0;
            for (int j = 0; j < 80; j++) sum += w[i*80+j]*s->a[j];
            s->scores[i] += (v < 2 ? 2 : 1) * (sum + w[800+i]);
        }
    }
    int best = 0;
    for (int i = 1; i < 10; i++) if (s->scores[i] > s->scores[best]) best = i;
    return best;
}

typedef struct {
    FILE *images, *labels;
    long count, next, hits;
    int width, label_bytes, views, logits;
} Job;

/* Recognize just the official Python batch layout, never execute pickle.
 * Width 0 denotes its two separate label and planar image streams. */
static long layout(FILE *f, int *width, int raw)
{
    check(!fseek(f, 0, SEEK_END));
    long bytes = ftell(f), count = 0;
    check(bytes > 0 && !fseek(f, 0, SEEK_SET));
    if (!raw && bytes >= 10) {
        uint8_t magic[10];
        check(fread(magic, 1, 10, f) == 10);
        if (!memcmp(magic, "\x93NUMPY\1\0", 8)) {
            int n = magic[8] + 256*magic[9];
            char h[512] = {0};
            check(n < 512 && fread(h, 1, n, f) == (size_t)n);
            check(strstr(h, "'fortran_order': False") != NULL);
            if (*width == 1 && strstr(h, "'<i4'")) *width = 4;
            else check(strstr(h, "'|u1'") != NULL);
            char *shape = strstr(h, "'shape': ("), *end;
            const char *tail = *width == RGB ? ", 32, 32, 3)" : ",)";
            check(shape != NULL);
            count = strtol(shape+10, &end, 10);
            check(count > 0 && !strncmp(end, tail, strlen(tail)));
            bytes -= n + 10;
        } else if (*width == RGB && !memcmp(magic, "\200\2}q\1(U\13ba", 10)) {
            check(bytes == 31035526 && !fseek(f, 20212, SEEK_SET));
            check(fread(magic, 1, 5, f) == 5 && !memcmp(magic, "T\0\300\324\1", 5));
            *width = 0;
            return 10000;
        } else {
            check(!fseek(f, 0, SEEK_SET));
            if (*width == RGB && bytes % (RGB+1) == 0) *width = RGB+1;
        }
    }
    check(bytes % *width == 0 && (!count || bytes / *width == count));
    return bytes / *width;
}

#ifdef USE_PTHREADS
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
#define LOCK() pthread_mutex_lock(&lock)
#define UNLOCK() pthread_mutex_unlock(&lock)
#else
#define LOCK() ((void)0)
#define UNLOCK() ((void)0)
#endif

static void *worker(void *arg)
{
    Job *j = arg;
    Work *s = malloc(sizeof *s);
    if (!s) fail("out of memory");
    long hits = 0;
    for (;;) {
        LOCK();
        if (j->next == j->count) { j->hits += hits; UNLOCK(); break; }
        j->next++;
        int label = -1;
        if (j->labels) {
            if (!j->width) {
                int c;
                do c = getc(j->labels); while (c == 'e' || c == '(');
                check(c == 'K');
            }
            label = getc(j->labels);
            check(label >= 0 && label < 10);
            for (int i = 1; i < j->label_bytes; i++) check(getc(j->labels) == 0);
        }
        check(fread(s->image, 1, RGB, j->images) == RGB);
        UNLOCK();
        int pred = predict(s, j->width != RGB, j->views);
        if (j->logits) {
            for (int i = 0; i < 10; i++)
                printf("%.9g%c", s->scores[i], i == 9 ? '\n' : ' ');
        } else if (label < 0) printf("%d\n", pred);
        else hits += pred == label;
    }
    free(s);
    return NULL;
}

static void usage(void)
{
    fail("usage: cifar34k [--1view|--10view] [--raw] [--logits] "
#ifdef USE_PTHREADS
         "[-j N] "
#endif
         "images [labels]");
}

int main(int argc, char **argv)
{
    Job j = {.width = RGB, .label_bytes = 1, .views = 10};
    int raw = 0, threads = 1, i;
    for (i = 1; i < argc && argv[i][0] == '-'; i++) {
        if (!strcmp(argv[i], "--1view")) j.views = 1;
        else if (!strcmp(argv[i], "--10view")) j.views = 10;
        else if (!strcmp(argv[i], "--logits")) j.logits = 1;
        else if (!strcmp(argv[i], "--raw")) raw = 1;
#ifdef USE_PTHREADS
        else if (!strcmp(argv[i], "-j") && i+1 < argc) {
            char *end;
            long n = strtol(argv[++i], &end, 10);
            if (*end || n < 1 || n > 256) usage();
            threads = (int)n;
        }
#endif
        else usage();
    }
    if (argc-i < 1 || argc-i > 2) usage();
    j.images = open_file(argv[i]);
    j.count = layout(j.images, &j.width, raw);
    if (j.width != RGB) {
        if (argc-i != 1) usage();
        j.labels = j.images;
        if (!j.width) {
            j.labels = open_file(argv[i]);
            check(!fseek(j.labels, 59, SEEK_SET));
        }
    } else if (argc-i == 2) {
        j.labels = open_file(argv[i+1]);
        check(layout(j.labels, &j.label_bytes, 0) == j.count);
    }
    if (threads > 1 && (!j.labels || j.logits)) usage();
    load();
#ifdef USE_PTHREADS
    pthread_t pool[255];
    for (i = 1; i < threads; i++)
        if (pthread_create(&pool[i-1], NULL, worker, &j)) fail("pthread_create");
#endif
    worker(&j);
#ifdef USE_PTHREADS
    for (i = 1; i < threads; i++)
        if (pthread_join(pool[i-1], NULL)) fail("pthread_join");
#endif
    if (j.labels && !j.logits) printf("%ld/%ld (%.2f%%)\n", j.hits, j.count, 100.*j.hits/j.count);
    if (j.labels && j.labels != j.images) fclose(j.labels);
    fclose(j.images);
    return fflush(stdout) != 0 || ferror(stdout);
}
