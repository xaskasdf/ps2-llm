/* Minimal Llama2.c-based inference for PS2 (C89-friendly) */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <time.h>

typedef unsigned long long uint64;

#define REAL_EPSILON 1e-5f
#define MODEL_MAGIC_BNET 0x54454e42u /* 'BNET' little-endian */

static float safe_exp(float x) { return expf(x); }
static float safe_sqrt(float x) { return sqrtf(x); }

/* ---------- Bump allocator ---------- */
static unsigned char* llm_bump_base = NULL;
static size_t llm_bump_capacity = 0;
static size_t llm_bump_offset = 0;
static size_t llm_mem_current = 0;
static size_t llm_mem_peak = 0;

static void llm_bump_init(void* base, size_t capacity) {
    llm_bump_base = (unsigned char*)base;
    llm_bump_capacity = capacity;
    llm_bump_offset = 0;
    llm_mem_current = 0;
    llm_mem_peak = 0;
}

static size_t llm_bump_watermark = 0; /* persistent data lives below this */

static void llm_bump_set_watermark(void) {
    llm_bump_watermark = llm_bump_offset;
}

static void llm_bump_reset(void) {
    llm_bump_offset = llm_bump_watermark;
    llm_mem_current = llm_bump_offset;
}

static void* llm_malloc(size_t size) {
    size_t aligned_off;
    if (size == 0) return NULL;
    /* 16-byte alignment */
    aligned_off = (llm_bump_offset + 15) & ~(size_t)15;
    if (aligned_off + size > llm_bump_capacity) {
        printf("llm_malloc: OOM (need %lu, have %lu)\n",
               (unsigned long)(aligned_off + size),
               (unsigned long)llm_bump_capacity);
        return NULL;
    }
    llm_bump_offset = aligned_off + size;
    llm_mem_current = llm_bump_offset;
    if (llm_mem_current > llm_mem_peak) llm_mem_peak = llm_mem_current;
    return (void*)(llm_bump_base + aligned_off);
}

static void* llm_calloc(size_t n, size_t size) {
    size_t total = n * size;
    void* ptr = llm_malloc(total);
    if (ptr) memset(ptr, 0, total);
    return ptr;
}

static void llm_free(void* ptr) {
    (void)ptr; /* bump allocator: no-op */
}

#define malloc llm_malloc
#define calloc llm_calloc
#define free llm_free

/* ---------- Core model structs ---------- */

typedef struct {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
    float rope_theta;
    int n_unique_layers;  /* BNET v3: unique weight blocks (block sharing) */
    int n_registers;      /* BNET v3: register token count */
} Config;

typedef struct {
    float* token_embedding_table;
    float* rms_att_weight;
    float* rms_ffn_weight;
    float* wq;
    float* wk;
    float* wv;
    float* wo;
    float* w1;
    float* w2;
    float* w3;
    float* rms_final_weight;
    float* wcls;
    /* Quantized weights (ternary=1, q4=4, q8=8) */
    int quantized;
    int quant_type; /* 0=float, 1=ternary, 4=q4, 8=q8 */
    unsigned char* q_token;
    float* q_token_s;
    unsigned char* q_wq;
    float* q_wq_s;
    unsigned char* q_wk;
    float* q_wk_s;
    unsigned char* q_wv;
    float* q_wv_s;
    unsigned char* q_wo;
    float* q_wo_s;
    unsigned char* q_w1;
    float* q_w1_s;
    unsigned char* q_w2;
    float* q_w2_s;
    unsigned char* q_w3;
    float* q_w3_s;
    unsigned char* q_wcls;
    float* q_wcls_s;
    /* BNET v3 (brandon): DWA + register tokens */
    float* dwa_weights;       /* [n_layers * (n_layers + 1)] */
    float* register_tokens;   /* [n_registers * dim] */
    float* all_h;             /* [(n_layers + 1) * dim] DWA scratch */
    float* v_first;           /* [kv_dim] value residual scratch */
} TransformerWeights;

typedef struct {
    float *x;
    float *xb;
    float *xb2;
    float *hb;
    float *hb2;
    float *q;
    float *k;
    float *v;
    float *att;
    float *logits;
    float* key_cache;
    float* value_cache;
} RunState;

typedef struct {
    Config config;
    TransformerWeights weights;
    RunState state;
} Transformer;

typedef struct {
    int error_code;
    Config cfg;
    size_t expected_bytes;
    size_t model_size;
    int shared_weights;
    int freq_blocks;
} llm_error_info_t;

static llm_error_info_t g_llm_err;

const llm_error_info_t* llm_get_error_info(void) {
    return &g_llm_err;
}

/* Forward declarations for endian-aware readers */
static int read_i32_le(const unsigned char** p, const unsigned char* end);
static float read_f32_le(const unsigned char** p, const unsigned char* end);

static int read_config_from_memory(const unsigned char* data, size_t size, Config* config, int* out_shared) {
    const unsigned char* p = data;
    const unsigned char* end = data + size;
    int raw_vocab;

    if (size < 7 * 4) return -1;
    config->dim = read_i32_le(&p, end);
    config->hidden_dim = read_i32_le(&p, end);
    config->n_layers = read_i32_le(&p, end);
    config->n_heads = read_i32_le(&p, end);
    config->n_kv_heads = read_i32_le(&p, end);
    raw_vocab = read_i32_le(&p, end);
    config->seq_len = read_i32_le(&p, end);

    if (out_shared) *out_shared = (raw_vocab < 0);
    if (raw_vocab < 0) raw_vocab = -raw_vocab;
    config->vocab_size = raw_vocab;
    config->rope_theta = 10000.0f; /* default; overridden by BNET v2 */

    /* basic sanity checks */
    if (config->dim <= 0 || config->dim > 4096) return -2;
    if (config->hidden_dim <= 0 || config->hidden_dim > 16384) return -3;
    if (config->n_layers <= 0 || config->n_layers > 64) return -4;
    if (config->n_heads <= 0 || config->n_heads > 64) return -5;
    if (config->n_kv_heads <= 0 || config->n_kv_heads > config->n_heads) return -6;
    if (config->vocab_size <= 0 || config->vocab_size > 200000) return -7;
    if (config->seq_len <= 0 || config->seq_len > 8192) return -8;
    return 0;
}

/* forward for BitNet sizing */
static size_t qbytes_for(int out, int in);

static size_t expected_model_bytes(Config* config, int shared_weights, int freq_cis_blocks) {
    size_t total_floats = 0;
    size_t head_size = (size_t)config->dim / (size_t)config->n_heads;
    size_t kv_dim = (size_t)config->dim * (size_t)config->n_kv_heads / (size_t)config->n_heads;

    total_floats += (size_t)config->vocab_size * (size_t)config->dim; /* token embedding */
    total_floats += (size_t)config->n_layers * (size_t)config->dim;   /* rms_att */
    total_floats += (size_t)config->n_layers * (size_t)config->dim * (size_t)config->dim; /* wq */
    total_floats += (size_t)config->n_layers * (size_t)config->dim * kv_dim;              /* wk */
    total_floats += (size_t)config->n_layers * (size_t)config->dim * kv_dim;              /* wv */
    total_floats += (size_t)config->n_layers * (size_t)config->dim * (size_t)config->dim; /* wo */
    total_floats += (size_t)config->n_layers * (size_t)config->dim;                        /* rms_ffn */
    total_floats += (size_t)config->n_layers * (size_t)config->dim * (size_t)config->hidden_dim; /* w1 */
    total_floats += (size_t)config->n_layers * (size_t)config->dim * (size_t)config->hidden_dim; /* w2 */
    total_floats += (size_t)config->n_layers * (size_t)config->dim * (size_t)config->hidden_dim; /* w3 */
    total_floats += (size_t)config->dim;                                                     /* rms_final */
    /* freq_cis blocks: 0, 1, or 2 (real+imag) */
    if (freq_cis_blocks > 0) {
        total_floats += (size_t)freq_cis_blocks * (size_t)config->seq_len * head_size;
    }
    if (!shared_weights) {
        total_floats += (size_t)config->vocab_size * (size_t)config->dim;                      /* wcls */
    }

    return 7 * 4 + total_floats * 4;
}

static size_t expected_bitnet_bytes(Config* config, int shared_weights, int freq_cis_blocks) {
    size_t total = 0;
    size_t head_size = (size_t)config->dim / (size_t)config->n_heads;
    size_t kv_dim = (size_t)config->dim * (size_t)config->n_kv_heads / (size_t)config->n_heads;
    size_t layers = (size_t)config->n_layers;
    size_t vocab = (size_t)config->vocab_size;
    size_t dim = (size_t)config->dim;
    size_t hidden = (size_t)config->hidden_dim;
    size_t header_bytes = 12 * 4; /* magic + version + quant + flags + freq + 7 config ints */

    total += header_bytes;

    /* token embedding: scales + packed ternary */
    total += vocab * sizeof(float);
    total += qbytes_for((int)vocab, (int)dim);

    /* rms weights */
    total += layers * dim * sizeof(float); /* rms_att */

    /* wq */
    total += layers * dim * sizeof(float); /* scales */
    total += layers * qbytes_for((int)dim, (int)dim);

    /* wk / wv */
    total += layers * kv_dim * sizeof(float);
    total += layers * qbytes_for((int)kv_dim, (int)dim);
    total += layers * kv_dim * sizeof(float);
    total += layers * qbytes_for((int)kv_dim, (int)dim);

    /* wo */
    total += layers * dim * sizeof(float);
    total += layers * qbytes_for((int)dim, (int)dim);

    /* rms_ffn */
    total += layers * dim * sizeof(float);

    /* w1 / w2 / w3 */
    total += layers * hidden * sizeof(float);
    total += layers * qbytes_for((int)hidden, (int)dim);
    total += layers * dim * sizeof(float);
    total += layers * qbytes_for((int)dim, (int)hidden);
    total += layers * hidden * sizeof(float);
    total += layers * qbytes_for((int)hidden, (int)dim);

    /* rms_final */
    total += dim * sizeof(float);

    /* freq_cis blocks */
    if (freq_cis_blocks > 0) {
        total += (size_t)freq_cis_blocks * (size_t)config->seq_len * head_size * sizeof(float);
    }

    /* wcls */
    if (!shared_weights) {
        total += vocab * sizeof(float);
        total += qbytes_for((int)vocab, (int)dim);
    }

    return total;
}

static int detect_model_layout(size_t model_size, Config* config, int shared_from_cfg,
                               int* out_shared, int* out_freq_blocks, size_t* out_expected) {
    size_t head_size = (size_t)config->dim / (size_t)config->n_heads;
    size_t kv_dim = (size_t)config->dim * (size_t)config->n_kv_heads / (size_t)config->n_heads;
    size_t base_floats = 0;
    size_t remaining_floats;
    int shared;
    int freq_blocks;

    if (model_size < 7 * 4) return -20;

    base_floats += (size_t)config->vocab_size * (size_t)config->dim; /* token embedding */
    base_floats += (size_t)config->n_layers * (size_t)config->dim;   /* rms_att */
    base_floats += (size_t)config->n_layers * (size_t)config->dim * (size_t)config->dim; /* wq */
    base_floats += (size_t)config->n_layers * (size_t)config->dim * kv_dim;              /* wk */
    base_floats += (size_t)config->n_layers * (size_t)config->dim * kv_dim;              /* wv */
    base_floats += (size_t)config->n_layers * (size_t)config->dim * (size_t)config->dim; /* wo */
    base_floats += (size_t)config->n_layers * (size_t)config->dim;                        /* rms_ffn */
    base_floats += (size_t)config->n_layers * (size_t)config->dim * (size_t)config->hidden_dim; /* w1 */
    base_floats += (size_t)config->n_layers * (size_t)config->dim * (size_t)config->hidden_dim; /* w2 */
    base_floats += (size_t)config->n_layers * (size_t)config->dim * (size_t)config->hidden_dim; /* w3 */
    base_floats += (size_t)config->dim;                                                     /* rms_final */

    remaining_floats = (model_size - 7 * 4) / 4;
    if (remaining_floats < base_floats) return -21;
    remaining_floats -= base_floats;

    /* Try to match remaining floats to freq_cis blocks + optional wcls */
    for (shared = 0; shared <= 1; shared++) {
        size_t wcls_floats = shared ? 0 : (size_t)config->vocab_size * (size_t)config->dim;
        if (remaining_floats < wcls_floats) continue;
        {
            size_t freq_floats = remaining_floats - wcls_floats;
            size_t block = (size_t)config->seq_len * head_size;
            if (block == 0) continue;
            if (freq_floats % block != 0) continue;
            freq_blocks = (int)(freq_floats / block);
            if (freq_blocks < 0 || freq_blocks > 2) continue;
        }

        if (out_shared) *out_shared = shared;
        if (out_freq_blocks) *out_freq_blocks = freq_blocks;
        if (out_expected) *out_expected = expected_model_bytes(config, shared, freq_blocks);
        return 0;
    }

    /* Fallback: honor config shared flag, assume 1 freq block */
    if (out_shared) *out_shared = shared_from_cfg;
    if (out_freq_blocks) *out_freq_blocks = 1;
    if (out_expected) *out_expected = expected_model_bytes(config, shared_from_cfg, 1);
    return -22;
}

static void malloc_run_state(RunState* s, Config* p) {
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    s->x = (float*)calloc(p->dim, sizeof(float));
    s->xb = (float*)calloc(p->dim, sizeof(float));
    s->xb2 = (float*)calloc(p->dim, sizeof(float));
    s->hb = (float*)calloc(p->hidden_dim, sizeof(float));
    s->hb2 = (float*)calloc(p->hidden_dim, sizeof(float));
    s->q = (float*)calloc(p->dim, sizeof(float));
    s->key_cache = (float*)calloc(p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->value_cache = (float*)calloc(p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->att = (float*)calloc(p->n_heads * p->seq_len, sizeof(float));
    s->logits = (float*)calloc(p->vocab_size, sizeof(float));
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q ||
        !s->key_cache || !s->value_cache || !s->att || !s->logits) {
        fprintf(stderr, "llm: malloc failed\n");
        exit(1);
    }
}

static void free_run_state(RunState* s) {
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->hb);
    free(s->hb2);
    free(s->q);
    free(s->att);
    free(s->logits);
    free(s->key_cache);
    free(s->value_cache);
}

/* ---------- Endianness helpers ---------- */
static int read_i32_le(const unsigned char** p, const unsigned char* end) {
    unsigned int v;
    const unsigned char* b = *p;
    if (b + 4 > end) {
        fprintf(stderr, "llm: unexpected EOF in model\n");
        exit(1);
    }
    v = (unsigned int)b[0] |
        ((unsigned int)b[1] << 8) |
        ((unsigned int)b[2] << 16) |
        ((unsigned int)b[3] << 24);
    *p = b + 4;
    return (int)v;
}

static unsigned int read_u32_le(const unsigned char** p, const unsigned char* end) {
    unsigned int v;
    const unsigned char* b = *p;
    if (b + 4 > end) {
        fprintf(stderr, "llm: unexpected EOF in model\n");
        exit(1);
    }
    v = (unsigned int)b[0] |
        ((unsigned int)b[1] << 8) |
        ((unsigned int)b[2] << 16) |
        ((unsigned int)b[3] << 24);
    *p = b + 4;
    return v;
}

static float read_f32_le(const unsigned char** p, const unsigned char* end) {
    unsigned int v;
    float f;
    const unsigned char* b = *p;
    if (b + 4 > end) {
        fprintf(stderr, "llm: unexpected EOF in model\n");
        exit(1);
    }
    v = (unsigned int)b[0] |
        ((unsigned int)b[1] << 8) |
        ((unsigned int)b[2] << 16) |
        ((unsigned int)b[3] << 24);
    *p = b + 4;
    memcpy(&f, &v, 4);
    return f;
}

/* ---------- Read model from memory ---------- */

static void read_bytes(const unsigned char** p, void* dst, size_t size, const unsigned char* end) {
    if (*p + size > end) {
        fprintf(stderr, "llm: unexpected EOF in model\n");
        exit(1);
    }
    memcpy(dst, *p, size);
    *p += size;
}

static void read_floats(const unsigned char** p, float* dst, size_t n, const unsigned char* end) {
    size_t i;
    for (i = 0; i < n; i++) {
        dst[i] = read_f32_le(p, end);
    }
}

static int read_bitnet_header(const unsigned char* data, size_t size, Config* config,
                              int* out_shared, int* out_freq_blocks, int* out_quant_type,
                              const unsigned char** out_payload) {
    const unsigned char* p = data;
    const unsigned char* end = data + size;
    unsigned int magic;
    unsigned int version;
    unsigned int quant_type;
    unsigned int flags;
    unsigned int freq_blocks;

    if (size < 12 * 4) return -1;
    magic = read_u32_le(&p, end);
    if (magic != MODEL_MAGIC_BNET) return -2;
    version = read_u32_le(&p, end);
    quant_type = read_u32_le(&p, end);
    flags = read_u32_le(&p, end);
    freq_blocks = read_u32_le(&p, end);

    config->dim = read_i32_le(&p, end);
    config->hidden_dim = read_i32_le(&p, end);
    config->n_layers = read_i32_le(&p, end);
    config->n_heads = read_i32_le(&p, end);
    config->n_kv_heads = read_i32_le(&p, end);
    config->vocab_size = read_i32_le(&p, end);
    config->seq_len = read_i32_le(&p, end);

    if (config->vocab_size < 0) config->vocab_size = -config->vocab_size;
    if (config->dim <= 0 || config->dim > 4096) return -3;
    if (config->hidden_dim <= 0 || config->hidden_dim > 16384) return -4;
    if (config->n_layers <= 0 || config->n_layers > 128) return -5;
    if (config->n_heads <= 0 || config->n_heads > 128) return -6;
    if (config->n_kv_heads <= 0 || config->n_kv_heads > config->n_heads) return -7;
    if (config->vocab_size <= 0 || config->vocab_size > 200000) return -8;
    if (config->seq_len <= 0 || config->seq_len > 8192) return -9;

    /* v2+: rope_theta float at offset 48 */
    if (version >= 2 && size >= 13 * 4) {
        float rt;
        unsigned int rt_bits = read_u32_le(&p, end);
        memcpy(&rt, &rt_bits, 4);
        config->rope_theta = rt;
    } else {
        config->rope_theta = 10000.0f;
    }

    /* v3: n_unique_layers and n_registers at offsets 52, 56 */
    config->n_unique_layers = config->n_layers; /* default: no sharing */
    config->n_registers = 0;
    if (version >= 3 && size >= 15 * 4) {
        config->n_unique_layers = read_i32_le(&p, end);
        config->n_registers = read_i32_le(&p, end);
        if (config->n_unique_layers <= 0 || config->n_unique_layers > config->n_layers)
            config->n_unique_layers = config->n_layers;
        if (config->n_registers < 0 || config->n_registers > 16)
            config->n_registers = 0;
    }

    if (out_shared) *out_shared = (flags & 1u) ? 1 : 0;
    if (out_freq_blocks) *out_freq_blocks = (int)freq_blocks;
    if (out_quant_type) *out_quant_type = (int)quant_type;
    if (out_payload) *out_payload = p;
    return 0;
}

static int read_checkpoint_from_memory(const unsigned char* data, size_t size, Config* config, TransformerWeights* weights) {
    const unsigned char* p = data;
    const unsigned char* end = data + size;
    int shared_weights;
    int freq_blocks = 1;
    int head_size;
    size_t embedding_size;
    size_t rms_size;
    size_t layer_size;

    memset(weights, 0, sizeof(*weights));
    weights->quantized = 0;

    if (read_config_from_memory(data, size, config, &shared_weights) != 0) {
        return -1;
    }
    if (detect_model_layout(size, config, shared_weights, &shared_weights, &freq_blocks, NULL) != 0) {
        return -14;
    }
    /* advance pointer past config */
    p = data + 7 * 4;

    /* config->vocab_size already absolute */
    head_size = config->dim / config->n_heads;

    embedding_size = (size_t)config->vocab_size * (size_t)config->dim;
    weights->token_embedding_table = (float*)malloc(embedding_size * sizeof(float));
    if (!weights->token_embedding_table) return -2;
    read_floats(&p, weights->token_embedding_table, embedding_size, end);

    rms_size = (size_t)config->n_layers * (size_t)config->dim;
    weights->rms_att_weight = (float*)malloc(rms_size * sizeof(float));
    if (!weights->rms_att_weight) return -3;
    read_floats(&p, weights->rms_att_weight, rms_size, end);

    layer_size = (size_t)config->dim * (size_t)config->n_heads * (size_t)head_size;
    weights->wq = (float*)malloc((size_t)config->n_layers * layer_size * sizeof(float));
    if (!weights->wq) return -4;
    read_floats(&p, weights->wq, (size_t)config->n_layers * layer_size, end);

    layer_size = (size_t)config->dim * (size_t)config->n_kv_heads * (size_t)head_size;
    weights->wk = (float*)malloc((size_t)config->n_layers * layer_size * sizeof(float));
    if (!weights->wk) return -5;
    read_floats(&p, weights->wk, (size_t)config->n_layers * layer_size, end);

    weights->wv = (float*)malloc((size_t)config->n_layers * layer_size * sizeof(float));
    if (!weights->wv) return -6;
    read_floats(&p, weights->wv, (size_t)config->n_layers * layer_size, end);

    layer_size = (size_t)config->n_heads * (size_t)head_size * (size_t)config->dim;
    weights->wo = (float*)malloc((size_t)config->n_layers * layer_size * sizeof(float));
    if (!weights->wo) return -7;
    read_floats(&p, weights->wo, (size_t)config->n_layers * layer_size, end);

    weights->rms_ffn_weight = (float*)malloc((size_t)config->n_layers * (size_t)config->dim * sizeof(float));
    if (!weights->rms_ffn_weight) return -8;
    read_floats(&p, weights->rms_ffn_weight, (size_t)config->n_layers * (size_t)config->dim, end);

    layer_size = (size_t)config->dim * (size_t)config->hidden_dim;
    weights->w1 = (float*)malloc((size_t)config->n_layers * layer_size * sizeof(float));
    if (!weights->w1) return -9;
    read_floats(&p, weights->w1, (size_t)config->n_layers * layer_size, end);

    weights->w2 = (float*)malloc((size_t)config->n_layers * layer_size * sizeof(float));
    if (!weights->w2) return -10;
    read_floats(&p, weights->w2, (size_t)config->n_layers * layer_size, end);

    weights->w3 = (float*)malloc((size_t)config->n_layers * layer_size * sizeof(float));
    if (!weights->w3) return -11;
    read_floats(&p, weights->w3, (size_t)config->n_layers * layer_size, end);

    weights->rms_final_weight = (float*)malloc((size_t)config->dim * sizeof(float));
    if (!weights->rms_final_weight) return -12;
    read_floats(&p, weights->rms_final_weight, (size_t)config->dim, end);

    /* Skip freq_cis blocks if present */
    if (freq_blocks > 0) {
        p += (size_t)freq_blocks * (size_t)config->seq_len * (size_t)head_size * sizeof(float);
    }

    if (!shared_weights) {
        weights->wcls = (float*)malloc((size_t)config->vocab_size * (size_t)config->dim * sizeof(float));
        if (!weights->wcls) return -13;
        read_floats(&p, weights->wcls, (size_t)config->vocab_size * (size_t)config->dim, end);
    } else {
        weights->wcls = weights->token_embedding_table;
    }
    return 0;
}

static int read_bitnet_from_memory(const unsigned char* data, size_t size, Config* config, TransformerWeights* weights) {
    const unsigned char* p = data;
    const unsigned char* end = data + size;
    int shared_weights = 0;
    int freq_blocks = 0;
    int quant_type = 0;
    int kv_dim;
    size_t bytes;
    size_t layers;
    size_t dim;
    size_t hidden;
    size_t vocab;

    memset(weights, 0, sizeof(*weights));
    weights->quantized = 1;

    if (read_bitnet_header(data, size, config, &shared_weights, &freq_blocks, &quant_type, &p) != 0) {
        return -30;
    }
    if (quant_type != 1) {
        return -31;
    }
    if (expected_bitnet_bytes(config, shared_weights, freq_blocks) > size) {
        return -32;
    }

    kv_dim = (config->dim * config->n_kv_heads) / config->n_heads;
    layers = (size_t)config->n_layers;
    dim = (size_t)config->dim;
    hidden = (size_t)config->hidden_dim;
    vocab = (size_t)config->vocab_size;

    /* token embedding */
    weights->q_token_s = (float*)malloc(vocab * sizeof(float));
    if (!weights->q_token_s) return -33;
    read_floats(&p, weights->q_token_s, vocab, end);
    bytes = qbytes_for((int)vocab, (int)dim);
    weights->q_token = (unsigned char*)malloc(bytes);
    if (!weights->q_token) return -34;
    read_bytes(&p, weights->q_token, bytes, end);

    /* rms_att */
    weights->rms_att_weight = (float*)malloc(layers * dim * sizeof(float));
    if (!weights->rms_att_weight) return -35;
    read_floats(&p, weights->rms_att_weight, layers * dim, end);

    /* wq */
    weights->q_wq_s = (float*)malloc(layers * dim * sizeof(float));
    if (!weights->q_wq_s) return -36;
    read_floats(&p, weights->q_wq_s, layers * dim, end);
    bytes = layers * qbytes_for((int)dim, (int)dim);
    weights->q_wq = (unsigned char*)malloc(bytes);
    if (!weights->q_wq) return -37;
    read_bytes(&p, weights->q_wq, bytes, end);

    /* wk */
    weights->q_wk_s = (float*)malloc(layers * (size_t)kv_dim * sizeof(float));
    if (!weights->q_wk_s) return -38;
    read_floats(&p, weights->q_wk_s, layers * (size_t)kv_dim, end);
    bytes = layers * qbytes_for(kv_dim, (int)dim);
    weights->q_wk = (unsigned char*)malloc(bytes);
    if (!weights->q_wk) return -39;
    read_bytes(&p, weights->q_wk, bytes, end);

    /* wv */
    weights->q_wv_s = (float*)malloc(layers * (size_t)kv_dim * sizeof(float));
    if (!weights->q_wv_s) return -40;
    read_floats(&p, weights->q_wv_s, layers * (size_t)kv_dim, end);
    bytes = layers * qbytes_for(kv_dim, (int)dim);
    weights->q_wv = (unsigned char*)malloc(bytes);
    if (!weights->q_wv) return -41;
    read_bytes(&p, weights->q_wv, bytes, end);

    /* wo */
    weights->q_wo_s = (float*)malloc(layers * dim * sizeof(float));
    if (!weights->q_wo_s) return -42;
    read_floats(&p, weights->q_wo_s, layers * dim, end);
    bytes = layers * qbytes_for((int)dim, (int)dim);
    weights->q_wo = (unsigned char*)malloc(bytes);
    if (!weights->q_wo) return -43;
    read_bytes(&p, weights->q_wo, bytes, end);

    /* rms_ffn */
    weights->rms_ffn_weight = (float*)malloc(layers * dim * sizeof(float));
    if (!weights->rms_ffn_weight) return -44;
    read_floats(&p, weights->rms_ffn_weight, layers * dim, end);

    /* w1 */
    weights->q_w1_s = (float*)malloc(layers * hidden * sizeof(float));
    if (!weights->q_w1_s) return -45;
    read_floats(&p, weights->q_w1_s, layers * hidden, end);
    bytes = layers * qbytes_for((int)hidden, (int)dim);
    weights->q_w1 = (unsigned char*)malloc(bytes);
    if (!weights->q_w1) return -46;
    read_bytes(&p, weights->q_w1, bytes, end);

    /* w2 */
    weights->q_w2_s = (float*)malloc(layers * dim * sizeof(float));
    if (!weights->q_w2_s) return -47;
    read_floats(&p, weights->q_w2_s, layers * dim, end);
    bytes = layers * qbytes_for((int)dim, (int)hidden);
    weights->q_w2 = (unsigned char*)malloc(bytes);
    if (!weights->q_w2) return -48;
    read_bytes(&p, weights->q_w2, bytes, end);

    /* w3 */
    weights->q_w3_s = (float*)malloc(layers * hidden * sizeof(float));
    if (!weights->q_w3_s) return -49;
    read_floats(&p, weights->q_w3_s, layers * hidden, end);
    bytes = layers * qbytes_for((int)hidden, (int)dim);
    weights->q_w3 = (unsigned char*)malloc(bytes);
    if (!weights->q_w3) return -50;
    read_bytes(&p, weights->q_w3, bytes, end);

    /* rms_final */
    weights->rms_final_weight = (float*)malloc(dim * sizeof(float));
    if (!weights->rms_final_weight) return -51;
    read_floats(&p, weights->rms_final_weight, dim, end);

    /* skip freq_cis blocks if present */
    if (freq_blocks > 0) {
        size_t head_size = (size_t)config->dim / (size_t)config->n_heads;
        size_t skip = (size_t)freq_blocks * (size_t)config->seq_len * head_size * sizeof(float);
        if (p + skip > end) return -52;
        p += skip;
    }

    if (!shared_weights) {
        weights->q_wcls_s = (float*)malloc(vocab * sizeof(float));
        if (!weights->q_wcls_s) return -53;
        read_floats(&p, weights->q_wcls_s, vocab, end);
        bytes = qbytes_for((int)vocab, (int)dim);
        weights->q_wcls = (unsigned char*)malloc(bytes);
        if (!weights->q_wcls) return -54;
        read_bytes(&p, weights->q_wcls, bytes, end);
    } else {
        weights->q_wcls = weights->q_token;
        weights->q_wcls_s = weights->q_token_s;
    }

    return 0;
}

static int build_transformer_from_memory(Transformer* t, const unsigned char* data, size_t size) {
    int rc = read_checkpoint_from_memory(data, size, &t->config, &t->weights);
    if (rc != 0) return rc;
    malloc_run_state(&t->state, &t->config);
    return 0;
}

static int build_transformer_bitnet_from_memory(Transformer* t, const unsigned char* data, size_t size) {
    int rc = read_bitnet_from_memory(data, size, &t->config, &t->weights);
    if (rc != 0) return rc;
    malloc_run_state(&t->state, &t->config);
    return 0;
}

static void free_transformer(Transformer* t) {
    free_run_state(&t->state);
    /* weights freed by OS exit; optional explicit frees omitted for brevity */
}

/* ---------- Tokenizer ---------- */

typedef struct {
    char *str;
    int id;
} TokenIndex;

typedef struct {
    char** vocab;
    float* vocab_scores;
    TokenIndex *sorted_vocab;
    int vocab_size;
    unsigned int max_token_length;
    unsigned char byte_pieces[512];
} Tokenizer;

static int compare_tokens(const void *a, const void *b) {
    return strcmp(((TokenIndex*)a)->str, ((TokenIndex*)b)->str);
}

static void build_tokenizer_from_memory(Tokenizer* t, const unsigned char* data, size_t size, int vocab_size) {
    const unsigned char* p = data;
    const unsigned char* end = data + size;
    int i, j;
    int len;
    unsigned char len_bytes[4];
    float score;

    t->vocab_size = vocab_size;
    t->vocab = (char**)malloc((size_t)vocab_size * sizeof(char*));
    t->vocab_scores = (float*)malloc((size_t)vocab_size * sizeof(float));
    t->sorted_vocab = NULL;

    for (i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }

    t->max_token_length = (unsigned int)read_i32_le(&p, end);

    for (i = 0; i < vocab_size; i++) {
        score = read_f32_le(&p, end);
        t->vocab_scores[i] = score;

        for (j = 0; j < 4; j++) {
            read_bytes(&p, &len_bytes[j], 1, end);
        }
        len = (len_bytes[3] << 24) | (len_bytes[2] << 16) | (len_bytes[1] << 8) | len_bytes[0];
        if (len <= 0 || len > (int)t->max_token_length) {
            fprintf(stderr, "llm: invalid token length %d\n", len);
            exit(1);
        }
        t->vocab[i] = (char*)malloc((size_t)len + 1);
        read_bytes(&p, t->vocab[i], (size_t)len, end);
        t->vocab[i][len] = '\0';
    }
}

static void free_tokenizer(Tokenizer* t) {
    int i;
    for (i = 0; i < t->vocab_size; i++) { free(t->vocab[i]); }
    free(t->vocab);
    free(t->vocab_scores);
    free(t->sorted_vocab);
}

static char* decode(Tokenizer* t, int prev_token, int token) {
    static char decode_buf[256];
    char* piece;
    unsigned char byte_val;
    const unsigned char* src;
    char* dst;
    piece = t->vocab[token];
    if (prev_token == 1 && piece[0] == ' ') { piece++; }
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        piece = (char*)t->byte_pieces + byte_val * 2;
        return piece;
    }
    /* Decode GPT-2 byte-level BPE: convert Ġ (0xC4A0) to space, etc. */
    src = (const unsigned char*)piece;
    dst = decode_buf;
    while (*src && (dst - decode_buf) < 254) {
        if (src[0] < 0x80) {
            *dst++ = (char)src[0];
            src++;
        } else if (src[0] == 0xC4 && src[1] == 0xA0) {
            *dst++ = ' ';
            src += 2;
        } else if (src[0] == 0xC4 && src[1] == 0x8A) {
            *dst++ = '\n';
            src += 2;
        } else if (src[0] >= 0xC0 && src[0] <= 0xDF) {
            src += (src[1] >= 0x80 && src[1] <= 0xBF) ? 2 : 1;
        } else if (src[0] == 0xE2 && src[1] == 0x96 && src[2] == 0x81) {
            *dst++ = ' '; /* SentencePiece U+2581 word separator */
            src += 3;
        } else if (src[0] >= 0xE0 && src[0] <= 0xEF) {
            src += 3;
        } else if (src[0] >= 0xF0) {
            src += 4;
        } else {
            src++;
        }
    }
    *dst = '\0';
    return decode_buf;
}

static void safe_append(char *piece, void (*cb)(const char*, void*), void* user) {
    unsigned char byte_val;
    if (piece == NULL) return;
    if (piece[0] == '\0') return;
    if (piece[1] == '\0') {
        byte_val = (unsigned char)piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) return;
    }
    if (cb) cb(piece, user);
}

/* ---------- BPE encode ---------- */

static int str_lookup(char *str, TokenIndex *sorted_vocab, int vocab_size) {
    TokenIndex tok;
    TokenIndex* res;
    tok.str = str;
    res = (TokenIndex*)bsearch(&tok, sorted_vocab, vocab_size, sizeof(TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}

static void encode(Tokenizer* t, char *text, int bos, int eos, int *tokens, int *n_tokens) {
    int text_len, i, j;
    int id;
    int str_len;
    float best_score;
    int best_id;
    int best_idx;
    char *str_buffer;
    const unsigned char* p;

    if (t->sorted_vocab == NULL) {
        t->sorted_vocab = (TokenIndex*)malloc((size_t)t->vocab_size * sizeof(TokenIndex));
        for (i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];
            t->sorted_vocab[i].id = i;
        }
        qsort(t->sorted_vocab, t->vocab_size, sizeof(TokenIndex), compare_tokens);
    }

    text_len = (int)strlen(text);
    str_buffer = (char*)malloc((size_t)text_len * 4 + 1);

    *n_tokens = 0;
    if (bos) tokens[(*n_tokens)++] = 1;

    str_len = 0;
    p = (const unsigned char*)text;
    for (i = 0; i < text_len; i++) {
        if ((p[i] & 0xC0) != 0x80) { str_len = 0; }
        str_buffer[str_len++] = (char)p[i];
        str_buffer[str_len] = '\0';

        if ((p[i] & 0xC0) == 0x80 && i+1 < text_len) continue;

        id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
        if (id != -1) {
            tokens[(*n_tokens)++] = id;
        } else {
            for (j = 0; j < str_len; j++) {
                tokens[(*n_tokens)++] = (unsigned char)str_buffer[j] + 3;
            }
        }
        str_len = 0;
    }

    while (1) {
        best_score = -1000000000;
        best_id = -1;
        best_idx = -1;
        for (i = 0; i < (*n_tokens - 1); i++) {
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i+1]]);
            id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }
        if (best_idx == -1) break;
        tokens[best_idx] = best_id;
        for (i = best_idx + 1; i < (*n_tokens - 1); i++) {
            tokens[i] = tokens[i+1];
        }
        (*n_tokens)--;
    }

    if (eos) tokens[(*n_tokens)++] = 2;
    free(str_buffer);
}

/* ---------- Sampler ---------- */

typedef struct { float prob; int index; } ProbIndex;

typedef struct {
    int vocab_size;
    ProbIndex* probindex;
    float temperature;
    float topp;
    int topk;
    float repeat_penalty;
    int repeat_window;
    uint64 rng_state;
} Sampler;

static int sample_argmax(float* probabilities, int n) {
    int i;
    int max_i = 0;
    float max_p = probabilities[0];
    for (i = 1; i < n; i++) {
        if (probabilities[i] > max_p) { max_p = probabilities[i]; max_i = i; }
    }
    return max_i;
}

static int sample_mult(float* probabilities, int n, float coin) {
    float cdf = 0.0f;
    int i;
    for (i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (coin < cdf) return i;
    }
    return n - 1;
}

static int compare_prob(const void* a, const void* b) {
    ProbIndex* a_ = (ProbIndex*)a;
    ProbIndex* b_ = (ProbIndex*)b;
    if (a_->prob > b_->prob) return -1;
    if (a_->prob < b_->prob) return 1;
    return 0;
}

static int sample_topk_topp(float* probabilities, int n, int topk, float topp, ProbIndex* probindex, float coin) {
    int i;
    int n0;
    float cumulative_prob;
    int last_idx;
    float r;
    float cdf;

    for (i = 0; i < n; i++) {
        probindex[i].index = i;
        probindex[i].prob = probabilities[i];
    }
    qsort(probindex, n, sizeof(ProbIndex), compare_prob);

    n0 = n;
    if (topk > 0 && topk < n) n0 = topk;

    if (topp <= 0.0f || topp >= 1.0f) {
        cumulative_prob = 0.0f;
        for (i = 0; i < n0; i++) cumulative_prob += probindex[i].prob;
        r = coin * cumulative_prob;
        cdf = 0.0f;
        for (i = 0; i < n0; i++) {
            cdf += probindex[i].prob;
            if (r < cdf) return probindex[i].index;
        }
        return probindex[n0 - 1].index;
    }

    cumulative_prob = 0.0f;
    last_idx = n0 - 1;
    for (i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) { last_idx = i; break; }
    }

    r = coin * cumulative_prob;
    cdf = 0.0f;
    for (i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf) return probindex[i].index;
    }
    return probindex[last_idx].index;
}

static void build_sampler(Sampler* sampler, int vocab_size, float temperature, float topp, int topk,
                          float repeat_penalty, int repeat_window, uint64 rng_seed) {
    sampler->vocab_size = vocab_size;
    sampler->temperature = temperature;
    sampler->topp = topp;
    sampler->topk = topk;
    sampler->repeat_penalty = repeat_penalty;
    sampler->repeat_window = repeat_window;
    sampler->rng_state = rng_seed;
    sampler->probindex = (ProbIndex*)malloc((size_t)vocab_size * sizeof(ProbIndex));
}

static void free_sampler(Sampler* sampler) {
    free(sampler->probindex);
}

static unsigned int random_u32(uint64 *state) {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (unsigned int)((*state * 0x2545F4914F6CDD1DULL) >> 32);
}

static float random_f32(uint64 *state) { return (random_u32(state) >> 8) / 16777216.0f; }

static void rmsnorm(float* o, float* x, float* weight, int size) {
    float ss = 0.0f;
    int j;
    for (j = 0; j < size; j++) { ss += x[j] * x[j]; }
    ss /= size;
    ss += REAL_EPSILON;
    ss = 1.0f / safe_sqrt(ss);
    for (j = 0; j < size; j++) { o[j] = weight[j] * (ss * x[j]); }
}

static void softmax(float* x, int size) {
    float sum = 0.0f;
    float max_val = x[0];
    int i;
    for (i = 1; i < size; i++) if (x[i] > max_val) max_val = x[i];
    for (i = 0; i < size; i++) { x[i] = safe_exp(x[i] - max_val); sum += x[i]; }
    for (i = 0; i < size; i++) { x[i] /= sum; }
}

static void matmul(float* xout, float* x, float* w, int n, int d) {
    int i, j;
    float val;
    size_t offset;
    for (i = 0; i < d; i++) {
        val = 0.0f;
        for (j = 0; j < n; j++) {
            offset = (size_t)i * (size_t)n + (size_t)j;
            val += w[offset] * x[j];
        }
        xout[i] = val;
    }
}

/* ---------- BitNet helpers (ternary, packed 2-bit) ---------- */

static size_t qbytes_for(int out, int in) {
    size_t total = (size_t)out * (size_t)in;
    return (total + 3) / 4; /* 4 weights per byte */
}

static int qvalue_at(const unsigned char* q, size_t idx) {
    static const int lut[4] = { 0, 1, -1, 0 };
    unsigned char byte = q[idx >> 2];
    int shift = (int)((idx & 3) * 2);
    return lut[(byte >> shift) & 3];
}

static void matmul_q(float* xout, float* x, const unsigned char* q, const float* scales, int n, int d) {
    int i, j;
    float val;
    size_t row_base;
    for (i = 0; i < d; i++) {
        val = 0.0f;
        row_base = (size_t)i * (size_t)n;
        for (j = 0; j < n; j++) {
            val += (float)qvalue_at(q, row_base + (size_t)j) * x[j];
        }
        xout[i] = val * scales[i];
    }
}

static void q_embedding(float* x, const unsigned char* q, const float* scales, int vocab, int dim, int token) {
    size_t row_base;
    int j;
    float scale;
    if (token < 0 || token >= vocab) {
        memset(x, 0, (size_t)dim * sizeof(*x));
        return;
    }
    row_base = (size_t)token * (size_t)dim;
    scale = scales[token];
    for (j = 0; j < dim; j++) {
        x[j] = (float)qvalue_at(q, row_base + (size_t)j) * scale;
    }
}

/* ---------- Q4 helpers (4-bit, 2 values per byte) ---------- */

#define Q4_GROUP_SIZE 32

/* 4-bit: 2 values per byte, low nibble first, unsigned [0-15] -> signed [-8,+7] */
static int qvalue_at_q4(const unsigned char* q, size_t idx) {
    unsigned char byte = q[idx >> 1];
    int nibble = (idx & 1) ? (byte >> 4) : (byte & 0xF);
    return nibble - 8;
}

static size_t q4bytes_for(int rows, int cols) {
    return ((size_t)rows * (size_t)cols + 1) / 2;
}

/* Per-row Q4 matmul (for token embedding / classifier) */
static void matmul_q4(float* xout, float* x, const unsigned char* q,
                      const float* row_scales, int n, int d) {
    int i, j;
    float val;
    size_t row_base;
    for (i = 0; i < d; i++) {
        val = 0.0f;
        row_base = (size_t)i * (size_t)n;
        for (j = 0; j < n; j++) {
            val += (float)qvalue_at_q4(q, row_base + (size_t)j) * x[j];
        }
        xout[i] = val * row_scales[i];
    }
}

/* ---------- Q8 helpers (8-bit signed int, per-row scale) ---------- */

/* Per-row Q8 embedding: x[j] = (float)q[token*dim+j] * scale[token] */
static void q_embedding_q8(float* x, const signed char* q, const float* scales,
                           int vocab, int dim, int token) {
    int j;
    size_t row_base;
    float scale;
    if (token < 0 || token >= vocab) {
        for (j = 0; j < dim; j++) x[j] = 0.0f;
        return;
    }
    row_base = (size_t)token * (size_t)dim;
    scale = scales[token];
    for (j = 0; j < dim; j++) {
        x[j] = (float)q[row_base + (size_t)j] * scale;
    }
}

/* Per-row Q8 matmul: out[i] = scale[i] * sum(q[i*n+j] * x[j]) */
static void matmul_q8(float* xout, float* x, const signed char* q,
                      const float* row_scales, int n, int d) {
    int i, j;
    float val;
    size_t row_base;
    for (i = 0; i < d; i++) {
        val = 0.0f;
        row_base = (size_t)i * (size_t)n;
        for (j = 0; j < n; j++) {
            val += (float)q[row_base + (size_t)j] * x[j];
        }
        xout[i] = val * row_scales[i];
    }
}

/* Per-group Q4 matmul (for layer weights, group_size=32) */
static void matmul_q4g(float* xout, float* x,
                       const float* group_scales, const unsigned char* q,
                       int n, int d) {
    int groups_per_row = n / Q4_GROUP_SIZE;
    int i, g, j;
    float val, gval, gs;
    size_t row_base;
    int base;
    for (i = 0; i < d; i++) {
        val = 0.0f;
        row_base = (size_t)i * (size_t)n;
        for (g = 0; g < groups_per_row; g++) {
            gs = group_scales[i * groups_per_row + g];
            gval = 0.0f;
            base = g * Q4_GROUP_SIZE;
            for (j = 0; j < Q4_GROUP_SIZE; j++) {
                gval += (float)qvalue_at_q4(q, row_base + (size_t)(base + j)) * x[base + j];
            }
            val += gval * gs;
        }
        xout[i] = val;
    }
}

/* Per-row Q4 embedding lookup */
static void q_embedding_q4(float* x, const unsigned char* q, const float* scales,
                           int vocab, int dim, int token) {
    size_t row_base;
    int j;
    float scale;
    if (token < 0 || token >= vocab) {
        memset(x, 0, (size_t)dim * sizeof(*x));
        return;
    }
    row_base = (size_t)token * (size_t)dim;
    scale = scales[token];
    for (j = 0; j < dim; j++) {
        x[j] = (float)qvalue_at_q4(q, row_base + (size_t)j) * scale;
    }
}

#ifndef LLM_STREAMING
static float* forward(Transformer* transformer, int token, int pos) {
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;
    float* content_row;
    uint64 l;
    int loff;
    int h;
    int i, j, t;
    float val, freq, fcr, fci, a;
    float* vv;
    float* q;
    float* att;
    float* xb;
    float score;
    long matmul_size;
    long matmul_size_kv;
    float v0, v1;

    if (w->quantized) {
        q_embedding(x, w->q_token, w->q_token_s, p->vocab_size, dim, token);
    } else {
        content_row = w->token_embedding_table + token * dim;
        memcpy(x, content_row, (size_t)dim * sizeof(*x));
    }

    for (l = 0; l < (uint64)p->n_layers; l++) {
        rmsnorm(s->xb, x, w->rms_att_weight + l * dim, dim);
        loff = (int)(l * p->seq_len * kv_dim);
        s->k = s->key_cache + loff + pos * kv_dim;
        s->v = s->value_cache + loff + pos * kv_dim;

        if (w->quantized) {
            size_t qbytes_dim = qbytes_for(dim, dim);
            size_t qbytes_kv = qbytes_for(kv_dim, dim);
            const unsigned char* wq_q = w->q_wq + (size_t)l * qbytes_dim;
            const unsigned char* wk_q = w->q_wk + (size_t)l * qbytes_kv;
            const unsigned char* wv_q = w->q_wv + (size_t)l * qbytes_kv;
            const float* wq_s = w->q_wq_s + (size_t)l * (size_t)dim;
            const float* wk_s = w->q_wk_s + (size_t)l * (size_t)kv_dim;
            const float* wv_s = w->q_wv_s + (size_t)l * (size_t)kv_dim;
            matmul_q(s->q, s->xb, wq_q, wq_s, dim, dim);
            matmul_q(s->k, s->xb, wk_q, wk_s, dim, kv_dim);
            matmul_q(s->v, s->xb, wv_q, wv_s, dim, kv_dim);
        } else {
            matmul_size = (long)l * dim * dim;
            matmul_size_kv = (long)l * dim * kv_dim;
            matmul(s->q, s->xb, w->wq + matmul_size, dim, dim);
            matmul(s->k, s->xb, w->wk + matmul_size_kv, dim, kv_dim);
            matmul(s->v, s->xb, w->wv + matmul_size_kv, dim, kv_dim);
        }

    /* RoPE: apply per head using head_size in the frequency exponent */
    for (h = 0; h < p->n_heads; h++) {
        float* qh = s->q + h * head_size;
        for (i = 0; i < head_size; i += 2) {
            freq = 1.0f / powf(p->rope_theta, (float)i / (float)head_size);
            fcr = cosf((float)pos * freq);
            fci = sinf((float)pos * freq);
            v0 = qh[i];
            v1 = qh[i + 1];
            qh[i]     = v0 * fcr - v1 * fci;
            qh[i + 1] = v0 * fci + v1 * fcr;
        }
    }

    for (h = 0; h < p->n_kv_heads; h++) {
        float* kh = s->k + h * head_size;
        for (i = 0; i < head_size; i += 2) {
            freq = 1.0f / powf(p->rope_theta, (float)i / (float)head_size);
            fcr = cosf((float)pos * freq);
            fci = sinf((float)pos * freq);
            v0 = kh[i];
            v1 = kh[i + 1];
            kh[i]     = v0 * fcr - v1 * fci;
            kh[i + 1] = v0 * fci + v1 * fcr;
        }
    }

        for (h = 0; h < p->n_heads; h++) {
            q = s->q + h * head_size;
            att = s->att + h * p->seq_len;

            for (t = 0; t <= pos; t++) {
                float* k = s->key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                score = 0.0f;
                for (i = 0; i < head_size; i++) { score += q[i] * k[i]; }
                score /= safe_sqrt((float)head_size);
                att[t] = score;
            }

            softmax(att, pos + 1);

            vv = s->xb + h * head_size;
            for (i = 0; i < head_size; i++) vv[i] = 0.0f;
            for (t = 0; t <= pos; t++) {
                float* v = s->value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                a = att[t];
                for (i = 0; i < head_size; i++) vv[i] += a * v[i];
            }
        }

        if (w->quantized) {
            size_t qbytes_dim = qbytes_for(dim, dim);
            const unsigned char* wo_q = w->q_wo + (size_t)l * qbytes_dim;
            const float* wo_s = w->q_wo_s + (size_t)l * (size_t)dim;
            matmul_q(s->xb2, s->xb, wo_q, wo_s, dim, dim);
        } else {
            matmul(s->xb2, s->xb, w->wo + (long)l * dim * dim, dim, dim);
        }
        for (i = 0; i < dim; i++) x[i] += s->xb2[i];

        rmsnorm(s->xb, x, w->rms_ffn_weight + l * dim, dim);
        if (w->quantized) {
            size_t qbytes_w1 = qbytes_for(hidden_dim, dim);
            const unsigned char* w1_q = w->q_w1 + (size_t)l * qbytes_w1;
            const unsigned char* w3_q = w->q_w3 + (size_t)l * qbytes_w1;
            const float* w1_s = w->q_w1_s + (size_t)l * (size_t)hidden_dim;
            const float* w3_s = w->q_w3_s + (size_t)l * (size_t)hidden_dim;
            matmul_q(s->hb, s->xb, w1_q, w1_s, dim, hidden_dim);
            matmul_q(s->hb2, s->xb, w3_q, w3_s, dim, hidden_dim);
        } else {
            matmul(s->hb, s->xb, w->w1 + (long)l * dim * hidden_dim, dim, hidden_dim);
            matmul(s->hb2, s->xb, w->w3 + (long)l * dim * hidden_dim, dim, hidden_dim);
        }
        for (i = 0; i < hidden_dim; i++) {
            val = s->hb[i];
            val = val * (1.0f / (1.0f + expf(-val)));
            val = val * s->hb2[i];
            s->hb[i] = val;
        }
        if (w->quantized) {
            size_t qbytes_w2 = qbytes_for(dim, hidden_dim);
            const unsigned char* w2_q = w->q_w2 + (size_t)l * qbytes_w2;
            const float* w2_s = w->q_w2_s + (size_t)l * (size_t)dim;
            matmul_q(s->xb, s->hb, w2_q, w2_s, hidden_dim, dim);
        } else {
            matmul(s->xb, s->hb, w->w2 + (long)l * dim * hidden_dim, hidden_dim, dim);
        }
        for (i = 0; i < dim; i++) x[i] += s->xb[i];
    }

    rmsnorm(x, x, w->rms_final_weight, dim);
    if (w->quantized) {
        matmul_q(s->logits, x, w->q_wcls, w->q_wcls_s, dim, p->vocab_size);
    } else {
        matmul(s->logits, x, w->wcls, dim, p->vocab_size);
    }
    return s->logits;
}
#endif /* !LLM_STREAMING */

static void apply_repetition_penalty(float* logits, int vocab_size, const int* recent, int recent_count, float penalty) {
    int i;
    int t;
    if (penalty <= 1.0f) return;
    for (i = 0; i < recent_count; i++) {
        t = recent[i];
        if (t < 0 || t >= vocab_size) continue;
        if (logits[t] < 0.0f) logits[t] *= penalty;
        else logits[t] /= penalty;
    }
}

static int sample(Sampler* sampler, float* logits, const int* recent, int recent_count) {
    int next;
    int q;
    float coin;
    if (sampler->temperature == 0.0f) {
        next = sample_argmax(logits, sampler->vocab_size);
    } else {
        apply_repetition_penalty(logits, sampler->vocab_size, recent, recent_count, sampler->repeat_penalty);
        for (q = 0; q < sampler->vocab_size; q++) { logits[q] /= sampler->temperature; }
        softmax(logits, sampler->vocab_size);
        coin = random_f32(&sampler->rng_state);
        next = sample_topk_topp(logits, sampler->vocab_size, sampler->topk, sampler->topp, sampler->probindex, coin);
    }
    return next;
}

/* ---------- Public API ---------- */

typedef void (*llm_stream_fn)(const char* piece, void* user);

typedef struct {
    int tokens;
    float seconds;
    float tok_per_s;
    size_t mem_current;
    size_t mem_peak;
} llm_stats_t;

#ifdef _EE
#ifndef T0_COUNT
#define T0_COUNT  (*(volatile unsigned int *)0x10000000)
#endif
#ifndef T0_MODE
#define T0_MODE   (*(volatile unsigned int *)0x10000010)
#endif
#ifndef DGET_T0_COUNT
#define DGET_T0_COUNT() (*T0_COUNT)
#endif
#define TIMER_FREQ 576000
#endif

static long llm_time_ms(void) {
#ifdef _EE
    return (long)((float)DGET_T0_COUNT() * 1000.0f / (float)TIMER_FREQ);
#else
    return (long)((clock() * 1000) / CLOCKS_PER_SEC);
#endif
}

#ifndef LLM_STREAMING
int llm_generate_from_buffers(const unsigned char* model_data, size_t model_size,
                              const unsigned char* tok_data, size_t tok_size,
                              const char* prompt, int steps,
                              float temperature, float topp,
                              llm_stream_fn cb, void* user, llm_stats_t* stats) {
    Transformer transformer;
    Tokenizer tokenizer;
    Sampler sampler;
    int* prompt_tokens;
    int num_prompt_tokens;
    int next;
    int token;
    int pos;
    float* logits;
    long start_ms;
    long end_ms;
    size_t prompt_cap;
    int shared_weights = 0;
    int freq_blocks = 1;
    Config cfg;
    size_t expected_bytes;
    int rc;
    unsigned int magic;
    int quant_type;
    float temp;
    float tp;
    int topk;
    float repeat_penalty;
    int repeat_window;
    uint64 seed;
    int* recent_tokens;
    int recent_count;

    (void)tok_size;

    llm_mem_current = 0;
    llm_mem_peak = 0;

    memset(&g_llm_err, 0, sizeof(g_llm_err));
    g_llm_err.model_size = model_size;

    memset(&cfg, 0, sizeof(cfg));
    magic = 0;
    if (model_size >= 4) {
        magic = (unsigned int)model_data[0] |
                ((unsigned int)model_data[1] << 8) |
                ((unsigned int)model_data[2] << 16) |
                ((unsigned int)model_data[3] << 24);
    }
    printf("LLM: magic=0x%08X size=%lu\n", magic, (unsigned long)model_size);
    if (magic == MODEL_MAGIC_BNET) {
        rc = read_bitnet_header(model_data, model_size, &cfg, &shared_weights, &freq_blocks, &quant_type, NULL);
        g_llm_err.cfg = cfg;
        g_llm_err.shared_weights = shared_weights;
        g_llm_err.freq_blocks = freq_blocks;
        if (rc != 0) {
            g_llm_err.error_code = rc;
            return rc;
        }
        expected_bytes = expected_bitnet_bytes(&cfg, shared_weights, freq_blocks);
        printf("LLM: BNET dim=%d hid=%d layers=%d heads=%d kv=%d vocab=%d seq=%d shared=%d fb=%d qt=%d\n",
               cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads,
               cfg.vocab_size, cfg.seq_len, shared_weights, freq_blocks, quant_type);
        printf("LLM: BNET expected=%lu bytes\n", (unsigned long)expected_bytes);
        g_llm_err.expected_bytes = expected_bytes;
        if (expected_bytes > model_size || quant_type != 1) {
            g_llm_err.error_code = -11;
            return -11;
        }
        printf("LLM: build_transformer_bitnet...\n");
        rc = build_transformer_bitnet_from_memory(&transformer, model_data, model_size);
        if (rc != 0) {
            g_llm_err.error_code = -12;
            return -12;
        }
        printf("LLM: build_transformer_bitnet ok\n");
    } else {
        rc = read_config_from_memory(model_data, model_size, &cfg, &shared_weights);
        g_llm_err.cfg = cfg;
        g_llm_err.shared_weights = shared_weights;
        if (rc != 0) {
            g_llm_err.error_code = rc;
            return rc;
        }
        rc = detect_model_layout(model_size, &cfg, shared_weights, &shared_weights, &freq_blocks, &expected_bytes);
        printf("LLM: FP32 dim=%d hid=%d layers=%d heads=%d kv=%d vocab=%d seq=%d shared=%d fb=%d\n",
               cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads,
               cfg.vocab_size, cfg.seq_len, shared_weights, freq_blocks);
        printf("LLM: FP32 expected=%lu bytes\n", (unsigned long)expected_bytes);
        g_llm_err.shared_weights = shared_weights;
        g_llm_err.freq_blocks = freq_blocks;
        g_llm_err.expected_bytes = expected_bytes;
        if (rc != 0 || expected_bytes > model_size) {
            g_llm_err.error_code = -11;
            return -11;
        }

        printf("LLM: build_transformer...\n");
        rc = build_transformer_from_memory(&transformer, model_data, model_size);
        if (rc != 0) {
            g_llm_err.error_code = -12;
            return -12;
        }
        printf("LLM: build_transformer ok\n");
    }
    if (!prompt) prompt = "";
    prompt_cap = strlen(prompt) + 3;
    build_tokenizer_from_memory(&tokenizer, tok_data, tok_size, transformer.config.vocab_size);
    printf("LLM: tokenizer built (vocab=%d)\n", transformer.config.vocab_size);

    temp = temperature;
    tp = topp;
    topk = 40;
    repeat_penalty = 1.1f;
    repeat_window = 64;

#ifdef _EE
    seed = (uint64)DGET_T0_COUNT();
#else
    seed = (uint64)clock();
#endif
    seed ^= (uint64)model_size << 1;
    seed ^= (uint64)tok_size << 17;
    seed ^= (uint64)prompt_cap * 0x9E3779B97F4A7C15ULL;
    build_sampler(&sampler, transformer.config.vocab_size, temp, tp, topk, repeat_penalty, repeat_window, seed);
    prompt_tokens = (int*)malloc(prompt_cap * sizeof(int));
    num_prompt_tokens = 0;
    encode(&tokenizer, (char*)prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
    if (num_prompt_tokens < 1) {
        return -1;
    }

    recent_tokens = NULL;
    recent_count = 0;
    if (sampler.repeat_window > 0) {
        recent_tokens = (int*)malloc((size_t)sampler.repeat_window * sizeof(int));
        if (recent_tokens) {
            int i;
            for (i = 0; i < num_prompt_tokens; i++) {
                if (recent_count < sampler.repeat_window) {
                    recent_tokens[recent_count++] = prompt_tokens[i];
                } else {
                    memmove(recent_tokens, recent_tokens + 1, (size_t)(sampler.repeat_window - 1) * sizeof(int));
                    recent_tokens[sampler.repeat_window - 1] = prompt_tokens[i];
                }
            }
        }
    }

    token = prompt_tokens[0];
    pos = 0;
    start_ms = 0;

    while (pos < steps) {
        logits = forward(&transformer, token, pos);
        if (pos < num_prompt_tokens - 1) {
            next = prompt_tokens[pos + 1];
        } else {
            next = sample(&sampler, logits, recent_tokens, recent_count);
        }
        pos++;
        /* stop on EOS or unexpected BOS */
        if (next == 2 || next == 1) { break; }
        safe_append(decode(&tokenizer, token, next), cb, user);
        token = next;
        if (recent_tokens && sampler.repeat_window > 0) {
            if (recent_count < sampler.repeat_window) {
                recent_tokens[recent_count++] = token;
            } else {
                memmove(recent_tokens, recent_tokens + 1, (size_t)(sampler.repeat_window - 1) * sizeof(int));
                recent_tokens[sampler.repeat_window - 1] = token;
            }
        }
        if (start_ms == 0) start_ms = llm_time_ms();
    }

    end_ms = llm_time_ms();

    if (recent_tokens) free(recent_tokens);

    if (stats) {
        stats->tokens = pos > 1 ? (pos - 1) : 0;
        stats->seconds = (float)(end_ms - start_ms) / 1000.0f;
        if (stats->seconds > 0.0f) {
            stats->tok_per_s = (float)stats->tokens / stats->seconds;
        } else {
            stats->tok_per_s = 0.0f;
        }
        stats->mem_current = llm_mem_current;
        stats->mem_peak = llm_mem_peak;
    }

    free(prompt_tokens);
    free_sampler(&sampler);
    free_tokenizer(&tokenizer);
    free_transformer(&transformer);
    return 0;
}
#endif /* !LLM_STREAMING */

/* ================================================================
 *  Streaming inference: weights read from CD one matrix at a time
 * ================================================================ */
#ifdef LLM_STREAMING

#define LLM_STREAM_SEQ_LEN 256

typedef int (*llm_cd_read_fn)(void* dst, size_t offset, size_t size, void* user);

typedef struct {
    unsigned char* weight_buf;
    size_t weight_buf_size;
    float* scale_buf;           /* group scales buffer (Q4 only) */
    size_t scale_buf_size;
    llm_cd_read_fn read_fn;
    void* read_user;
    int quant_type;             /* 1=ternary, 4=Q4 */
    size_t off_wq_packed, off_wk_packed, off_wv_packed, off_wo_packed;
    size_t off_w1_packed, off_w2_packed, off_w3_packed;
    size_t layer_wq_packed, layer_wk_packed, layer_wv_packed, layer_wo_packed;
    size_t layer_w1_packed, layer_w2_packed, layer_w3_packed;
    /* Q4 group scale offsets (only used when quant_type==4) */
    size_t off_wq_scales, off_wk_scales, off_wv_scales, off_wo_scales;
    size_t off_w1_scales, off_w2_scales, off_w3_scales;
    size_t layer_wq_scales, layer_wk_scales, layer_wv_scales, layer_wo_scales;
    size_t layer_w1_scales, layer_w2_scales, layer_w3_scales;
} StreamCtx;

static int stream_read(StreamCtx* ctx, size_t offset, size_t size) {
    return ctx->read_fn(ctx->weight_buf, offset, size, ctx->read_user);
}

static int build_transformer_streaming(Transformer* t, StreamCtx* stream,
                                       const unsigned char* header_data, size_t header_size) {
    Config* p = &t->config;
    TransformerWeights* w = &t->weights;
    int shared_weights = 0;
    int freq_blocks = 0;
    int quant_type = 0;
    const unsigned char* payload;
    int rc;
    int kv_dim;
    size_t layers, dim, hidden, vocab;
    size_t bytes;
    size_t cursor;
    size_t max_packed;
    size_t max_scales;
    int seq_clamp;

    memset(w, 0, sizeof(*w));
    w->quantized = 1;

    rc = read_bitnet_header(header_data, header_size, p, &shared_weights, &freq_blocks, &quant_type, &payload);
    if (rc != 0) return rc;
    if (quant_type != 1 && quant_type != 4) return -31;

    stream->quant_type = quant_type;

    /* Clamp seq_len for KV cache affordability */
    seq_clamp = (quant_type == 4) ? 128 : LLM_STREAM_SEQ_LEN;
    if (p->seq_len > seq_clamp) {
        printf("LLM: clamping seq_len %d -> %d\n", p->seq_len, seq_clamp);
        p->seq_len = seq_clamp;
    }

    kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    layers = (size_t)p->n_layers;
    dim = (size_t)p->dim;
    hidden = (size_t)p->hidden_dim;
    vocab = (size_t)p->vocab_size;
    cursor = (size_t)(payload - header_data);

    {
        unsigned int rt_hex;
        memcpy(&rt_hex, &p->rope_theta, 4);
        printf("LLM: streaming build dim=%d hid=%d layers=%d vocab=%d seq=%d qt=%d rope=0x%08X\n",
               p->dim, p->hidden_dim, p->n_layers, (int)vocab, p->seq_len, quant_type, rt_hex);
    }

    if (quant_type == 4) {
        /* ===== Q4 streaming build ===== */
        size_t groups_per_dim = dim / Q4_GROUP_SIZE;
        size_t groups_per_hidden = hidden / Q4_GROUP_SIZE;

        /* --- Token embedding: per-row Q4, keep permanently --- */
        w->q_token_s = (float*)malloc(vocab * sizeof(float));
        if (!w->q_token_s) return -33;
        if (stream->read_fn(w->q_token_s, cursor, vocab * sizeof(float), stream->read_user) != 0) return -60;
        cursor += vocab * sizeof(float);

        bytes = q4bytes_for((int)vocab, (int)dim);
        w->q_token = (unsigned char*)malloc(bytes);
        if (!w->q_token) return -34;
        if (stream->read_fn(w->q_token, cursor, bytes, stream->read_user) != 0) return -61;
        cursor += bytes;

        /* Shared classifier */
        w->q_wcls = w->q_token;
        w->q_wcls_s = w->q_token_s;

        /* --- rms_att_weight: keep permanently --- */
        w->rms_att_weight = (float*)malloc(layers * dim * sizeof(float));
        if (!w->rms_att_weight) return -35;
        if (stream->read_fn(w->rms_att_weight, cursor, layers * dim * sizeof(float), stream->read_user) != 0) return -62;
        cursor += layers * dim * sizeof(float);

        /* --- wq: group scales + packed, both streamed --- */
        stream->layer_wq_scales = dim * groups_per_dim * sizeof(float);
        stream->off_wq_scales = cursor;
        cursor += layers * stream->layer_wq_scales;

        stream->layer_wq_packed = q4bytes_for((int)dim, (int)dim);
        stream->off_wq_packed = cursor;
        cursor += layers * stream->layer_wq_packed;
        w->q_wq = NULL;
        w->q_wq_s = NULL;

        /* --- wk: group scales + packed, both streamed --- */
        stream->layer_wk_scales = (size_t)kv_dim * groups_per_dim * sizeof(float);
        stream->off_wk_scales = cursor;
        cursor += layers * stream->layer_wk_scales;

        stream->layer_wk_packed = q4bytes_for(kv_dim, (int)dim);
        stream->off_wk_packed = cursor;
        cursor += layers * stream->layer_wk_packed;
        w->q_wk = NULL;
        w->q_wk_s = NULL;

        /* --- wv: group scales + packed, both streamed --- */
        stream->layer_wv_scales = (size_t)kv_dim * groups_per_dim * sizeof(float);
        stream->off_wv_scales = cursor;
        cursor += layers * stream->layer_wv_scales;

        stream->layer_wv_packed = q4bytes_for(kv_dim, (int)dim);
        stream->off_wv_packed = cursor;
        cursor += layers * stream->layer_wv_packed;
        w->q_wv = NULL;
        w->q_wv_s = NULL;

        /* --- wo: group scales + packed, both streamed --- */
        stream->layer_wo_scales = dim * groups_per_dim * sizeof(float);
        stream->off_wo_scales = cursor;
        cursor += layers * stream->layer_wo_scales;

        stream->layer_wo_packed = q4bytes_for((int)dim, (int)dim);
        stream->off_wo_packed = cursor;
        cursor += layers * stream->layer_wo_packed;
        w->q_wo = NULL;
        w->q_wo_s = NULL;

        /* --- rms_ffn_weight: keep permanently --- */
        w->rms_ffn_weight = (float*)malloc(layers * dim * sizeof(float));
        if (!w->rms_ffn_weight) return -44;
        if (stream->read_fn(w->rms_ffn_weight, cursor, layers * dim * sizeof(float), stream->read_user) != 0) return -67;
        cursor += layers * dim * sizeof(float);

        /* --- w1: group scales + packed, both streamed --- */
        stream->layer_w1_scales = hidden * groups_per_dim * sizeof(float);
        stream->off_w1_scales = cursor;
        cursor += layers * stream->layer_w1_scales;

        stream->layer_w1_packed = q4bytes_for((int)hidden, (int)dim);
        stream->off_w1_packed = cursor;
        cursor += layers * stream->layer_w1_packed;
        w->q_w1 = NULL;
        w->q_w1_s = NULL;

        /* --- w2: group scales + packed, both streamed --- */
        stream->layer_w2_scales = dim * groups_per_hidden * sizeof(float);
        stream->off_w2_scales = cursor;
        cursor += layers * stream->layer_w2_scales;

        stream->layer_w2_packed = q4bytes_for((int)dim, (int)hidden);
        stream->off_w2_packed = cursor;
        cursor += layers * stream->layer_w2_packed;
        w->q_w2 = NULL;
        w->q_w2_s = NULL;

        /* --- w3: group scales + packed, both streamed --- */
        stream->layer_w3_scales = hidden * groups_per_dim * sizeof(float);
        stream->off_w3_scales = cursor;
        cursor += layers * stream->layer_w3_scales;

        stream->layer_w3_packed = q4bytes_for((int)hidden, (int)dim);
        stream->off_w3_packed = cursor;
        cursor += layers * stream->layer_w3_packed;
        w->q_w3 = NULL;
        w->q_w3_s = NULL;

        /* --- rms_final_weight: keep permanently --- */
        w->rms_final_weight = (float*)malloc(dim * sizeof(float));
        if (!w->rms_final_weight) return -51;
        if (stream->read_fn(w->rms_final_weight, cursor, dim * sizeof(float), stream->read_user) != 0) return -71;
        cursor += dim * sizeof(float);

        /* --- Allocate streaming buffers --- */
        max_packed = stream->layer_wq_packed;
        if (stream->layer_wk_packed > max_packed) max_packed = stream->layer_wk_packed;
        if (stream->layer_wv_packed > max_packed) max_packed = stream->layer_wv_packed;
        if (stream->layer_wo_packed > max_packed) max_packed = stream->layer_wo_packed;
        if (stream->layer_w1_packed > max_packed) max_packed = stream->layer_w1_packed;
        if (stream->layer_w2_packed > max_packed) max_packed = stream->layer_w2_packed;
        if (stream->layer_w3_packed > max_packed) max_packed = stream->layer_w3_packed;

        stream->weight_buf = (unsigned char*)malloc(max_packed);
        if (!stream->weight_buf) return -72;
        stream->weight_buf_size = max_packed;

        max_scales = stream->layer_wq_scales;
        if (stream->layer_wk_scales > max_scales) max_scales = stream->layer_wk_scales;
        if (stream->layer_wv_scales > max_scales) max_scales = stream->layer_wv_scales;
        if (stream->layer_wo_scales > max_scales) max_scales = stream->layer_wo_scales;
        if (stream->layer_w1_scales > max_scales) max_scales = stream->layer_w1_scales;
        if (stream->layer_w2_scales > max_scales) max_scales = stream->layer_w2_scales;
        if (stream->layer_w3_scales > max_scales) max_scales = stream->layer_w3_scales;

        stream->scale_buf = (float*)malloc(max_scales);
        if (!stream->scale_buf) return -73;
        stream->scale_buf_size = max_scales;

        printf("LLM: Q4 streaming packed_buf=%lu scale_buf=%lu bump=%lu\n",
               (unsigned long)max_packed, (unsigned long)max_scales,
               (unsigned long)llm_bump_offset);
    } else {
        /* ===== Ternary (quant_type==1) streaming build ===== */

        /* --- Token embedding: keep permanently --- */
        w->q_token_s = (float*)malloc(vocab * sizeof(float));
        if (!w->q_token_s) return -33;
        if (stream->read_fn(w->q_token_s, cursor, vocab * sizeof(float), stream->read_user) != 0) return -60;
        cursor += vocab * sizeof(float);

        bytes = qbytes_for((int)vocab, (int)dim);
        w->q_token = (unsigned char*)malloc(bytes);
        if (!w->q_token) return -34;
        if (stream->read_fn(w->q_token, cursor, bytes, stream->read_user) != 0) return -61;
        cursor += bytes;

        w->q_wcls = w->q_token;
        w->q_wcls_s = w->q_token_s;

        /* --- rms_att_weight: keep permanently --- */
        w->rms_att_weight = (float*)malloc(layers * dim * sizeof(float));
        if (!w->rms_att_weight) return -35;
        if (stream->read_fn(w->rms_att_weight, cursor, layers * dim * sizeof(float), stream->read_user) != 0) return -62;
        cursor += layers * dim * sizeof(float);

        /* --- wq: keep scales, record offset for packed --- */
        w->q_wq_s = (float*)malloc(layers * dim * sizeof(float));
        if (!w->q_wq_s) return -36;
        if (stream->read_fn(w->q_wq_s, cursor, layers * dim * sizeof(float), stream->read_user) != 0) return -63;
        cursor += layers * dim * sizeof(float);

        stream->layer_wq_packed = qbytes_for((int)dim, (int)dim);
        stream->off_wq_packed = cursor;
        cursor += layers * stream->layer_wq_packed;
        w->q_wq = NULL;

        /* --- wk: keep scales, record offset for packed --- */
        w->q_wk_s = (float*)malloc(layers * (size_t)kv_dim * sizeof(float));
        if (!w->q_wk_s) return -38;
        if (stream->read_fn(w->q_wk_s, cursor, layers * (size_t)kv_dim * sizeof(float), stream->read_user) != 0) return -64;
        cursor += layers * (size_t)kv_dim * sizeof(float);

        stream->layer_wk_packed = qbytes_for(kv_dim, (int)dim);
        stream->off_wk_packed = cursor;
        cursor += layers * stream->layer_wk_packed;
        w->q_wk = NULL;

        /* --- wv: keep scales, record offset for packed --- */
        w->q_wv_s = (float*)malloc(layers * (size_t)kv_dim * sizeof(float));
        if (!w->q_wv_s) return -40;
        if (stream->read_fn(w->q_wv_s, cursor, layers * (size_t)kv_dim * sizeof(float), stream->read_user) != 0) return -65;
        cursor += layers * (size_t)kv_dim * sizeof(float);

        stream->layer_wv_packed = qbytes_for(kv_dim, (int)dim);
        stream->off_wv_packed = cursor;
        cursor += layers * stream->layer_wv_packed;
        w->q_wv = NULL;

        /* --- wo: keep scales, record offset for packed --- */
        w->q_wo_s = (float*)malloc(layers * dim * sizeof(float));
        if (!w->q_wo_s) return -42;
        if (stream->read_fn(w->q_wo_s, cursor, layers * dim * sizeof(float), stream->read_user) != 0) return -66;
        cursor += layers * dim * sizeof(float);

        stream->layer_wo_packed = qbytes_for((int)dim, (int)dim);
        stream->off_wo_packed = cursor;
        cursor += layers * stream->layer_wo_packed;
        w->q_wo = NULL;

        /* --- rms_ffn_weight: keep permanently --- */
        w->rms_ffn_weight = (float*)malloc(layers * dim * sizeof(float));
        if (!w->rms_ffn_weight) return -44;
        if (stream->read_fn(w->rms_ffn_weight, cursor, layers * dim * sizeof(float), stream->read_user) != 0) return -67;
        cursor += layers * dim * sizeof(float);

        /* --- w1: keep scales, record offset for packed --- */
        w->q_w1_s = (float*)malloc(layers * hidden * sizeof(float));
        if (!w->q_w1_s) return -45;
        if (stream->read_fn(w->q_w1_s, cursor, layers * hidden * sizeof(float), stream->read_user) != 0) return -68;
        cursor += layers * hidden * sizeof(float);

        stream->layer_w1_packed = qbytes_for((int)hidden, (int)dim);
        stream->off_w1_packed = cursor;
        cursor += layers * stream->layer_w1_packed;
        w->q_w1 = NULL;

        /* --- w2: keep scales, record offset for packed --- */
        w->q_w2_s = (float*)malloc(layers * dim * sizeof(float));
        if (!w->q_w2_s) return -47;
        if (stream->read_fn(w->q_w2_s, cursor, layers * dim * sizeof(float), stream->read_user) != 0) return -69;
        cursor += layers * dim * sizeof(float);

        stream->layer_w2_packed = qbytes_for((int)dim, (int)hidden);
        stream->off_w2_packed = cursor;
        cursor += layers * stream->layer_w2_packed;
        w->q_w2 = NULL;

        /* --- w3: keep scales, record offset for packed --- */
        w->q_w3_s = (float*)malloc(layers * hidden * sizeof(float));
        if (!w->q_w3_s) return -49;
        if (stream->read_fn(w->q_w3_s, cursor, layers * hidden * sizeof(float), stream->read_user) != 0) return -70;
        cursor += layers * hidden * sizeof(float);

        stream->layer_w3_packed = qbytes_for((int)hidden, (int)dim);
        stream->off_w3_packed = cursor;
        cursor += layers * stream->layer_w3_packed;
        w->q_w3 = NULL;

        /* --- rms_final_weight: keep permanently --- */
        w->rms_final_weight = (float*)malloc(dim * sizeof(float));
        if (!w->rms_final_weight) return -51;
        if (stream->read_fn(w->rms_final_weight, cursor, dim * sizeof(float), stream->read_user) != 0) return -71;
        cursor += dim * sizeof(float);

        /* --- Allocate weight streaming buffer --- */
        max_packed = stream->layer_wq_packed;
        if (stream->layer_wk_packed > max_packed) max_packed = stream->layer_wk_packed;
        if (stream->layer_wv_packed > max_packed) max_packed = stream->layer_wv_packed;
        if (stream->layer_wo_packed > max_packed) max_packed = stream->layer_wo_packed;
        if (stream->layer_w1_packed > max_packed) max_packed = stream->layer_w1_packed;
        if (stream->layer_w2_packed > max_packed) max_packed = stream->layer_w2_packed;
        if (stream->layer_w3_packed > max_packed) max_packed = stream->layer_w3_packed;

        stream->weight_buf = (unsigned char*)malloc(max_packed);
        if (!stream->weight_buf) return -72;
        stream->weight_buf_size = max_packed;
        stream->scale_buf = NULL;
        stream->scale_buf_size = 0;

        printf("LLM: ternary streaming buf=%lu bytes, bump used=%lu\n",
               (unsigned long)max_packed, (unsigned long)llm_bump_offset);
    }

    /* --- Allocate RunState --- */
    malloc_run_state(&t->state, p);
    printf("LLM: RunState allocated, bump used=%lu\n", (unsigned long)llm_bump_offset);

    return 0;
}

/* Stream group scales + packed data from CD, then run Q4 group matmul */
static void stream_matmul_q4g(float* xout, float* x, StreamCtx* stream,
                              size_t off_scales, size_t layer_scales,
                              size_t off_packed, size_t layer_packed,
                              size_t l, int n, int d) {
    stream->read_fn(stream->scale_buf,
                    off_scales + l * layer_scales,
                    layer_scales, stream->read_user);
    stream->read_fn(stream->weight_buf,
                    off_packed + l * layer_packed,
                    layer_packed, stream->read_user);
    matmul_q4g(xout, x, stream->scale_buf, stream->weight_buf, n, d);
}

static float* forward_streaming(Transformer* transformer, StreamCtx* stream, int token, int pos) {
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;
    uint64 l;
    int loff;
    int h;
    int i, t;
    float val, freq, fcr, fci, a;
    float* vv;
    float* qv;
    float* att;
    float score;
    float v0, v1;
    int is_q4 = (stream->quant_type == 4);

    if (is_q4) {
        q_embedding_q4(x, w->q_token, w->q_token_s, p->vocab_size, dim, token);
    } else {
        q_embedding(x, w->q_token, w->q_token_s, p->vocab_size, dim, token);
    }

    for (l = 0; l < (uint64)p->n_layers; l++) {
        rmsnorm(s->xb, x, w->rms_att_weight + l * dim, dim);
        loff = (int)(l * p->seq_len * kv_dim);
        s->k = s->key_cache + loff + pos * kv_dim;
        s->v = s->value_cache + loff + pos * kv_dim;

        if (is_q4) {
            /* Q4: stream group scales + packed from CD */
            stream_matmul_q4g(s->q, s->xb, stream,
                stream->off_wq_scales, stream->layer_wq_scales,
                stream->off_wq_packed, stream->layer_wq_packed,
                (size_t)l, dim, dim);

            stream_matmul_q4g(s->k, s->xb, stream,
                stream->off_wk_scales, stream->layer_wk_scales,
                stream->off_wk_packed, stream->layer_wk_packed,
                (size_t)l, dim, kv_dim);

            stream_matmul_q4g(s->v, s->xb, stream,
                stream->off_wv_scales, stream->layer_wv_scales,
                stream->off_wv_packed, stream->layer_wv_packed,
                (size_t)l, dim, kv_dim);
        } else {
            /* Ternary: stream packed from CD, scales in RAM */
            stream_read(stream, stream->off_wq_packed + (size_t)l * stream->layer_wq_packed,
                        stream->layer_wq_packed);
            matmul_q(s->q, s->xb, stream->weight_buf, w->q_wq_s + (size_t)l * (size_t)dim, dim, dim);

            stream_read(stream, stream->off_wk_packed + (size_t)l * stream->layer_wk_packed,
                        stream->layer_wk_packed);
            matmul_q(s->k, s->xb, stream->weight_buf, w->q_wk_s + (size_t)l * (size_t)kv_dim, dim, kv_dim);

            stream_read(stream, stream->off_wv_packed + (size_t)l * stream->layer_wv_packed,
                        stream->layer_wv_packed);
            matmul_q(s->v, s->xb, stream->weight_buf, w->q_wv_s + (size_t)l * (size_t)kv_dim, dim, kv_dim);
        }

        /* RoPE */
        for (h = 0; h < p->n_heads; h++) {
            float* qh = s->q + h * head_size;
            for (i = 0; i < head_size; i += 2) {
                freq = 1.0f / powf(p->rope_theta, (float)i / (float)head_size);
                fcr = cosf((float)pos * freq);
                fci = sinf((float)pos * freq);
                v0 = qh[i];
                v1 = qh[i + 1];
                qh[i]     = v0 * fcr - v1 * fci;
                qh[i + 1] = v0 * fci + v1 * fcr;
            }
        }
        for (h = 0; h < p->n_kv_heads; h++) {
            float* kh = s->k + h * head_size;
            for (i = 0; i < head_size; i += 2) {
                freq = 1.0f / powf(p->rope_theta, (float)i / (float)head_size);
                fcr = cosf((float)pos * freq);
                fci = sinf((float)pos * freq);
                v0 = kh[i];
                v1 = kh[i + 1];
                kh[i]     = v0 * fcr - v1 * fci;
                kh[i + 1] = v0 * fci + v1 * fcr;
            }
        }

        /* Attention */
        for (h = 0; h < p->n_heads; h++) {
            qv = s->q + h * head_size;
            att = s->att + h * p->seq_len;
            for (t = 0; t <= pos; t++) {
                float* k = s->key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                score = 0.0f;
                for (i = 0; i < head_size; i++) { score += qv[i] * k[i]; }
                score /= safe_sqrt((float)head_size);
                att[t] = score;
            }
            softmax(att, pos + 1);
            vv = s->xb + h * head_size;
            for (i = 0; i < head_size; i++) vv[i] = 0.0f;
            for (t = 0; t <= pos; t++) {
                float* v = s->value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                a = att[t];
                for (i = 0; i < head_size; i++) vv[i] += a * v[i];
            }
        }

        if (is_q4) {
            stream_matmul_q4g(s->xb2, s->xb, stream,
                stream->off_wo_scales, stream->layer_wo_scales,
                stream->off_wo_packed, stream->layer_wo_packed,
                (size_t)l, dim, dim);
        } else {
            stream_read(stream, stream->off_wo_packed + (size_t)l * stream->layer_wo_packed,
                        stream->layer_wo_packed);
            matmul_q(s->xb2, s->xb, stream->weight_buf, w->q_wo_s + (size_t)l * (size_t)dim, dim, dim);
        }
        for (i = 0; i < dim; i++) x[i] += s->xb2[i];

        /* FFN */
        rmsnorm(s->xb, x, w->rms_ffn_weight + l * dim, dim);

        if (is_q4) {
            stream_matmul_q4g(s->hb, s->xb, stream,
                stream->off_w1_scales, stream->layer_w1_scales,
                stream->off_w1_packed, stream->layer_w1_packed,
                (size_t)l, dim, hidden_dim);

            stream_matmul_q4g(s->hb2, s->xb, stream,
                stream->off_w3_scales, stream->layer_w3_scales,
                stream->off_w3_packed, stream->layer_w3_packed,
                (size_t)l, dim, hidden_dim);
        } else {
            stream_read(stream, stream->off_w1_packed + (size_t)l * stream->layer_w1_packed,
                        stream->layer_w1_packed);
            matmul_q(s->hb, s->xb, stream->weight_buf, w->q_w1_s + (size_t)l * (size_t)hidden_dim, dim, hidden_dim);

            stream_read(stream, stream->off_w3_packed + (size_t)l * stream->layer_w3_packed,
                        stream->layer_w3_packed);
            matmul_q(s->hb2, s->xb, stream->weight_buf, w->q_w3_s + (size_t)l * (size_t)hidden_dim, dim, hidden_dim);
        }

        /* SiLU + elementwise multiply */
        for (i = 0; i < hidden_dim; i++) {
            val = s->hb[i];
            val = val * (1.0f / (1.0f + expf(-val)));
            val = val * s->hb2[i];
            s->hb[i] = val;
        }

        if (is_q4) {
            stream_matmul_q4g(s->xb, s->hb, stream,
                stream->off_w2_scales, stream->layer_w2_scales,
                stream->off_w2_packed, stream->layer_w2_packed,
                (size_t)l, hidden_dim, dim);
        } else {
            stream_read(stream, stream->off_w2_packed + (size_t)l * stream->layer_w2_packed,
                        stream->layer_w2_packed);
            matmul_q(s->xb, s->hb, stream->weight_buf, w->q_w2_s + (size_t)l * (size_t)dim, hidden_dim, dim);
        }
        for (i = 0; i < dim; i++) x[i] += s->xb[i];

    }

    rmsnorm(x, x, w->rms_final_weight, dim);
    if (is_q4) {
        matmul_q4(s->logits, x, w->q_wcls, w->q_wcls_s, dim, p->vocab_size);
    } else {
        matmul_q(s->logits, x, w->q_wcls, w->q_wcls_s, dim, p->vocab_size);
    }
    return s->logits;
}

int llm_generate_streaming(const unsigned char* header_data, size_t header_size,
                           const unsigned char* tok_data, size_t tok_size,
                           StreamCtx* stream,
                           const char* prompt, int steps,
                           float temperature, float topp,
                           int chat,
                           llm_stream_fn cb, void* user, llm_stats_t* stats) {
    Transformer transformer;
    Tokenizer tokenizer;
    Sampler sampler;
    int* prompt_tokens;
    int num_prompt_tokens;
    int next;
    int token;
    int pos;
    float* logits;
    long start_ms;
    long end_ms;
    size_t prompt_cap;
    int rc;
    float temp;
    float tp;
    int topk;
    float repeat_penalty;
    int repeat_window;
    uint64 seed;
    int* recent_tokens;
    int recent_count;

    memset(&g_llm_err, 0, sizeof(g_llm_err));

    printf("LLM: build_transformer_streaming...\n");
    rc = build_transformer_streaming(&transformer, stream, header_data, header_size);
    if (rc != 0) {
        printf("LLM: build_transformer_streaming failed: %d\n", rc);
        g_llm_err.error_code = rc;
        g_llm_err.cfg = transformer.config;
        return rc;
    }
    printf("LLM: build_transformer_streaming ok (bump=%lu/%lu)\n",
           (unsigned long)llm_bump_offset, (unsigned long)llm_bump_capacity);

    if (!prompt) prompt = "";
    prompt_cap = strlen(prompt) + 64; /* extra room for chat template tokens */
    build_tokenizer_from_memory(&tokenizer, tok_data, tok_size, transformer.config.vocab_size);
    printf("LLM: tokenizer built (vocab=%d)\n", transformer.config.vocab_size);

    temp = temperature;
    tp = topp;
    topk = 40;
    repeat_penalty = 1.1f;
    repeat_window = 64;

#ifdef _EE
    seed = (uint64)DGET_T0_COUNT();
#else
    seed = (uint64)clock();
#endif
    seed ^= (uint64)header_size << 1;
    seed ^= (uint64)tok_size << 17;
    seed ^= (uint64)prompt_cap * 0x9E3779B97F4A7C15ULL;
    build_sampler(&sampler, transformer.config.vocab_size, temp, tp, topk, repeat_penalty, repeat_window, seed);
    prompt_tokens = (int*)malloc(prompt_cap * sizeof(int));
    num_prompt_tokens = 0;

    if (chat) {
        /* ChatML: <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n */
        int n = 0;
        prompt_tokens[num_prompt_tokens++] = 1; /* <|im_start|> */
        encode(&tokenizer, "user\n", 0, 0, prompt_tokens + num_prompt_tokens, &n);
        num_prompt_tokens += n;
        encode(&tokenizer, (char*)prompt, 0, 0, prompt_tokens + num_prompt_tokens, &n);
        num_prompt_tokens += n;
        prompt_tokens[num_prompt_tokens++] = 2; /* <|im_end|> */
        encode(&tokenizer, "\n", 0, 0, prompt_tokens + num_prompt_tokens, &n);
        num_prompt_tokens += n;
        prompt_tokens[num_prompt_tokens++] = 1; /* <|im_start|> */
        encode(&tokenizer, "assistant\n", 0, 0, prompt_tokens + num_prompt_tokens, &n);
        num_prompt_tokens += n;
        printf("LLM: chat template %d tokens:", num_prompt_tokens);
        {
            int ti;
            for (ti = 0; ti < num_prompt_tokens && ti < 24; ti++) {
                printf(" %d", prompt_tokens[ti]);
            }
            printf("\n");
        }
    } else {
        encode(&tokenizer, (char*)prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
    }
    if (num_prompt_tokens < 1) {
        return -1;
    }

    recent_tokens = NULL;
    recent_count = 0;
    if (sampler.repeat_window > 0) {
        recent_tokens = (int*)malloc((size_t)sampler.repeat_window * sizeof(int));
        if (recent_tokens) {
            int i;
            for (i = 0; i < num_prompt_tokens; i++) {
                if (recent_count < sampler.repeat_window) {
                    recent_tokens[recent_count++] = prompt_tokens[i];
                } else {
                    memmove(recent_tokens, recent_tokens + 1, (size_t)(sampler.repeat_window - 1) * sizeof(int));
                    recent_tokens[sampler.repeat_window - 1] = prompt_tokens[i];
                }
            }
        }
    }

    token = prompt_tokens[0];
    pos = 0;
    start_ms = 0;

    while (pos < steps) {
        logits = forward_streaming(&transformer, stream, token, pos);
        if (pos < num_prompt_tokens - 1) {
            next = prompt_tokens[pos + 1];
        } else {
            next = sample(&sampler, logits, recent_tokens, recent_count);
            if (pos == num_prompt_tokens - 1) {
                /* Debug: first generated token after prompt */
                printf("LLM: first sampled token=%d (vocab=%d)\n", next, transformer.config.vocab_size);
            }
        }
        pos++;
        /* Stop on special tokens — only after prompt prefill is done */
        if (pos >= num_prompt_tokens && next <= 2) {
            printf("LLM: stopped at pos=%d next=%d\n", pos, next);
            break;
        }
        /* In chat mode, skip echoing the ChatML template tokens */
        if (!chat || pos >= num_prompt_tokens) {
            safe_append(decode(&tokenizer, token, next), cb, user);
        }
        token = next;
        if (recent_tokens && sampler.repeat_window > 0) {
            if (recent_count < sampler.repeat_window) {
                recent_tokens[recent_count++] = token;
            } else {
                memmove(recent_tokens, recent_tokens + 1, (size_t)(sampler.repeat_window - 1) * sizeof(int));
                recent_tokens[sampler.repeat_window - 1] = token;
            }
        }
        if (start_ms == 0 && pos >= num_prompt_tokens) start_ms = llm_time_ms();
    }

    end_ms = llm_time_ms();

    if (stats) {
        stats->tokens = (pos > num_prompt_tokens) ? (pos - num_prompt_tokens) : 0;
        stats->seconds = (float)(end_ms - start_ms) / 1000.0f;
        if (stats->seconds > 0.0f) {
            stats->tok_per_s = (float)stats->tokens / stats->seconds;
        } else {
            stats->tok_per_s = 0.0f;
        }
        stats->mem_current = llm_bump_offset;
        stats->mem_peak = llm_mem_peak;
    }

    /* No free needed — bump heap resets wholesale */
    return 0;
}

/* ================================================================
 *  Brandon model: all weights in RAM, block sharing + DWA + value residual
 * ================================================================ */

static int build_brandon(Transformer* t, StreamCtx* stream,
                         const unsigned char* header_data, size_t header_size) {
    Config* p = &t->config;
    TransformerWeights* w = &t->weights;
    int shared_weights = 0;
    int freq_blocks = 0;
    int quant_type = 0;
    const unsigned char* payload;
    int rc;
    int kv_dim;
    int n_unique;
    size_t dim, hidden, vocab;
    size_t bytes;
    size_t cursor;
    int total_pos;

    memset(w, 0, sizeof(*w));
    w->quantized = 1;

    rc = read_bitnet_header(header_data, header_size, p, &shared_weights,
                            &freq_blocks, &quant_type, &payload);
    if (rc != 0) return rc;
    if (quant_type != 4 && quant_type != 8) return -31;
    w->quant_type = quant_type;

    kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    n_unique = p->n_unique_layers;
    dim = (size_t)p->dim;
    hidden = (size_t)p->hidden_dim;
    vocab = (size_t)p->vocab_size;
    cursor = (size_t)(payload - header_data);
    total_pos = p->seq_len + p->n_registers;

    printf("LLM: brandon build dim=%d hid=%d layers=%d unique=%d vocab=%d "
           "seq=%d regs=%d kv_dim=%d qt=%d\n",
           p->dim, p->hidden_dim, p->n_layers, n_unique,
           (int)vocab, p->seq_len, p->n_registers, kv_dim, quant_type);

    /* Helper macro: packed bytes for a matrix given quant type */
#define QBYTES(rows, cols) (quant_type == 8 ? (size_t)(rows) * (size_t)(cols) : q4bytes_for((int)(rows), (int)(cols)))

    /* 1. Token embedding (per-row quantized) */
    w->q_token_s = (float*)malloc(vocab * sizeof(float));
    if (!w->q_token_s) return -33;
    if (stream->read_fn(w->q_token_s, cursor, vocab * sizeof(float), stream->read_user) != 0)
        return -60;
    cursor += vocab * sizeof(float);

    bytes = QBYTES(vocab, dim);
    w->q_token = (unsigned char*)malloc(bytes);
    if (!w->q_token) return -34;
    if (stream->read_fn(w->q_token, cursor, bytes, stream->read_user) != 0)
        return -61;
    cursor += bytes;

    /* Shared classifier */
    w->q_wcls = w->q_token;
    w->q_wcls_s = w->q_token_s;

    /* 2. rms_att_weight (n_unique layers) */
    w->rms_att_weight = (float*)malloc((size_t)n_unique * dim * sizeof(float));
    if (!w->rms_att_weight) return -35;
    if (stream->read_fn(w->rms_att_weight, cursor,
                        (size_t)n_unique * dim * sizeof(float), stream->read_user) != 0)
        return -62;
    cursor += (size_t)n_unique * dim * sizeof(float);

    /* 3. wq (per-row quantized, n_unique*dim rows x dim cols) */
    w->q_wq_s = (float*)malloc((size_t)n_unique * dim * sizeof(float));
    if (!w->q_wq_s) return -36;
    if (stream->read_fn(w->q_wq_s, cursor,
                        (size_t)n_unique * dim * sizeof(float), stream->read_user) != 0)
        return -63;
    cursor += (size_t)n_unique * dim * sizeof(float);
    bytes = QBYTES(n_unique * dim, dim);
    w->q_wq = (unsigned char*)malloc(bytes);
    if (!w->q_wq) return -37;
    if (stream->read_fn(w->q_wq, cursor, bytes, stream->read_user) != 0)
        return -64;
    cursor += bytes;

    /* 4. wk */
    w->q_wk_s = (float*)malloc((size_t)n_unique * (size_t)kv_dim * sizeof(float));
    if (!w->q_wk_s) return -38;
    if (stream->read_fn(w->q_wk_s, cursor,
                        (size_t)n_unique * (size_t)kv_dim * sizeof(float), stream->read_user) != 0)
        return -65;
    cursor += (size_t)n_unique * (size_t)kv_dim * sizeof(float);
    bytes = QBYTES(n_unique * kv_dim, dim);
    w->q_wk = (unsigned char*)malloc(bytes);
    if (!w->q_wk) return -39;
    if (stream->read_fn(w->q_wk, cursor, bytes, stream->read_user) != 0)
        return -66;
    cursor += bytes;

    /* 5. wv */
    w->q_wv_s = (float*)malloc((size_t)n_unique * (size_t)kv_dim * sizeof(float));
    if (!w->q_wv_s) return -40;
    if (stream->read_fn(w->q_wv_s, cursor,
                        (size_t)n_unique * (size_t)kv_dim * sizeof(float), stream->read_user) != 0)
        return -67;
    cursor += (size_t)n_unique * (size_t)kv_dim * sizeof(float);
    bytes = QBYTES(n_unique * kv_dim, dim);
    w->q_wv = (unsigned char*)malloc(bytes);
    if (!w->q_wv) return -41;
    if (stream->read_fn(w->q_wv, cursor, bytes, stream->read_user) != 0)
        return -68;
    cursor += bytes;

    /* 6. wo */
    w->q_wo_s = (float*)malloc((size_t)n_unique * dim * sizeof(float));
    if (!w->q_wo_s) return -42;
    if (stream->read_fn(w->q_wo_s, cursor,
                        (size_t)n_unique * dim * sizeof(float), stream->read_user) != 0)
        return -69;
    cursor += (size_t)n_unique * dim * sizeof(float);
    bytes = QBYTES(n_unique * dim, dim);
    w->q_wo = (unsigned char*)malloc(bytes);
    if (!w->q_wo) return -43;
    if (stream->read_fn(w->q_wo, cursor, bytes, stream->read_user) != 0)
        return -70;
    cursor += bytes;

    /* 7. rms_ffn_weight (n_unique layers) */
    w->rms_ffn_weight = (float*)malloc((size_t)n_unique * dim * sizeof(float));
    if (!w->rms_ffn_weight) return -44;
    if (stream->read_fn(w->rms_ffn_weight, cursor,
                        (size_t)n_unique * dim * sizeof(float), stream->read_user) != 0)
        return -71;
    cursor += (size_t)n_unique * dim * sizeof(float);

    /* 8. w1 */
    w->q_w1_s = (float*)malloc((size_t)n_unique * hidden * sizeof(float));
    if (!w->q_w1_s) return -45;
    if (stream->read_fn(w->q_w1_s, cursor,
                        (size_t)n_unique * hidden * sizeof(float), stream->read_user) != 0)
        return -72;
    cursor += (size_t)n_unique * hidden * sizeof(float);
    bytes = QBYTES(n_unique * hidden, dim);
    w->q_w1 = (unsigned char*)malloc(bytes);
    if (!w->q_w1) return -46;
    if (stream->read_fn(w->q_w1, cursor, bytes, stream->read_user) != 0)
        return -73;
    cursor += bytes;

    /* 9. w2 */
    w->q_w2_s = (float*)malloc((size_t)n_unique * dim * sizeof(float));
    if (!w->q_w2_s) return -47;
    if (stream->read_fn(w->q_w2_s, cursor,
                        (size_t)n_unique * dim * sizeof(float), stream->read_user) != 0)
        return -74;
    cursor += (size_t)n_unique * dim * sizeof(float);
    bytes = QBYTES(n_unique * dim, hidden);
    w->q_w2 = (unsigned char*)malloc(bytes);
    if (!w->q_w2) return -48;
    if (stream->read_fn(w->q_w2, cursor, bytes, stream->read_user) != 0)
        return -75;
    cursor += bytes;

    /* 10. w3 */
    w->q_w3_s = (float*)malloc((size_t)n_unique * hidden * sizeof(float));
    if (!w->q_w3_s) return -49;
    if (stream->read_fn(w->q_w3_s, cursor,
                        (size_t)n_unique * hidden * sizeof(float), stream->read_user) != 0)
        return -76;
    cursor += (size_t)n_unique * hidden * sizeof(float);
    bytes = QBYTES(n_unique * hidden, dim);
    w->q_w3 = (unsigned char*)malloc(bytes);
    if (!w->q_w3) return -50;
    if (stream->read_fn(w->q_w3, cursor, bytes, stream->read_user) != 0)
        return -77;
    cursor += bytes;

#undef QBYTES

    /* 11. rms_final_weight */
    w->rms_final_weight = (float*)malloc(dim * sizeof(float));
    if (!w->rms_final_weight) return -51;
    if (stream->read_fn(w->rms_final_weight, cursor,
                        dim * sizeof(float), stream->read_user) != 0)
        return -78;
    cursor += dim * sizeof(float);

    /* 12. dwa_weights: float[n_layers * (n_layers + 1)] */
    {
        size_t dwa_count = (size_t)p->n_layers * (size_t)(p->n_layers + 1);
        w->dwa_weights = (float*)malloc(dwa_count * sizeof(float));
        if (!w->dwa_weights) return -79;
        if (stream->read_fn(w->dwa_weights, cursor,
                            dwa_count * sizeof(float), stream->read_user) != 0)
            return -80;
        cursor += dwa_count * sizeof(float);
    }

    /* 13. register_tokens: float[n_registers * dim] */
    if (p->n_registers > 0) {
        size_t reg_count = (size_t)p->n_registers * dim;
        w->register_tokens = (float*)malloc(reg_count * sizeof(float));
        if (!w->register_tokens) return -81;
        if (stream->read_fn(w->register_tokens, cursor,
                            reg_count * sizeof(float), stream->read_user) != 0)
            return -82;
        cursor += reg_count * sizeof(float);
    }

    /* DWA scratch: all_h = float[(n_layers+1) * dim] */
    w->all_h = (float*)calloc((size_t)(p->n_layers + 1) * dim, sizeof(float));
    if (!w->all_h) return -83;

    /* Value residual scratch: v_first = float[kv_dim] */
    w->v_first = (float*)calloc((size_t)kv_dim, sizeof(float));
    if (!w->v_first) return -84;

    /* Allocate RunState with total_pos for KV cache */
    {
        int saved_seq = p->seq_len;
        p->seq_len = total_pos;
        malloc_run_state(&t->state, p);
        p->seq_len = saved_seq;
        /* att buffer needs n_heads * total_pos */
    }

    printf("LLM: brandon build complete, bump=%lu/%lu\n",
           (unsigned long)llm_bump_offset, (unsigned long)llm_bump_capacity);
    return 0;
}

static float* forward_brandon(Transformer* transformer, int token, int pos) {
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;
    int total_pos = p->seq_len + p->n_registers;
    int qt = w->quant_type;
    int l, ul, h, i, t;
    int loff;
    float val, freq, fcr, fci, a, v0, v1, score;
    float* vv;
    float* qv;
    float* att;
    size_t qbytes_dim, qbytes_kv;

    /* Embedding: register token or normal token */
    if (pos < p->n_registers) {
        memcpy(x, w->register_tokens + pos * dim, (size_t)dim * sizeof(float));
    } else if (qt == 8) {
        q_embedding_q8(x, (const signed char*)w->q_token, w->q_token_s,
                       p->vocab_size, dim, token);
    } else {
        q_embedding_q4(x, w->q_token, w->q_token_s, p->vocab_size, dim, token);
    }

    /* DWA: save initial hidden state */
    memcpy(w->all_h, x, (size_t)dim * sizeof(float));

    for (l = 0; l < p->n_layers; l++) {
        ul = l / 2; /* block sharing: unique layer index */

        /* Attention norm */
        rmsnorm(s->xb, x, w->rms_att_weight + ul * dim, dim);

        /* Q/K/V projections */
        if (qt == 8) {
            qbytes_dim = (size_t)dim * (size_t)dim;
            qbytes_kv = (size_t)kv_dim * (size_t)dim;
        } else {
            qbytes_dim = q4bytes_for(dim, dim);
            qbytes_kv = q4bytes_for(kv_dim, dim);
        }

        if (qt == 8) {
            matmul_q8(s->q, s->xb,
                      (const signed char*)w->q_wq + (size_t)ul * qbytes_dim,
                      w->q_wq_s + (size_t)ul * (size_t)dim, dim, dim);
        } else {
            matmul_q4(s->q, s->xb,
                      w->q_wq + (size_t)ul * qbytes_dim,
                      w->q_wq_s + (size_t)ul * (size_t)dim, dim, dim);
        }

        loff = l * total_pos * kv_dim;
        s->k = s->key_cache + loff + pos * kv_dim;
        s->v = s->value_cache + loff + pos * kv_dim;

        if (qt == 8) {
            matmul_q8(s->k, s->xb,
                      (const signed char*)w->q_wk + (size_t)ul * qbytes_kv,
                      w->q_wk_s + (size_t)ul * (size_t)kv_dim, dim, kv_dim);
            matmul_q8(s->v, s->xb,
                      (const signed char*)w->q_wv + (size_t)ul * qbytes_kv,
                      w->q_wv_s + (size_t)ul * (size_t)kv_dim, dim, kv_dim);
        } else {
            matmul_q4(s->k, s->xb,
                      w->q_wk + (size_t)ul * qbytes_kv,
                      w->q_wk_s + (size_t)ul * (size_t)kv_dim, dim, kv_dim);
            matmul_q4(s->v, s->xb,
                      w->q_wv + (size_t)ul * qbytes_kv,
                      w->q_wv_s + (size_t)ul * (size_t)kv_dim, dim, kv_dim);
        }

        /* Value residual: save layer 0's V, add to subsequent layers */
        if (l == 0) {
            memcpy(w->v_first, s->v, (size_t)kv_dim * sizeof(float));
        } else {
            for (i = 0; i < kv_dim; i++) {
                s->v[i] += w->v_first[i];
            }
        }

        /* RoPE */
        for (h = 0; h < p->n_heads; h++) {
            float* qh = s->q + h * head_size;
            for (i = 0; i < head_size; i += 2) {
                freq = 1.0f / powf(p->rope_theta, (float)i / (float)head_size);
                fcr = cosf((float)pos * freq);
                fci = sinf((float)pos * freq);
                v0 = qh[i];
                v1 = qh[i + 1];
                qh[i]     = v0 * fcr - v1 * fci;
                qh[i + 1] = v0 * fci + v1 * fcr;
            }
        }
        for (h = 0; h < p->n_kv_heads; h++) {
            float* kh = s->k + h * head_size;
            for (i = 0; i < head_size; i += 2) {
                freq = 1.0f / powf(p->rope_theta, (float)i / (float)head_size);
                fcr = cosf((float)pos * freq);
                fci = sinf((float)pos * freq);
                v0 = kh[i];
                v1 = kh[i + 1];
                kh[i]     = v0 * fcr - v1 * fci;
                kh[i + 1] = v0 * fci + v1 * fcr;
            }
        }

        /* Multi-head attention */
        for (h = 0; h < p->n_heads; h++) {
            qv = s->q + h * head_size;
            att = s->att + h * total_pos;
            for (t = 0; t <= pos; t++) {
                float* k = s->key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                score = 0.0f;
                for (i = 0; i < head_size; i++) { score += qv[i] * k[i]; }
                score /= safe_sqrt((float)head_size);
                att[t] = score;
            }
            softmax(att, pos + 1);
            vv = s->xb + h * head_size;
            for (i = 0; i < head_size; i++) vv[i] = 0.0f;
            for (t = 0; t <= pos; t++) {
                float* v = s->value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                a = att[t];
                for (i = 0; i < head_size; i++) vv[i] += a * v[i];
            }
        }

        /* wo projection + residual */
        if (qt == 8) {
            matmul_q8(s->xb2, s->xb,
                      (const signed char*)w->q_wo + (size_t)ul * qbytes_dim,
                      w->q_wo_s + (size_t)ul * (size_t)dim, dim, dim);
        } else {
            matmul_q4(s->xb2, s->xb,
                      w->q_wo + (size_t)ul * qbytes_dim,
                      w->q_wo_s + (size_t)ul * (size_t)dim, dim, dim);
        }
        for (i = 0; i < dim; i++) x[i] += s->xb2[i];

        /* FFN */
        rmsnorm(s->xb, x, w->rms_ffn_weight + ul * dim, dim);
        {
            size_t qbytes_w1 = (qt == 8) ? (size_t)hidden_dim * (size_t)dim
                                          : q4bytes_for(hidden_dim, dim);
            if (qt == 8) {
                matmul_q8(s->hb, s->xb,
                          (const signed char*)w->q_w1 + (size_t)ul * qbytes_w1,
                          w->q_w1_s + (size_t)ul * (size_t)hidden_dim, dim, hidden_dim);
                matmul_q8(s->hb2, s->xb,
                          (const signed char*)w->q_w3 + (size_t)ul * qbytes_w1,
                          w->q_w3_s + (size_t)ul * (size_t)hidden_dim, dim, hidden_dim);
            } else {
                matmul_q4(s->hb, s->xb,
                          w->q_w1 + (size_t)ul * qbytes_w1,
                          w->q_w1_s + (size_t)ul * (size_t)hidden_dim, dim, hidden_dim);
                matmul_q4(s->hb2, s->xb,
                          w->q_w3 + (size_t)ul * qbytes_w1,
                          w->q_w3_s + (size_t)ul * (size_t)hidden_dim, dim, hidden_dim);
            }
        }
        /* SiLU + elementwise multiply */
        for (i = 0; i < hidden_dim; i++) {
            val = s->hb[i];
            val = val * (1.0f / (1.0f + expf(-val)));
            val = val * s->hb2[i];
            s->hb[i] = val;
        }
        {
            size_t qbytes_w2 = (qt == 8) ? (size_t)dim * (size_t)hidden_dim
                                          : q4bytes_for(dim, hidden_dim);
            if (qt == 8) {
                matmul_q8(s->xb, s->hb,
                          (const signed char*)w->q_w2 + (size_t)ul * qbytes_w2,
                          w->q_w2_s + (size_t)ul * (size_t)dim, hidden_dim, dim);
            } else {
                matmul_q4(s->xb, s->hb,
                          w->q_w2 + (size_t)ul * qbytes_w2,
                          w->q_w2_s + (size_t)ul * (size_t)dim, hidden_dim, dim);
            }
        }
        for (i = 0; i < dim; i++) x[i] += s->xb[i];

        /* DWA: weighted sum of all previous hidden states */
        memcpy(w->all_h + (size_t)(l + 1) * (size_t)dim, x, (size_t)dim * sizeof(float));
        {
            float* dwa_w = w->dwa_weights + (size_t)l * (size_t)(p->n_layers + 1);
            int j;
            for (i = 0; i < dim; i++) x[i] = 0.0f;
            for (j = 0; j <= l + 1; j++) {
                float wt = dwa_w[j];
                float* hj = w->all_h + (size_t)j * (size_t)dim;
                for (i = 0; i < dim; i++) {
                    x[i] += wt * hj[i];
                }
            }
        }
    }

    /* Final norm + classifier */
    rmsnorm(x, x, w->rms_final_weight, dim);
    if (qt == 8) {
        matmul_q8(s->logits, x, (const signed char*)w->q_wcls, w->q_wcls_s,
                  dim, p->vocab_size);
    } else {
        matmul_q4(s->logits, x, w->q_wcls, w->q_wcls_s, dim, p->vocab_size);
    }
    return s->logits;
}

int llm_generate_brandon(const unsigned char* header_data, size_t header_size,
                         const unsigned char* tok_data, size_t tok_size,
                         StreamCtx* stream,
                         const char* prompt, int steps,
                         float temperature, float topp,
                         llm_stream_fn cb, void* user, llm_stats_t* stats) {
    Transformer transformer;
    Tokenizer tokenizer;
    Sampler sampler;
    int* prompt_tokens;
    int num_prompt_tokens;
    int next;
    int token;
    int pos;
    float* logits;
    long start_ms;
    long end_ms;
    size_t prompt_cap;
    int rc;
    float temp;
    float tp;
    int topk;
    float repeat_penalty;
    int repeat_window;
    uint64 seed;
    int* recent_tokens;
    int recent_count;
    int n_registers;
    int n;
    int total_steps;

    memset(&g_llm_err, 0, sizeof(g_llm_err));

    printf("LLM: build_brandon...\n");
    rc = build_brandon(&transformer, stream, header_data, header_size);
    if (rc != 0) {
        printf("LLM: build_brandon failed: %d\n", rc);
        g_llm_err.error_code = rc;
        g_llm_err.cfg = transformer.config;
        return rc;
    }
    printf("LLM: build_brandon ok (bump=%lu/%lu)\n",
           (unsigned long)llm_bump_offset, (unsigned long)llm_bump_capacity);

    n_registers = transformer.config.n_registers;

    if (!prompt) prompt = "";
    prompt_cap = strlen(prompt) + 64;
    build_tokenizer_from_memory(&tokenizer, tok_data, tok_size,
                                transformer.config.vocab_size);
    printf("LLM: tokenizer built (vocab=%d)\n", transformer.config.vocab_size);

    temp = temperature;
    tp = topp;
    topk = 40;
    repeat_penalty = 1.1f;
    repeat_window = 64;

#ifdef _EE
    seed = (uint64)DGET_T0_COUNT();
#else
    seed = (uint64)clock();
#endif
    seed ^= (uint64)header_size << 1;
    seed ^= (uint64)tok_size << 17;
    seed ^= (uint64)prompt_cap * 0x9E3779B97F4A7C15ULL;
    build_sampler(&sampler, transformer.config.vocab_size,
                  temp, tp, topk, repeat_penalty, repeat_window, seed);

    prompt_tokens = (int*)malloc(prompt_cap * sizeof(int));
    num_prompt_tokens = 0;

    /* ChatML: <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n
     * Token IDs: im_start=4, im_end=5 */
    {
        prompt_tokens[num_prompt_tokens++] = 4; /* <|im_start|> */
        n = 0;
        encode(&tokenizer, "user\n", 0, 0, prompt_tokens + num_prompt_tokens, &n);
        num_prompt_tokens += n;
        encode(&tokenizer, (char*)prompt, 0, 0, prompt_tokens + num_prompt_tokens, &n);
        num_prompt_tokens += n;
        prompt_tokens[num_prompt_tokens++] = 5; /* <|im_end|> */
        encode(&tokenizer, "\n", 0, 0, prompt_tokens + num_prompt_tokens, &n);
        num_prompt_tokens += n;
        prompt_tokens[num_prompt_tokens++] = 4; /* <|im_start|> */
        n = 0;
        encode(&tokenizer, "assistant\n", 0, 0, prompt_tokens + num_prompt_tokens, &n);
        num_prompt_tokens += n;
    }
    printf("LLM: brandon chat template %d tokens:", num_prompt_tokens);
    {
        int ti;
        for (ti = 0; ti < num_prompt_tokens && ti < 24; ti++) {
            printf(" %d", prompt_tokens[ti]);
        }
        printf("\n");
    }
    if (num_prompt_tokens < 1) {
        return -1;
    }

    recent_tokens = NULL;
    recent_count = 0;
    if (sampler.repeat_window > 0) {
        recent_tokens = (int*)malloc((size_t)sampler.repeat_window * sizeof(int));
    }

    /* Phase 1: Process register tokens at positions 0..n_registers-1 */
    pos = 0;
    for (pos = 0; pos < n_registers; pos++) {
        forward_brandon(&transformer, 0, pos);
    }
    printf("LLM: registers processed (%d)\n", n_registers);

    /* Phase 2: Prefill prompt tokens */
    token = prompt_tokens[0];
    total_steps = n_registers + steps;
    start_ms = 0;

    while (pos < total_steps) {
        int prompt_idx = pos - n_registers;
        logits = forward_brandon(&transformer, token, pos);

        if (prompt_idx < num_prompt_tokens - 1) {
            next = prompt_tokens[prompt_idx + 1];
        } else {
            next = sample(&sampler, logits, recent_tokens, recent_count);
            if (prompt_idx == num_prompt_tokens - 1) {
                printf("LLM: first sampled token=%d\n", next);
            }
        }
        pos++;

        /* Stop on special tokens after prompt */
        if (prompt_idx >= num_prompt_tokens - 1) {
            if (next == 5 || next == 3 || next <= 0) { /* im_end, eos, pad */
                printf("LLM: stopped at pos=%d next=%d\n", pos, next);
                break;
            }
        }

        /* Only echo generated tokens (skip chat template) */
        if (prompt_idx >= num_prompt_tokens - 1) {
            safe_append(decode(&tokenizer, token, next), cb, user);
        }

        token = next;
        if (recent_tokens && sampler.repeat_window > 0) {
            if (recent_count < sampler.repeat_window) {
                recent_tokens[recent_count++] = token;
            } else {
                memmove(recent_tokens, recent_tokens + 1,
                        (size_t)(sampler.repeat_window - 1) * sizeof(int));
                recent_tokens[sampler.repeat_window - 1] = token;
            }
        }
        if (start_ms == 0 && prompt_idx >= num_prompt_tokens - 1)
            start_ms = llm_time_ms();
    }

    end_ms = llm_time_ms();

    if (stats) {
        int gen_start = n_registers + num_prompt_tokens;
        stats->tokens = (pos > gen_start) ? (pos - gen_start) : 0;
        stats->seconds = (float)(end_ms - start_ms) / 1000.0f;
        if (stats->seconds > 0.0f) {
            stats->tok_per_s = (float)stats->tokens / stats->seconds;
        } else {
            stats->tok_per_s = 0.0f;
        }
        stats->mem_current = llm_bump_offset;
        stats->mem_peak = llm_mem_peak;
    }

    return 0;
}

#endif /* LLM_STREAMING */
