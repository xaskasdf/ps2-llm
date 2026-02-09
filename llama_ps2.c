/* Minimal Llama2.c-based inference for PS2 (C89-friendly) */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <time.h>

typedef unsigned long long uint64;

#define REAL_EPSILON 1e-5f

static float safe_exp(float x) { return expf(x); }
static float safe_sqrt(float x) { return sqrtf(x); }

/* ---------- Memory tracking wrappers ---------- */
static size_t llm_mem_current = 0;
static size_t llm_mem_peak = 0;

static void* llm_malloc(size_t size) {
    unsigned char* raw;
    if (size == 0) return NULL;
    raw = (unsigned char*)malloc(size + sizeof(size_t));
    if (!raw) return NULL;
    *((size_t*)raw) = size;
    llm_mem_current += size;
    if (llm_mem_current > llm_mem_peak) llm_mem_peak = llm_mem_current;
    return (void*)(raw + sizeof(size_t));
}

static void* llm_calloc(size_t n, size_t size) {
    size_t total = n * size;
    unsigned char* raw;
    if (total == 0) return NULL;
    raw = (unsigned char*)calloc(1, total + sizeof(size_t));
    if (!raw) return NULL;
    *((size_t*)raw) = total;
    llm_mem_current += total;
    if (llm_mem_current > llm_mem_peak) llm_mem_peak = llm_mem_current;
    return (void*)(raw + sizeof(size_t));
}

static void llm_free(void* ptr) {
    unsigned char* raw;
    size_t size;
    if (!ptr) return;
    raw = ((unsigned char*)ptr) - sizeof(size_t);
    size = *((size_t*)raw);
    if (llm_mem_current >= size) llm_mem_current -= size;
    free(raw);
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

    /* basic sanity checks */
    if (config->dim <= 0 || config->dim > 2048) return -2;
    if (config->hidden_dim <= 0 || config->hidden_dim > 8192) return -3;
    if (config->n_layers <= 0 || config->n_layers > 64) return -4;
    if (config->n_heads <= 0 || config->n_heads > 64) return -5;
    if (config->n_kv_heads <= 0 || config->n_kv_heads > config->n_heads) return -6;
    if (config->vocab_size <= 0 || config->vocab_size > 10000) return -7;
    if (config->seq_len <= 0 || config->seq_len > 4096) return -8;
    return 0;
}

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

static int read_checkpoint_from_memory(const unsigned char* data, size_t size, Config* config, TransformerWeights* weights) {
    const unsigned char* p = data;
    const unsigned char* end = data + size;
    int shared_weights;
    int freq_blocks = 1;
    int head_size;
    size_t embedding_size;
    size_t rms_size;
    size_t layer_size;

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

static int build_transformer_from_memory(Transformer* t, const unsigned char* data, size_t size) {
    int rc = read_checkpoint_from_memory(data, size, &t->config, &t->weights);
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
    char* piece;
    unsigned char byte_val;
    piece = t->vocab[token];
    if (prev_token == 1 && piece[0] == ' ') { piece++; }
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        piece = (char*)t->byte_pieces + byte_val * 2;
    }
    return piece;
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

    content_row = w->token_embedding_table + token * dim;
    memcpy(x, content_row, (size_t)dim * sizeof(*x));

    for (l = 0; l < (uint64)p->n_layers; l++) {
        rmsnorm(s->xb, x, w->rms_att_weight + l * dim, dim);
        loff = (int)(l * p->seq_len * kv_dim);
        s->k = s->key_cache + loff + pos * kv_dim;
        s->v = s->value_cache + loff + pos * kv_dim;

        matmul_size = (long)l * dim * dim;
        matmul_size_kv = (long)l * dim * kv_dim;
        matmul(s->q, s->xb, w->wq + matmul_size, dim, dim);
        matmul(s->k, s->xb, w->wk + matmul_size_kv, dim, kv_dim);
        matmul(s->v, s->xb, w->wv + matmul_size_kv, dim, kv_dim);

    /* RoPE: apply per head using head_size in the frequency exponent */
    for (h = 0; h < p->n_heads; h++) {
        float* qh = s->q + h * head_size;
        for (i = 0; i < head_size; i += 2) {
            freq = 1.0f / powf(10000.0f, (float)i / (float)head_size);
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
            freq = 1.0f / powf(10000.0f, (float)i / (float)head_size);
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

        matmul(s->xb2, s->xb, w->wo + (long)l * dim * dim, dim, dim);
        for (i = 0; i < dim; i++) x[i] += s->xb2[i];

        rmsnorm(s->xb, x, w->rms_ffn_weight + l * dim, dim);
        matmul(s->hb, s->xb, w->w1 + (long)l * dim * hidden_dim, dim, hidden_dim);
        matmul(s->hb2, s->xb, w->w3 + (long)l * dim * hidden_dim, dim, hidden_dim);
        for (i = 0; i < hidden_dim; i++) {
            val = s->hb[i];
            val = val * (1.0f / (1.0f + expf(-val)));
            val = val * s->hb2[i];
            s->hb[i] = val;
        }
        matmul(s->xb, s->hb, w->w2 + (long)l * dim * hidden_dim, hidden_dim, dim);
        for (i = 0; i < dim; i++) x[i] += s->xb[i];
    }

    rmsnorm(x, x, w->rms_final_weight, dim);
    matmul(s->logits, x, w->wcls, dim, p->vocab_size);
    return s->logits;
}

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
    rc = read_config_from_memory(model_data, model_size, &cfg, &shared_weights);
    g_llm_err.cfg = cfg;
    g_llm_err.shared_weights = shared_weights;
    if (rc != 0) {
        g_llm_err.error_code = rc;
        return rc;
    }
    rc = detect_model_layout(model_size, &cfg, shared_weights, &shared_weights, &freq_blocks, &expected_bytes);
    g_llm_err.shared_weights = shared_weights;
    g_llm_err.freq_blocks = freq_blocks;
    g_llm_err.expected_bytes = expected_bytes;
    if (rc != 0 || expected_bytes > model_size) {
        g_llm_err.error_code = -11;
        return -11;
    }

    rc = build_transformer_from_memory(&transformer, model_data, model_size);
    if (rc != 0) {
        g_llm_err.error_code = -12;
        return -12;
    }
    if (!prompt) prompt = "";
    prompt_cap = strlen(prompt) + 3;
    build_tokenizer_from_memory(&tokenizer, tok_data, tok_size, transformer.config.vocab_size);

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
