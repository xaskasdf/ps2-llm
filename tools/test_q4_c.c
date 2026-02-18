/*
 * Standalone x86 test: verify Q4 matmul C implementation against known values.
 * Reads the BNET file directly and runs one forward step's worth of computation.
 * Compile: gcc -O2 -o test_q4_c tools/test_q4_c.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#define Q4_GROUP_SIZE 32

static int qvalue_at_q4(const unsigned char* q, size_t idx) {
    unsigned char byte = q[idx >> 1];
    int nibble = (idx & 1) ? (byte >> 4) : (byte & 0xF);
    return nibble - 8;
}

static size_t q4bytes_for(int rows, int cols) {
    return ((size_t)rows * (size_t)cols + 1) / 2;
}

static void matmul_q4(float* xout, float* x, const unsigned char* q,
                      const float* row_scales, int n, int d) {
    int i, j;
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        size_t row_base = (size_t)i * (size_t)n;
        for (j = 0; j < n; j++) {
            val += (float)qvalue_at_q4(q, row_base + (size_t)j) * x[j];
        }
        xout[i] = val * row_scales[i];
    }
}

static void matmul_q4g(float* xout, float* x,
                       const float* group_scales, const unsigned char* q,
                       int n, int d) {
    int groups_per_row = n / Q4_GROUP_SIZE;
    int i, g, j;
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        size_t row_base = (size_t)i * (size_t)n;
        for (g = 0; g < groups_per_row; g++) {
            float gs = group_scales[i * groups_per_row + g];
            float gval = 0.0f;
            int base = g * Q4_GROUP_SIZE;
            for (j = 0; j < Q4_GROUP_SIZE; j++) {
                gval += (float)qvalue_at_q4(q, row_base + (size_t)(base + j)) * x[base + j];
            }
            val += gval * gs;
        }
        xout[i] = val;
    }
}

static void q_embedding_q4(float* x, const unsigned char* q, const float* scales,
                           int vocab, int dim, int token) {
    size_t row_base = (size_t)token * (size_t)dim;
    float scale = scales[token];
    int j;
    for (j = 0; j < dim; j++) {
        x[j] = (float)qvalue_at_q4(q, row_base + (size_t)j) * scale;
    }
}

static void rmsnorm(float* o, float* x, float* weight, int size) {
    float ss = 0.0f;
    int j;
    for (j = 0; j < size; j++) ss += x[j] * x[j];
    ss = ss / size + 1e-5f;
    ss = 1.0f / sqrtf(ss);
    for (j = 0; j < size; j++) o[j] = weight[j] * (ss * x[j]);
}

static void softmax(float* x, int size) {
    float max_val = x[0];
    float sum;
    int i;
    for (i = 1; i < size; i++) if (x[i] > max_val) max_val = x[i];
    sum = 0.0f;
    for (i = 0; i < size; i++) { x[i] = expf(x[i] - max_val); sum += x[i]; }
    for (i = 0; i < size; i++) x[i] /= sum;
}

static uint32_t read_u32(FILE* f) {
    uint32_t v;
    fread(&v, 4, 1, f);
    return v;
}

static int32_t read_i32(FILE* f) {
    int32_t v;
    fread(&v, 4, 1, f);
    return v;
}

int main(int argc, char** argv) {
    const char* bnet_path = "cd_rom/DATA/LLM/tinyllama-110M-q4.bnet";
    FILE* f;
    uint32_t magic, version, quant_type, flags, freq_blocks;
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len;
    int kv_dim, head_size, kv_mul;
    int shared;
    size_t groups_per_dim, groups_per_hidden;

    float *tok_scales, *rms_att, *rms_ffn, *rms_final;
    unsigned char *tok_packed;
    /* Per-layer streaming simulation: read one layer at a time */
    float *scale_buf, *x, *xb, *xb2, *q, *hb, *hb2;
    float *key_cache, *value_cache, *att, *logits;
    unsigned char *weight_buf;
    int l, h, i, t;

    if (argc > 1) bnet_path = argv[1];
    f = fopen(bnet_path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", bnet_path); return 1; }

    /* Read header */
    magic = read_u32(f);
    version = read_u32(f);
    quant_type = read_u32(f);
    flags = read_u32(f);
    freq_blocks = read_u32(f);
    dim = read_i32(f);
    hidden_dim = read_i32(f);
    n_layers = read_i32(f);
    n_heads = read_i32(f);
    n_kv_heads = read_i32(f);
    vocab_size = read_i32(f);
    seq_len = read_i32(f);
    shared = (flags & 1) ? 1 : 0;
    kv_dim = dim * n_kv_heads / n_heads;
    head_size = dim / n_heads;
    kv_mul = n_heads / n_kv_heads;
    groups_per_dim = dim / Q4_GROUP_SIZE;
    groups_per_hidden = hidden_dim / Q4_GROUP_SIZE;

    printf("BNET: magic=%08X qt=%d dim=%d hid=%d layers=%d heads=%d kv=%d vocab=%d seq=%d shared=%d\n",
           magic, quant_type, dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len, shared);

    if (quant_type != 4) { fprintf(stderr, "Not Q4\n"); return 1; }
    if (seq_len > 128) seq_len = 128;

    /* Read token embedding */
    tok_scales = (float*)malloc(vocab_size * sizeof(float));
    fread(tok_scales, sizeof(float), vocab_size, f);
    tok_packed = (unsigned char*)malloc(q4bytes_for(vocab_size, dim));
    fread(tok_packed, 1, q4bytes_for(vocab_size, dim), f);

    /* Read rms_att */
    rms_att = (float*)malloc(n_layers * dim * sizeof(float));
    fread(rms_att, sizeof(float), n_layers * dim, f);

    /* Record file positions for streamed matrices */
    long off_wq_scales = ftell(f);
    size_t layer_wq_scales = dim * groups_per_dim * sizeof(float);
    fseek(f, n_layers * layer_wq_scales, SEEK_CUR);
    long off_wq_packed = ftell(f);
    size_t layer_wq_packed = q4bytes_for(dim, dim);
    fseek(f, n_layers * layer_wq_packed, SEEK_CUR);

    long off_wk_scales = ftell(f);
    size_t layer_wk_scales = kv_dim * groups_per_dim * sizeof(float);
    fseek(f, n_layers * layer_wk_scales, SEEK_CUR);
    long off_wk_packed = ftell(f);
    size_t layer_wk_packed = q4bytes_for(kv_dim, dim);
    fseek(f, n_layers * layer_wk_packed, SEEK_CUR);

    long off_wv_scales = ftell(f);
    size_t layer_wv_scales = kv_dim * groups_per_dim * sizeof(float);
    fseek(f, n_layers * layer_wv_scales, SEEK_CUR);
    long off_wv_packed = ftell(f);
    size_t layer_wv_packed = q4bytes_for(kv_dim, dim);
    fseek(f, n_layers * layer_wv_packed, SEEK_CUR);

    long off_wo_scales = ftell(f);
    size_t layer_wo_scales = dim * groups_per_dim * sizeof(float);
    fseek(f, n_layers * layer_wo_scales, SEEK_CUR);
    long off_wo_packed = ftell(f);
    size_t layer_wo_packed = q4bytes_for(dim, dim);
    fseek(f, n_layers * layer_wo_packed, SEEK_CUR);

    /* rms_ffn */
    rms_ffn = (float*)malloc(n_layers * dim * sizeof(float));
    fread(rms_ffn, sizeof(float), n_layers * dim, f);

    long off_w1_scales = ftell(f);
    size_t layer_w1_scales = hidden_dim * groups_per_dim * sizeof(float);
    fseek(f, n_layers * layer_w1_scales, SEEK_CUR);
    long off_w1_packed = ftell(f);
    size_t layer_w1_packed = q4bytes_for(hidden_dim, dim);
    fseek(f, n_layers * layer_w1_packed, SEEK_CUR);

    long off_w2_scales = ftell(f);
    size_t layer_w2_scales = dim * groups_per_hidden * sizeof(float);
    fseek(f, n_layers * layer_w2_scales, SEEK_CUR);
    long off_w2_packed = ftell(f);
    size_t layer_w2_packed = q4bytes_for(dim, hidden_dim);
    fseek(f, n_layers * layer_w2_packed, SEEK_CUR);

    long off_w3_scales = ftell(f);
    size_t layer_w3_scales = hidden_dim * groups_per_dim * sizeof(float);
    fseek(f, n_layers * layer_w3_scales, SEEK_CUR);
    long off_w3_packed = ftell(f);
    size_t layer_w3_packed = q4bytes_for(hidden_dim, dim);
    fseek(f, n_layers * layer_w3_packed, SEEK_CUR);

    /* rms_final */
    rms_final = (float*)malloc(dim * sizeof(float));
    fread(rms_final, sizeof(float), dim, f);

    printf("File offsets: wq_s=%ld wq_p=%ld rms_ffn_end=%ld rms_final_end=%ld\n",
           off_wq_scales, off_wq_packed, off_w3_packed + (long)(n_layers * layer_w3_packed),
           ftell(f));

    /* Allocate streaming buffers */
    size_t max_packed = layer_w1_packed;
    if (layer_w2_packed > max_packed) max_packed = layer_w2_packed;
    size_t max_scales = layer_w1_scales;
    if (layer_w2_scales > max_scales) max_scales = layer_w2_scales;

    scale_buf = (float*)malloc(max_scales);
    weight_buf = (unsigned char*)malloc(max_packed);

    /* Allocate RunState */
    x = (float*)calloc(dim, sizeof(float));
    xb = (float*)calloc(dim, sizeof(float));
    xb2 = (float*)calloc(dim, sizeof(float));
    q = (float*)calloc(dim, sizeof(float));
    hb = (float*)calloc(hidden_dim, sizeof(float));
    hb2 = (float*)calloc(hidden_dim, sizeof(float));
    key_cache = (float*)calloc(n_layers * seq_len * kv_dim, sizeof(float));
    value_cache = (float*)calloc(n_layers * seq_len * kv_dim, sizeof(float));
    att = (float*)calloc(n_heads * seq_len, sizeof(float));
    logits = (float*)calloc(vocab_size, sizeof(float));

    /* === Forward pass for BOS (token=1) at pos=0 === */
    int token = 1;
    int pos = 0;

    q_embedding_q4(x, tok_packed, tok_scales, vocab_size, dim, token);
    printf("emb[0..7]: %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
           x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);

    for (l = 0; l < n_layers; l++) {
        int loff = l * seq_len * kv_dim;
        float* sk = key_cache + loff + pos * kv_dim;
        float* sv = value_cache + loff + pos * kv_dim;

        rmsnorm(xb, x, rms_att + l * dim, dim);
        if (l == 0) {
            printf("rms0[0..7]: %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
                   xb[0], xb[1], xb[2], xb[3], xb[4], xb[5], xb[6], xb[7]);
        }

        /* wq */
        fseek(f, off_wq_scales + l * layer_wq_scales, SEEK_SET);
        fread(scale_buf, 1, layer_wq_scales, f);
        fseek(f, off_wq_packed + l * layer_wq_packed, SEEK_SET);
        fread(weight_buf, 1, layer_wq_packed, f);
        matmul_q4g(q, xb, scale_buf, weight_buf, dim, dim);
        if (l == 0) {
            printf("wq0[0..3]: %.6f %.6f %.6f %.6f\n", q[0], q[1], q[2], q[3]);
        }

        /* wk */
        fseek(f, off_wk_scales + l * layer_wk_scales, SEEK_SET);
        fread(scale_buf, 1, layer_wk_scales, f);
        fseek(f, off_wk_packed + l * layer_wk_packed, SEEK_SET);
        fread(weight_buf, 1, layer_wk_packed, f);
        matmul_q4g(sk, xb, scale_buf, weight_buf, dim, kv_dim);

        /* wv */
        fseek(f, off_wv_scales + l * layer_wv_scales, SEEK_SET);
        fread(scale_buf, 1, layer_wv_scales, f);
        fseek(f, off_wv_packed + l * layer_wv_packed, SEEK_SET);
        fread(weight_buf, 1, layer_wv_packed, f);
        matmul_q4g(sv, xb, scale_buf, weight_buf, dim, kv_dim);

        /* RoPE */
        for (h = 0; h < n_heads; h++) {
            float* qh = q + h * head_size;
            for (i = 0; i < head_size; i += 2) {
                float freq = 1.0f / powf(10000.0f, (float)i / (float)head_size);
                float fcr = cosf((float)pos * freq);
                float fci = sinf((float)pos * freq);
                float v0 = qh[i], v1 = qh[i+1];
                qh[i]   = v0 * fcr - v1 * fci;
                qh[i+1] = v0 * fci + v1 * fcr;
            }
        }
        for (h = 0; h < n_kv_heads; h++) {
            float* kh = sk + h * head_size;
            for (i = 0; i < head_size; i += 2) {
                float freq = 1.0f / powf(10000.0f, (float)i / (float)head_size);
                float fcr = cosf((float)pos * freq);
                float fci = sinf((float)pos * freq);
                float v0 = kh[i], v1 = kh[i+1];
                kh[i]   = v0 * fcr - v1 * fci;
                kh[i+1] = v0 * fci + v1 * fcr;
            }
        }

        /* Attention */
        for (h = 0; h < n_heads; h++) {
            float* qh = q + h * head_size;
            float* ah = att + h * seq_len;
            for (t = 0; t <= pos; t++) {
                float* k2 = key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                float score = 0.0f;
                for (i = 0; i < head_size; i++) score += qh[i] * k2[i];
                ah[t] = score / sqrtf((float)head_size);
            }
            softmax(ah, pos + 1);
            float* vv = xb + h * head_size;
            for (i = 0; i < head_size; i++) vv[i] = 0.0f;
            for (t = 0; t <= pos; t++) {
                float* v2 = value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                float a = ah[t];
                for (i = 0; i < head_size; i++) vv[i] += a * v2[i];
            }
        }

        /* wo */
        fseek(f, off_wo_scales + l * layer_wo_scales, SEEK_SET);
        fread(scale_buf, 1, layer_wo_scales, f);
        fseek(f, off_wo_packed + l * layer_wo_packed, SEEK_SET);
        fread(weight_buf, 1, layer_wo_packed, f);
        matmul_q4g(xb2, xb, scale_buf, weight_buf, dim, dim);
        for (i = 0; i < dim; i++) x[i] += xb2[i];

        /* FFN */
        rmsnorm(xb, x, rms_ffn + l * dim, dim);

        /* w1 */
        fseek(f, off_w1_scales + l * layer_w1_scales, SEEK_SET);
        fread(scale_buf, 1, layer_w1_scales, f);
        fseek(f, off_w1_packed + l * layer_w1_packed, SEEK_SET);
        fread(weight_buf, 1, layer_w1_packed, f);
        matmul_q4g(hb, xb, scale_buf, weight_buf, dim, hidden_dim);

        /* w3 */
        fseek(f, off_w3_scales + l * layer_w3_scales, SEEK_SET);
        fread(scale_buf, 1, layer_w3_scales, f);
        fseek(f, off_w3_packed + l * layer_w3_packed, SEEK_SET);
        fread(weight_buf, 1, layer_w3_packed, f);
        matmul_q4g(hb2, xb, scale_buf, weight_buf, dim, hidden_dim);

        /* SiLU + elementwise multiply */
        for (i = 0; i < hidden_dim; i++) {
            float val = hb[i];
            val = val * (1.0f / (1.0f + expf(-val)));
            hb[i] = val * hb2[i];
        }

        /* w2 */
        fseek(f, off_w2_scales + l * layer_w2_scales, SEEK_SET);
        fread(scale_buf, 1, layer_w2_scales, f);
        fseek(f, off_w2_packed + l * layer_w2_packed, SEEK_SET);
        fread(weight_buf, 1, layer_w2_packed, f);
        matmul_q4g(xb, hb, scale_buf, weight_buf, hidden_dim, dim);
        for (i = 0; i < dim; i++) x[i] += xb[i];

        if (l == 0) {
            printf("x_after_layer0[0..3]: %.6f %.6f %.6f %.6f\n", x[0], x[1], x[2], x[3]);
        }
    }

    /* Final rmsnorm + classifier */
    rmsnorm(x, x, rms_final, dim);
    matmul_q4(logits, x, tok_packed, tok_scales, dim, vocab_size);

    printf("logits[0..7]: %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
           logits[0], logits[1], logits[2], logits[3], logits[4], logits[5], logits[6], logits[7]);

    int best = 0;
    float best_val = logits[0];
    for (i = 1; i < vocab_size; i++) {
        if (logits[i] > best_val) { best_val = logits[i]; best = i; }
    }
    printf("argmax=%d val=%.4f\n", best, best_val);
    printf("Expected: argmax=9038, logits[0]=-14.9753, logits[1]=1.4822\n");

    fclose(f);
    return 0;
}
