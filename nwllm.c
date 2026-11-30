/* Moteur d'inférence du mini transformer. Aucune dépendance à libc/libm
 * (exp et 1/sqrt codés à la main) pour tourner sur la NumWorks. */
#include "nwllm.h"
#include "model.h"      /* poids int8 en flash (const) */

/* ---- RAM utilisée : activations + cache KV en int8 (~28 Ko pour L=3, CTX=64, D=64) ---- */
static float x[D], xn[D], q[D], k[D], v[D], ao[D], tmp[D], hb[HID], att[CTX], logits[V];
static int8_t kq[L][CTX][D], vq[L][CTX][D];
static float  ks[L][CTX],    vs[L][CTX];

static float my_exp(float a) {
    if (a < -80.f) return 0.f;
    if (a > 80.f)  a = 80.f;
    float t = a * 1.44269504f;                 /* exp(a) = 2^t */
    int n = (int)t;
    if (t < 0.f && (float)n != t) n--;         /* floor */
    float f = t - (float)n;                    /* f dans [0,1[ */
    float p = 1.f + f * (0.6931472f + f * (0.2402265f + f * (0.0555041f + f * (0.0096181f + f * 0.0013333f))));
    union { float f; uint32_t i; } u;
    u.i = (uint32_t)(n + 127) << 23;           /* 2^n */
    return p * u.f;
}

static float inv_sqrt(float a) {
    union { float f; uint32_t i; } u;
    u.f = a; u.i = 0x5f3759dfu - (u.i >> 1);
    float y = u.f;
    for (int i = 0; i < 3; i++) y = y * (1.5f - 0.5f * a * y * y);
    return y;
}

static void matvec(float *out, const int8_t *w, const float *s, const float *in, int n_out, int n_in) {
    for (int i = 0; i < n_out; i++) {
        const int8_t *r = w + i * n_in;
        float acc = 0.f;
        for (int j = 0; j < n_in; j++) acc += (float)r[j] * in[j];
        out[i] = acc * s[i];
    }
}

static void rmsnorm(float *o, const float *in, const float *g) {
    float ss = 0.f;
    for (int i = 0; i < D; i++) ss += in[i] * in[i];
    float inv = inv_sqrt(ss / D + 1e-5f);
    for (int i = 0; i < D; i++) o[i] = in[i] * inv * g[i];
}

static void quant_vec(int8_t *dst, float *scale, const float *src) {
    float m = 0.f;
    for (int i = 0; i < D; i++) { float a = src[i] < 0 ? -src[i] : src[i]; if (a > m) m = a; }
    float s = m / 127.f; if (s == 0.f) s = 1e-8f;
    float inv = 1.f / s;
    for (int i = 0; i < D; i++) {
        float r = src[i] * inv;
        int n = (int)(r + (r < 0 ? -0.5f : 0.5f));
        dst[i] = (int8_t)(n > 127 ? 127 : (n < -127 ? -127 : n));
    }
    *scale = s;
}

const float *llm_forward(int token, int pos) {
    for (int i = 0; i < D; i++)
        x[i] = (float)tok_q[token * D + i] * tok_s[token] + (float)pos_q[pos * D + i] * pos_s[pos];

    for (int l = 0; l < L; l++) {
        rmsnorm(xn, x, g1 + l * D);
        matvec(q, wq_q + l * D * D, wq_s + l * D, xn, D, D);
        matvec(k, wk_q + l * D * D, wk_s + l * D, xn, D, D);
        matvec(v, wv_q + l * D * D, wv_s + l * D, xn, D, D);
        quant_vec(kq[l][pos], &ks[l][pos], k);
        quant_vec(vq[l][pos], &vs[l][pos], v);

        const float scale = inv_sqrt((float)HD) ;   /* 1/sqrt(HD) */
        for (int h = 0; h < H; h++) {
            const int o = h * HD;
            float mx = -1e30f;
            for (int t = 0; t <= pos; t++) {
                float s = 0.f;
                for (int i = 0; i < HD; i++) s += q[o + i] * (float)kq[l][t][o + i];
                s *= ks[l][t] * scale;
                att[t] = s; if (s > mx) mx = s;
            }
            float sum = 0.f;
            for (int t = 0; t <= pos; t++) { att[t] = my_exp(att[t] - mx); sum += att[t]; }
            float inv = 1.f / sum;
            for (int i = 0; i < HD; i++) {
                float a = 0.f;
                for (int t = 0; t <= pos; t++) a += att[t] * vs[l][t] * (float)vq[l][t][o + i];
                ao[o + i] = a * inv;
            }
        }
        matvec(tmp, wo_q + l * D * D, wo_s + l * D, ao, D, D);
        for (int i = 0; i < D; i++) x[i] += tmp[i];

        rmsnorm(xn, x, g2 + l * D);
        matvec(hb, w1_q + l * HID * D, w1_s + l * HID, xn, HID, D);
        for (int i = 0; i < HID; i++) if (hb[i] < 0.f) hb[i] = 0.f;   /* ReLU */
        matvec(tmp, w2_q + l * D * HID, w2_s + l * D, hb, D, HID);
        for (int i = 0; i < D; i++) x[i] += tmp[i];
    }
    rmsnorm(xn, x, gf);
    matvec(logits, tok_q, tok_s, xn, V, D);       /* embedding partagé */
    return logits;
}

static uint32_t rng_next(uint32_t *s) {
    uint32_t a = *s; a ^= a << 13; a ^= a >> 17; a ^= a << 5; return *s = a;
}

int llm_sample(const float *lg, float temp, uint32_t *rng) {
    int best = 0;
    for (int i = 1; i < V; i++) if (lg[i] > lg[best]) best = i;
    if (temp <= 0.f) return best;
    float p[V], sum = 0.f;
    for (int i = 0; i < V; i++) { p[i] = my_exp((lg[i] - lg[best]) / temp); sum += p[i]; }
    float r = (float)(rng_next(rng) >> 8) / 16777216.f * sum;   /* [0,sum[ */
    for (int i = 0; i < V; i++) { r -= p[i]; if (r < 0.f) return i; }
    return best;
}

int llm_vocab_size(void) { return V; }
int llm_ctx(void)        { return CTX; }
char llm_char(int token) { return (char)vocab[token]; }
int llm_token_of(char c) { for (int i = 0; i < V; i++) if ((char)vocab[i] == c) return i; return -1; }
