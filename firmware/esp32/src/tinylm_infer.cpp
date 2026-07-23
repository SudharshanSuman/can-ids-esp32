// TinyLM-Guard on-device forward pass (int8 weights, float32 activations).
//
// Mirrors src/model/tinylm.py exactly:
//   x = tok_emb[token] + pos_emb[t] + slot_emb[t % 9]
//   per block: pre-norm -> causal MHA -> residual -> pre-norm -> GELU MLP -> residual
//   final LayerNorm, then tied head (logits = x . tok_emb) at the 9 predictor
//   positions; NLL = -log_softmax(logits)[target].
//
// int8 weights are read straight from flash and reconstructed as (q * scale) on
// the fly, so only the activation buffers below live in RAM. Those buffers are
// what src/search/budget.py sizes against MODEL_RAM_BUDGET.
//
// NOTE: this compiles only AFTER the exporter has produced the two headers:
//   python src/export/export_int8.py --dataset road
// It is untested on hardware — validate numerically against eval_lm.py before
// trusting it (see firmware/esp32/README.md, "parity check").

#include "tinylm_infer.h"
#include "tinylm_model.h"     // generated: dims + int8 weights + float bias/norm
#include "tinylm_vocab.h"     // generated: id LUT + per-id threshold table
#include <math.h>
#include <string.h>

// ---- per-layer weight pointer tables (arrays are named blocks_<i>_...) ------
#if   TLM_N_LAYERS == 1
#  define FOR_LAYERS(M) M(0)
#elif TLM_N_LAYERS == 2
#  define FOR_LAYERS(M) M(0), M(1)
#elif TLM_N_LAYERS == 3
#  define FOR_LAYERS(M) M(0), M(1), M(2)
#elif TLM_N_LAYERS == 4
#  define FOR_LAYERS(M) M(0), M(1), M(2), M(3)
#else
#  error "add more layers to FOR_LAYERS in tinylm_infer.cpp"
#endif

#define P_LN1W(i)  blocks_##i##_ln1_weight
#define P_LN1B(i)  blocks_##i##_ln1_bias
#define P_LN2W(i)  blocks_##i##_ln2_weight
#define P_LN2B(i)  blocks_##i##_ln2_bias
#define P_INW(i)   blocks_##i##_attn_in_proj_weight
#define P_INB(i)   blocks_##i##_attn_in_proj_bias
#define P_INS(i)   blocks_##i##_attn_in_proj_weight_scale
#define P_OUTW(i)  blocks_##i##_attn_out_proj_weight
#define P_OUTB(i)  blocks_##i##_attn_out_proj_bias
#define P_OUTS(i)  blocks_##i##_attn_out_proj_weight_scale
#define P_M0W(i)   blocks_##i##_mlp_0_weight
#define P_M0B(i)   blocks_##i##_mlp_0_bias
#define P_M0S(i)   blocks_##i##_mlp_0_weight_scale
#define P_M2W(i)   blocks_##i##_mlp_2_weight
#define P_M2B(i)   blocks_##i##_mlp_2_bias
#define P_M2S(i)   blocks_##i##_mlp_2_weight_scale

static const float *const LN1W[] = {FOR_LAYERS(P_LN1W)};
static const float *const LN1B[] = {FOR_LAYERS(P_LN1B)};
static const float *const LN2W[] = {FOR_LAYERS(P_LN2W)};
static const float *const LN2B[] = {FOR_LAYERS(P_LN2B)};
static const int8_t *const INW[] = {FOR_LAYERS(P_INW)};
static const float *const INB[] = {FOR_LAYERS(P_INB)};
static const float INS[] = {FOR_LAYERS(P_INS)};
static const int8_t *const OUTW[] = {FOR_LAYERS(P_OUTW)};
static const float *const OUTB[] = {FOR_LAYERS(P_OUTB)};
static const float OUTS[] = {FOR_LAYERS(P_OUTS)};
static const int8_t *const M0W[] = {FOR_LAYERS(P_M0W)};
static const float *const M0B[] = {FOR_LAYERS(P_M0B)};
static const float M0S[] = {FOR_LAYERS(P_M0S)};
static const int8_t *const M2W[] = {FOR_LAYERS(P_M2W)};
static const float *const M2B[] = {FOR_LAYERS(P_M2B)};
static const float M2S[] = {FOR_LAYERS(P_M2S)};

// ---- static activation buffers (the RAM the budget model accounts for) ------
#define D   TLM_D_MODEL
#define S   TLM_SEQ_LEN
#define DFF TLM_D_FF
static float X[S * D];      // residual stream
static float H[S * D];      // pre-norm scratch
static float K[S * D];      // key cache (current layer)
static float V[S * D];      // value cache (current layer)
static float Qv[D];         // one query row
static float attn[S];       // one attention-score row
static float ff[DFF];       // MLP hidden
static float logit[TLM_VOCAB_SIZE];

static inline float gelu(float x) {          // matches nn.GELU (exact erf form)
  return 0.5f * x * (1.0f + erff(x * 0.70710678f));
}

// y[o] = bias[o] + scale * sum_i w[o*in+i]*x[i]   (PyTorch Linear: w is [out,in])
static void linear_i8(const int8_t *w, float scale, const float *bias,
                      const float *x, float *y, int out_dim, int in_dim) {
  for (int o = 0; o < out_dim; o++) {
    const int8_t *wr = w + (long)o * in_dim;
    float acc = 0.0f;
    for (int i = 0; i < in_dim; i++) acc += (float)wr[i] * x[i];
    y[o] = (bias ? bias[o] : 0.0f) + scale * acc;
  }
}

static void layernorm(const float *x, const float *g, const float *b, float *y) {
  float mean = 0.0f;
  for (int i = 0; i < D; i++) mean += x[i];
  mean /= D;
  float var = 0.0f;
  for (int i = 0; i < D; i++) { float d = x[i] - mean; var += d * d; }
  var /= D;
  float inv = 1.0f / sqrtf(var + 1e-5f);
  for (int i = 0; i < D; i++) y[i] = (x[i] - mean) * inv * g[i] + b[i];
}

uint16_t tlm_id_token(uint16_t can_id) {
  if (can_id > TLM_MAX_CAN_ID) return TLM_UNK_ID;
  return TLM_ID_LUT[can_id];
}

void tlm_encode_frame(uint16_t can_id, const uint8_t *payload, uint16_t out[9]) {
  out[0] = tlm_id_token(can_id);
  for (int i = 0; i < 8; i++) out[1 + i] = 3 + payload[i];   // BYTE_OFFSET = 3
}

float tlm_threshold_for(uint16_t can_id) {
  uint16_t tok = tlm_id_token(can_id);
  if (tok == TLM_UNK_ID) return TLM_GLOBAL_THRESHOLD;
  int rank = tok - TLM_ID_OFFSET;
  if (rank < 0 || rank >= TLM_N_IDS) return TLM_GLOBAL_THRESHOLD;
  return TLM_ID_THRESHOLD[rank];
}

// embedding row = int8 * scale
static inline float emb(const int8_t *tbl, float scale, int row, int i) {
  return (float)tbl[(long)row * D + i] * scale;
}

float tlm_frame_nll(const uint16_t *window) {
  const int HD = TLM_D_HEAD, NH = TLM_N_HEADS;
  const float rsqrt_hd = 1.0f / sqrtf((float)HD);

  // 1) embed: tok (int8) + pos (int8) + slot (float)
  for (int t = 0; t < S; t++) {
    uint16_t tok = window[t];
    for (int i = 0; i < D; i++)
      X[t * D + i] = emb(tok_weight, tok_weight_scale, tok, i)
                   + emb(pos_weight, pos_weight_scale, t, i)
                   + slot_weight[(t % TLM_FRAME_LEN) * D + i];
  }

  // 2) transformer blocks
  for (int L = 0; L < TLM_N_LAYERS; L++) {
    // pre-norm -> project all positions to K,V (Q done per-query below)
    for (int t = 0; t < S; t++) {
      layernorm(&X[t * D], LN1W[L], LN1B[L], &H[t * D]);
      // in_proj rows: [0,D)=Q, [D,2D)=K, [2D,3D)=V
      linear_i8(INW[L] + (long)D * D, INS[L], INB[L] + D, &H[t * D],
                &K[t * D], D, D);
      linear_i8(INW[L] + (long)2 * D * D, INS[L], INB[L] + 2 * D, &H[t * D],
                &V[t * D], D, D);
    }
    // causal attention, per query position t (streaming softmax over keys<=t)
    for (int t = 0; t < S; t++) {
      linear_i8(INW[L], INS[L], INB[L], &H[t * D], Qv, D, D);   // Q for pos t
      float outrow[D];
      for (int h = 0; h < NH; h++) {
        const int off = h * HD;
        float mx = -1e30f;
        for (int j = 0; j <= t; j++) {
          float s = 0.0f;
          for (int c = 0; c < HD; c++) s += Qv[off + c] * K[j * D + off + c];
          s *= rsqrt_hd; attn[j] = s; if (s > mx) mx = s;
        }
        float sum = 0.0f;
        for (int j = 0; j <= t; j++) { attn[j] = expf(attn[j] - mx); sum += attn[j]; }
        float invsum = 1.0f / sum;
        for (int c = 0; c < HD; c++) {
          float acc = 0.0f;
          for (int j = 0; j <= t; j++) acc += attn[j] * V[j * D + off + c];
          outrow[off + c] = acc * invsum;
        }
      }
      // out_proj + residual (write back into X[t])
      float proj[D];
      linear_i8(OUTW[L], OUTS[L], OUTB[L], outrow, proj, D, D);
      for (int i = 0; i < D; i++) X[t * D + i] += proj[i];
    }
    // MLP (per position): X += W2(GELU(W1(LN2(x))))
    for (int t = 0; t < S; t++) {
      layernorm(&X[t * D], LN2W[L], LN2B[L], &H[t * D]);
      linear_i8(M0W[L], M0S[L], M0B[L], &H[t * D], ff, DFF, D);
      for (int i = 0; i < DFF; i++) ff[i] = gelu(ff[i]);
      float y[D];
      linear_i8(M2W[L], M2S[L], M2B[L], ff, y, D, DFF);
      for (int i = 0; i < D; i++) X[t * D + i] += y[i];
    }
  }

  // 3) final norm + tied head at the 9 predictor positions, sum the NLL.
  // token at position p is predicted from hidden at position p-1.
  float total = 0.0f;
  for (int k = 0; k < TLM_FRAME_LEN; k++) {
    int tgt_pos = S - TLM_FRAME_LEN + k;     // position of the target token
    int pred_pos = tgt_pos - 1;              // predictor hidden state
    uint16_t target = window[tgt_pos];
    float xf[D];
    layernorm(&X[pred_pos * D], ln_f_weight, ln_f_bias, xf);
    // logits = xf . tok_emb[v] (tied head, no bias); log_softmax; take target
    float mx = -1e30f;
    for (int v = 0; v < TLM_VOCAB_SIZE; v++) {
      float acc = 0.0f;
      for (int i = 0; i < D; i++) acc += xf[i] * emb(tok_weight, tok_weight_scale, v, i);
      logit[v] = acc; if (acc > mx) mx = acc;
    }
    float sum = 0.0f;
    for (int v = 0; v < TLM_VOCAB_SIZE; v++) sum += expf(logit[v] - mx);
    total += -(logit[target] - mx - logf(sum));   // -log_softmax[target]
  }
  return total;
}
