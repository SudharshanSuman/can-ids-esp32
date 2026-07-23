// TinyLM-Guard on-device inference — public API.
//
// Runs the same decoder-only transformer as src/model/tinylm.py, but in int8
// weights (memory-mapped from flash) with float32 activations in static RAM.
// The whole forward pass is one translation unit (tinylm_infer.cpp) that
// #includes the exporter-generated headers; only this small API is exposed.
//
// Contract with the Python reference (must stay bit-compatible):
//   * a CAN frame is 9 tokens: [ID_token, b0..b7] (see candata.py);
//   * tlm_frame_nll() scores a length-SEQ_LEN token window whose LAST 9 tokens
//     are the frame being judged, returning the summed negative log-likelihood
//     of those 9 tokens given the preceding context — the anomaly signal.
#pragma once
#include <stdint.h>

// Map a raw 11-bit CAN arbitration id to its model token (UNK for unseen ids).
uint16_t tlm_id_token(uint16_t can_id);

// Pack a frame into its 9 tokens. `payload` must have >=8 bytes (zero-padded).
void tlm_encode_frame(uint16_t can_id, const uint8_t *payload, uint16_t out[9]);

// Summed NLL of the last 9 tokens of `window` (length TLM_SEQ_LEN) given the
// rest as causal context. Higher = more surprising = more likely an intrusion.
float tlm_frame_nll(const uint16_t *window);

// Per-ID block threshold for this frame's id (from calibrate.py), with the
// global threshold as fallback. Frame is flagged when nll > threshold.
float tlm_threshold_for(uint16_t can_id);
