// TinyLM-Guard firewall — ESP32 inline CAN gateway (Arduino-ESP32 framework).
//
// Topology (the whole point: nothing crosses except through us):
//     [OBD-II / external dongles]  <--MCP2515(SPI)-->  ESP32  <--TWAI-->  [ECU bus]
//
// Per frame arriving from the EXTERNAL side:
//   1. Stage-1 rule filter (rule_tables.h) — O(1), kills fuzz/unknown-id/flood.
//   2. Stage-2 TinyLM — semantic surprise vs. recent context (tinylm_infer).
//   3. Forward to the ECU bus ONLY if both pass. Prevention = don't-forward
//      (deterministic), not an error-frame race.
//
// MCP2515 is not wired yet, so the external side is compiled out by default and
// frames are injected over USB serial for bench testing (see README "bench
// mode"). Flip USE_MCP2515 to 1 once the module arrives.
//
// SAFETY: a production build MUST add a hardware fail-open bypass (relay shorting
// the two segments on watchdog reset / power loss) so a firmware fault can never
// strand the ECU bus. Not implemented here — bench prototype only.

#include <Arduino.h>
#include "driver/twai.h"
#include "tinylm_infer.h"
#include "tinylm_model.h"     // TLM_SEQ_LEN, TLM_FRAME_LEN
#include "rule_tables.h"      // RULE_TABLE, RULE_N_IDS, RULE_RATE_SLACK

#define USE_MCP2515 0         // set to 1 when the external-bus module is wired
#if USE_MCP2515
#include <mcp2515.h>          // autowp/mcp2515 (SPI); add to lib_deps
static MCP2515 mcp(5);        // CS pin
#endif

// ---- rule stage ------------------------------------------------------------
enum { OK = 0, R1_ID = 1, R2_DLC = 2, R3_RANGE = 3, R4_RATE = 4 };
static float last_ts[RULE_N_IDS];     // per-row last arrival (seconds)

static int rule_row(uint16_t id) {    // binary search: RULE_TABLE sorted by id
  int lo = 0, hi = RULE_N_IDS - 1;
  while (lo <= hi) {
    int m = (lo + hi) >> 1;
    if (RULE_TABLE[m].id == id) return m;
    (RULE_TABLE[m].id < id) ? (lo = m + 1) : (hi = m - 1);
  }
  return -1;
}

static int rule_check(uint16_t id, uint8_t dlc, const uint8_t *p, float ts) {
  int r = rule_row(id);
  if (r < 0) return R1_ID;
  const rule_row_t &row = RULE_TABLE[r];
  if (dlc != row.dlc) return R2_DLC;
  for (int i = 0; i < dlc && i < 8; i++)
    if (p[i] < row.bmin[i] || p[i] > row.bmax[i]) return R3_RANGE;
  if (row.min_gap > 0.0f && last_ts[r] > 0.0f) {
    if ((ts - last_ts[r]) < RULE_RATE_SLACK * row.min_gap) { last_ts[r] = ts; return R4_RATE; }
  }
  last_ts[r] = ts;
  return OK;
}

// ---- token ring: the last TLM_SEQ_LEN tokens, left-padded with PAD(0) -------
static uint16_t window[TLM_SEQ_LEN];

static void ring_push_frame(uint16_t id, const uint8_t *payload) {
  memmove(window, window + TLM_FRAME_LEN,
          (TLM_SEQ_LEN - TLM_FRAME_LEN) * sizeof(uint16_t));
  tlm_encode_frame(id, payload, window + (TLM_SEQ_LEN - TLM_FRAME_LEN));
}

// ---- ECU-side TX ----
static bool ecu_send(uint16_t id, uint8_t dlc, const uint8_t *p) {
  twai_message_t m = {};
  m.identifier = id; m.data_length_code = dlc;
  for (int i = 0; i < dlc; i++) m.data[i] = p[i];
  return twai_transmit(&m, pdMS_TO_TICKS(2)) == ESP_OK;
}

// ---- the firewall decision for one external-side frame ----
static void handle_frame(uint16_t id, uint8_t dlc, const uint8_t *p, float ts) {
  int r = rule_check(id, dlc, p, ts);
  if (r != OK) { Serial.printf("DROP rule=%d id=0x%03X\n", r, id); return; }

  ring_push_frame(id, p);
  float nll = tlm_frame_nll(window);
  float thr = tlm_threshold_for(id);
  if (nll > thr) {
    Serial.printf("DROP lm nll=%.1f>thr=%.1f id=0x%03X\n", nll, thr, id);
    return;
  }
  if (!ecu_send(id, dlc, p))
    Serial.printf("WARN ecu tx fail id=0x%03X\n", id);
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < RULE_N_IDS; i++) last_ts[i] = 0.0f;
  for (int i = 0; i < TLM_SEQ_LEN; i++) window[i] = 0;   // PAD

  // ECU-side TWAI (GPIO 21 TX / 22 RX here — match your transceiver wiring)
  twai_general_config_t g = TWAI_GENERAL_CONFIG_DEFAULT(
      GPIO_NUM_21, GPIO_NUM_22, TWAI_MODE_NORMAL);
  twai_timing_config_t tcfg = TWAI_TIMING_CONFIG_500KBITS();
  twai_filter_config_t f = TWAI_FILTER_CONFIG_ACCEPT_ALL();
  twai_driver_install(&g, &tcfg, &f);
  twai_start();

#if USE_MCP2515
  mcp.reset(); mcp.setBitrate(CAN_500KBPS, MCP_8MHZ); mcp.setNormalMode();
#endif
  Serial.println("TinyLM-Guard ready");
}

void loop() {
#if USE_MCP2515
  struct can_frame fr;
  if (mcp.readMessage(&fr) == MCP2515::ERROR_OK)
    handle_frame(fr.can_id, fr.can_dlc, fr.data, millis() / 1000.0f);
#else
  // Bench mode: read frames injected over serial as "ID dlc b0..b7" hex lines.
  static char line[64]; static int n = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || n >= 63) {
      line[n] = 0; n = 0;
      unsigned id, dlc, b[8] = {0};
      int got = sscanf(line, "%x %u %x %x %x %x %x %x %x %x", &id, &dlc,
                       &b[0], &b[1], &b[2], &b[3], &b[4], &b[5], &b[6], &b[7]);
      if (got >= 2) {
        uint8_t p[8]; for (int i = 0; i < 8; i++) p[i] = (uint8_t)b[i];
        handle_frame((uint16_t)id, (uint8_t)dlc, p, millis() / 1000.0f);
      }
    } else line[n++] = c;
  }
#endif
}
