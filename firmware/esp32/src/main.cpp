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
// TEST MODES — use these to validate everything BEFORE the SN65HVD230 (ECU-side
// transceiver) arrives. Neither needs the transceiver:
//
//   MCP2515_TEST_LOOPBACK 1  MCP2515 echoes its own TX back to its own RX,
//                            entirely internal to the chip over SPI — exercises
//                            real SPI comms + rule filter + TinyLM on a REAL
//                            piece of hardware (not just the serial-bypass
//                            path), with zero CAN bus required.
//   TWAI_SELF_TEST        1  ESP32's TWAI in TWAI_MODE_NO_ACK — does not require
//                            another node's ACK bit, so it works with just a
//                            JUMPER WIRE from GPIO21 (TX) to GPIO22 (RX) and NO
//                            transceiver at all. This validates the actual
//                            ecu_send()/twai_transmit() forwarding step.
//
// Together these let you exercise the ENTIRE pipeline (SPI, rule filter,
// TinyLM, and the forward decision) with just the ESP32 + MCP2515 you already
// have. Set both to 0 and wire the real transceiver for the true two-bus
// gateway once the SN65HVD230 arrives — that's the only piece these modes
// can't substitute for (they don't need the transceiver, but they also can't
// prove physical segment isolation on a real external bus).
#define MCP2515_TEST_LOOPBACK 1
#define TWAI_SELF_TEST 1

#include <Arduino.h>
#include "driver/twai.h"
#include "tinylm_infer.h"
#include "tinylm_model.h"     // TLM_SEQ_LEN, TLM_FRAME_LEN
#include "rule_tables.h"      // RULE_TABLE, RULE_N_IDS, RULE_RATE_SLACK

#define USE_MCP2515 1         // set to 1 when the external-bus module is wired

// SPI clock for the MCP2515 link. The library default is 10 MHz, which a
// BSS138 MOSFET level shifter CANNOT do: it pulls low hard through the FET but
// rising edges depend on a weak ~10k pull-up charging line capacitance, so
// those boards are good for roughly 100-400 kHz (they're built for I2C). Too
// fast = no clean rising edge = "not responding" even with perfect wiring.
// 400 kHz is a safe starting point through a shifter; raise it later (or go
// back to the 10 MHz default) if the MCP2515 is ever driven directly by a
// 5V-logic host without a shifter in between.
#define MCP_SPI_CLOCK 400000UL

#if USE_MCP2515
#include <SPI.h>
#include <mcp2515.h>          // autowp/mcp2515 (SPI); add to lib_deps
static MCP2515 *mcp = nullptr;  // constructed in setup(), NOT globally (see comment above)
static bool mcp_ok = false;   // set in setup(); guards mcp calls in loop()
#endif

// ---- rule stage ------------------------------------------------------------
enum { RULE_OK = 0, R1_ID = 1, R2_DLC = 2, R3_RANGE = 3, R4_RATE = 4 };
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
  return RULE_OK;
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
  if (r != RULE_OK) { Serial.printf("DROP rule=%d id=0x%03X\n", r, id); return; }

  ring_push_frame(id, p);
  unsigned long t0 = micros();
  float nll = tlm_frame_nll(window);
  unsigned long infer_us = micros() - t0;      // real on-device inference cost
  float thr = tlm_threshold_for(id);
  if (nll > thr) {
    Serial.printf("DROP lm nll=%.1f>thr=%.1f id=0x%03X (%lu us)\n",
                 nll, thr, id, infer_us);
    return;
  }
  if (ecu_send(id, dlc, p))
    Serial.printf("FWD nll=%.1f<=thr=%.1f id=0x%03X (%lu us)\n",
                 nll, thr, id, infer_us);
  else
    Serial.printf("WARN ecu tx fail id=0x%03X (%lu us)\n", id, infer_us);
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < RULE_N_IDS; i++) last_ts[i] = 0.0f;
  for (int i = 0; i < TLM_SEQ_LEN; i++) window[i] = 0;   // PAD

#if TWAI_SELF_TEST
  // Raw transceiver probe: toggle TXD (GPIO21) directly as plain GPIO and read
  // RXD (GPIO22) directly, entirely bypassing the TWAI peripheral/CAN protocol
  // (bit timing, arbitration, ACK, bus-off, etc.). This only tests whether the
  // SN65HVD230 relays a digital level from D to R at all -- same "go to the
  // lowest level" approach that found the real MCP2515 issue earlier. Must run
  // BEFORE twai_driver_install() below takes ownership of these pins.
  pinMode(21, OUTPUT);
  pinMode(22, INPUT);
  Serial.println("Raw transceiver probe: toggling TXD(GPIO21), reading RXD(GPIO22)");
  for (int i = 0; i < 5; i++) {
    digitalWrite(21, LOW);  delayMicroseconds(100);
    int rx_low = digitalRead(22);
    digitalWrite(21, HIGH); delayMicroseconds(100);
    int rx_high = digitalRead(22);
    Serial.printf("  TXD=LOW -> RXD=%d   TXD=HIGH -> RXD=%d  (want 0 then 1)\n",
                 rx_low, rx_high);
  }
  digitalWrite(21, HIGH);   // leave idle/recessive before TWAI takes over
#endif

  // ECU-side TWAI (GPIO 21 TX / 22 RX here — match your transceiver wiring)
#if TWAI_SELF_TEST
  Serial.println("TWAI_SELF_TEST=1 -> jumper GPIO21(TX) to GPIO22(RX) directly; "
                 "no transceiver needed for this mode.");
  twai_general_config_t g = TWAI_GENERAL_CONFIG_DEFAULT(
      GPIO_NUM_21, GPIO_NUM_22, TWAI_MODE_NO_ACK);
#else
  twai_general_config_t g = TWAI_GENERAL_CONFIG_DEFAULT(
      GPIO_NUM_21, GPIO_NUM_22, TWAI_MODE_NORMAL);
#endif
  // 25K was tried during self-test diagnosis to rule out a speed/signal-
  // integrity cause for twai_echo_test's failure -- no change at 25K, so
  // that wasn't it (see docs/ARCHITECTURE.md or git history for the full
  // diagnosis). Reverted to 500K to match a real vehicle bus.
  twai_timing_config_t tcfg = TWAI_TIMING_CONFIG_500KBITS();
  twai_filter_config_t f = TWAI_FILTER_CONFIG_ACCEPT_ALL();
  twai_driver_install(&g, &tcfg, &f);
  twai_start();

#if USE_MCP2515
  // Construct HERE, inside setup() -- NOT as a global object. The MCP2515
  // constructor calls SPI.begin() internally; a `static MCP2515 mcp(5);` at
  // file scope would run that during C++ static initialization, BEFORE the
  // ESP32 Arduino runtime finishes booting the chip (clocks/GPIO matrix) --
  // a well-known ESP32 pitfall where early hardware access silently doesn't
  // work, indistinguishable from a real wiring fault. This was the actual
  // root cause of "MCP2515 not responding" with objectively correct wiring.
  mcp = new MCP2515(5, MCP_SPI_CLOCK);   // slow clock: see MCP_SPI_CLOCK note
  SPI.begin();          // VSPI defaults: SCK=18, MISO=19, MOSI=23 (CS is separate: GPIO5)

  // Raw diagnostic: read CANSTAT (0x0E) directly, bypassing the library, to
  // tell a real wiring fault apart from a library-level issue. Right after
  // power-on the chip is always in Configuration mode, so a correctly wired
  // chip reads back 0x80 here BEFORE any reset()/setMode() calls.
  pinMode(5, OUTPUT); digitalWrite(5, HIGH);
  SPI.beginTransaction(SPISettings(MCP_SPI_CLOCK, MSBFIRST, SPI_MODE0));
  digitalWrite(5, LOW);
  SPI.transfer(0xC0);            // RESET instruction first -- the chip is not
  digitalWrite(5, HIGH);         // guaranteed to answer reliably before this
  SPI.endTransaction();
  delay(20);                     // settle (datasheet reset delay)
  SPI.beginTransaction(SPISettings(MCP_SPI_CLOCK, MSBFIRST, SPI_MODE0));
  digitalWrite(5, LOW);
  SPI.transfer(0x03);            // READ instruction
  SPI.transfer(0x0E);            // CANSTAT address
  uint8_t canstat_probe = SPI.transfer(0x00);
  digitalWrite(5, HIGH);
  SPI.endTransaction();
  Serial.printf("raw CANSTAT probe = 0x%02X (0x80 = wiring OK, 0x00/0xFF = "
               "MISO stuck low/high -> check wiring/power)\n", canstat_probe);

  mcp_ok = (mcp->reset() == MCP2515::ERROR_OK) &&
          (mcp->setBitrate(CAN_500KBPS, MCP_8MHZ) == MCP2515::ERROR_OK);
#if MCP2515_TEST_LOOPBACK
  if (mcp_ok) mcp_ok = (mcp->setLoopbackMode() == MCP2515::ERROR_OK);
  Serial.println(mcp_ok ? "MCP2515: LOOPBACK test mode OK (no CAN bus needed)"
                        : "MCP2515: not responding (check SPI wiring)");
#else
  if (mcp_ok) mcp_ok = (mcp->setNormalMode() == MCP2515::ERROR_OK);
  Serial.println(mcp_ok ? "MCP2515: NORMAL mode OK"
                        : "MCP2515: not responding (check SPI wiring)");
#endif
#endif
  Serial.println("TinyLM-Guard ready. Inject test frames: ID dlc b0..b7 (hex)");
}

#if TWAI_SELF_TEST
// Sends a test frame every 1s and checks whether it's received back. With a
// real SN65HVD230 wired (no GPIO jumper), a single powered transceiver on an
// otherwise-quiet bus naturally reflects its own driven bus state back to its
// own RX pin -- so a PASS here means the frame genuinely round-tripped through
// the transceiver's analog electronics (CANH/CANL), not just ESP32 GPIO wires.
// TWAI_MODE_NO_ACK (already set) is what allows this to succeed with no other
// node present to supply the CAN protocol's ACK bit.
static void twai_echo_test() {
  static unsigned long last = 0;
  if (millis() - last < 1000) return;
  last = millis();

  // Auto-recover from bus-off (e.g. from an unterminated CANH/CANL during a
  // single-node self-test) so repeated test cycles don't need a manual reset.
  twai_status_info_t st;
  if (twai_get_status_info(&st) == ESP_OK && st.state == TWAI_STATE_BUS_OFF) {
    Serial.println("TWAI: BUS-OFF detected -- initiating recovery "
                   "(check CANH/CANL termination: needs a 120ohm resistor "
                   "across them for a single-node self-test)");
    twai_initiate_recovery();
    delay(200);
    twai_start();
    return;
  }

  twai_message_t tx = {};
  tx.identifier = 0x123; tx.data_length_code = 2;
  tx.data[0] = 0xAA; tx.data[1] = 0x55;
  esp_err_t tx_err = twai_transmit(&tx, pdMS_TO_TICKS(20));

  twai_message_t rx;
  esp_err_t rx_err = twai_receive(&rx, pdMS_TO_TICKS(100));

  if (tx_err == ESP_OK && rx_err == ESP_OK &&
      rx.identifier == tx.identifier && rx.data[0] == tx.data[0] &&
      rx.data[1] == tx.data[1]) {
    Serial.printf("TWAI self-test: PASS -- echoed id=0x%03X data=%02X %02X "
                 "(signal transferred through the transceiver)\n",
                 rx.identifier, rx.data[0], rx.data[1]);
  } else {
    Serial.printf("TWAI self-test: FAIL tx_err=%d rx_err=%d (no echo -- "
                 "check SN65HVD230 wiring/power)\n", tx_err, rx_err);
  }
}
#endif

void loop() {
#if TWAI_SELF_TEST
  twai_echo_test();
#endif
#if USE_MCP2515
  if (mcp_ok) {
    struct can_frame fr;
    if (mcp->readMessage(&fr) == MCP2515::ERROR_OK)
      handle_frame(fr.can_id, fr.can_dlc, fr.data, millis() / 1000.0f);
  }
#endif

  // Serial test-injection: "ID dlc b0 b1 .. b7" (hex). If MCP2515 is present
  // and working, send it as a real CAN TX so it flows through the actual chip
  // (in MCP2515_TEST_LOOPBACK mode this echoes straight back as an RX event,
  // handled above — real SPI hardware + rule filter + TinyLM, no bus needed).
  // If MCP2515 isn't available, fall back to calling handle_frame() directly.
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
#if USE_MCP2515
        if (mcp_ok) {
          struct can_frame tx = {};
          tx.can_id = id; tx.can_dlc = dlc;
          memcpy(tx.data, p, 8);
          mcp->sendMessage(&tx);            // -> loopback RX handled above
        } else {
          handle_frame((uint16_t)id, (uint8_t)dlc, p, millis() / 1000.0f);
        }
#else
        handle_frame((uint16_t)id, (uint8_t)dlc, p, millis() / 1000.0f);
#endif
      }
    } else line[n++] = c;
  }
}
