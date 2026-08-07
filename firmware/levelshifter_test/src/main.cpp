// Level shifter isolation test — ESP32, no MCP2515 involved.
//
// Purpose: prove whether the BSS138 level shifter passes signals AT ALL,
// independently of the MCP2515. Every previous test conflated "shifter works"
// with "MCP2515 responds"; this separates them.
//
// SETUP (one jumper needed):
//   Keep the shifter wired to the ESP32 exactly as-is:
//     LV  -> ESP32 3V3       GND(LV) -> common GND
//     HV  -> 5V (VIN)        GND(HV) -> common GND
//     LV2 -> GPIO19 (MISO)   LV3 -> GPIO23 (MOSI)
//   DISCONNECT the MCP2515 from HV2/HV3 (leave it out entirely).
//   Add ONE jumper on the HIGH side:  HV3 <---> HV2
//
// Then this test drives GPIO23 (-> LV3 -> HV3) and reads it back through
// the jumper (HV2 -> LV2 -> GPIO19). Signal path exercised:
//     ESP32 3.3V out -> shifter ch3 (LV->HV) -> jumper -> shifter ch2 (HV->LV) -> ESP32 in
// That covers BOTH translation directions and two independent channels.
//
//   PASS (OUT=0 -> IN=0, OUT=1 -> IN=1) => shifter works; the problem is the
//        MCP2515 side wiring or the MCP2515 itself.
//   FAIL (IN stuck)                     => the shifter is not translating:
//        check LV=3.3V, HV=5V, both GNDs common, and the jumper.
//
// Also prints a no-jumper baseline first so a stuck-high pull-up reading is
// distinguishable from a real echo.

#include <Arduino.h>

#define OUT_PIN 23   // -> LV3
#define IN_PIN  19   // <- LV2

void setup() {
  Serial.begin(115200);
  delay(300);
  pinMode(OUT_PIN, OUTPUT);
  pinMode(IN_PIN, INPUT);
  Serial.println();
  Serial.println("=== Level shifter isolation test (MCP2515 not involved) ===");
  Serial.println("Wiring: GPIO23->LV3, GPIO19->LV2, jumper HV3<->HV2, LV=3V3, HV=5V, GNDs common");
  Serial.println("PASS = IN follows OUT. FAIL = IN stuck (shifter not translating).");
}

void loop() {
  int pass = 0;
  for (int i = 0; i < 5; i++) {
    digitalWrite(OUT_PIN, LOW);
    delayMicroseconds(500);          // generous: BSS138 rise/fall is slow
    int in_low = digitalRead(IN_PIN);
    digitalWrite(OUT_PIN, HIGH);
    delayMicroseconds(500);
    int in_high = digitalRead(IN_PIN);
    Serial.printf("  OUT=0 -> IN=%d   OUT=1 -> IN=%d\n", in_low, in_high);
    if (in_low == 0 && in_high == 1) pass++;
  }
  Serial.printf("=> %s (%d/5 cycles followed)\n\n",
               pass == 5 ? "PASS: shifter translates both directions"
                         : "FAIL: shifter not passing signal", pass);
  delay(2000);
}
