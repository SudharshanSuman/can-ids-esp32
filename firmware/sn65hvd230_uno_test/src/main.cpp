// Standalone SN65HVD230 raw digital relay probe — Arduino Uno.
//
// Purpose ONLY: determine whether this specific SN65HVD230 module relays a
// digital level from D to R at all, on a host already proven reliable (this
// same Uno/cable flashed and verified cleanly during the MCP2515 diagnosis).
// If it still shows a stuck RXD here, that's strong evidence the module
// itself is at fault, not the ESP32 wiring.
//
// NOT the deployed firmware -- purely a diagnostic, same as mcp2515_uno_test.
//
// Wiring:
//   SN65HVD230 VCC -> 3.3V pin on the Uno (NOT 5V -- this chip is 3.3V native)
//   SN65HVD230 GND -> GND
//   SN65HVD230 D  (CAN TX) -> D7
//   SN65HVD230 R  (CAN RX) -> D9   (moved from D8 -- that pin's socket was
//                                   physically obstructed on this board)
//   CANH/CANL -> keep the 150 ohm resistor across them (already in place)
//
// NOTE: the Uno's logic is 5V; driving D with a 5V HIGH is within the
// SN65HVD230's tolerance per its datasheet (inputs are 5V-tolerant even at
// 3.3V VCC), so this is safe for a quick test despite the voltage mismatch.

#include <Arduino.h>

#define TXD_PIN 7
#define RXD_PIN 9

void setup() {
  Serial.begin(115200);
  delay(200);
  pinMode(TXD_PIN, OUTPUT);
  pinMode(RXD_PIN, INPUT);
  digitalWrite(TXD_PIN, HIGH);   // idle/recessive
  Serial.println("SN65HVD230 raw relay probe (Uno) -- toggling D, reading R every 1s");
  Serial.println("want: TXD=LOW -> RXD=0 ; TXD=HIGH -> RXD=1");
}

void loop() {
  digitalWrite(TXD_PIN, LOW);
  delayMicroseconds(200);
  int rx_low = digitalRead(RXD_PIN);
  digitalWrite(TXD_PIN, HIGH);
  delayMicroseconds(200);
  int rx_high = digitalRead(RXD_PIN);

  Serial.print("TXD=LOW -> RXD="); Serial.print(rx_low);
  Serial.print("   TXD=HIGH -> RXD="); Serial.println(rx_high);

  delay(1000);
}
