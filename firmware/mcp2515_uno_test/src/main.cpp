// Standalone MCP2515 SPI sanity probe — Arduino Uno (5V native logic).
//
// Purpose ONLY: determine whether this specific MCP2515 module responds over
// SPI at all when run at its "native" 5V, to isolate a possible power/voltage
// requirement from a wiring issue. This is NOT a step toward the deployed
// TinyLM-Guard firmware — the Uno (2KB RAM / 32KB flash) cannot run that.
//
// Reads CANSTAT (register 0x0E) directly, bypassing any MCP2515 library, once
// per second. Right after power-on/reset the chip is always in Configuration
// mode, so a correctly wired AND powered chip reads back 0x80 continuously.
//   0x80          -> chip is alive and responding over SPI. Voltage was the
//                    issue on the ESP32/ESP8266 — plan a level-shifted design.
//   0x00 or 0xFF  -> still no real response (matches what we saw on the ESP32
//                    and ESP8266 respectively) -> the module itself is the
//                    likely fault, not voltage.
//   anything else -> a real signal is present but doesn't match the expected
//                    power-on state; worth another look (e.g. CS timing).
//
// Wiring (Arduino Uno hardware SPI):
//   MCP2515 VCC -> 5V        MCP2515 GND -> GND
//   MCP2515 SCK -> D13       MCP2515 SI (MOSI) -> D11
//   MCP2515 SO (MISO) -> D12 MCP2515 CS  -> D10

#include <Arduino.h>
#include <SPI.h>

#define CS_PIN 10

void setup() {
  Serial.begin(115200);
  delay(200);
  pinMode(CS_PIN, OUTPUT);
  digitalWrite(CS_PIN, HIGH);
  SPI.begin();
  Serial.println("MCP2515 raw SPI probe (Uno, 5V) -- reading CANSTAT every 1s");
  Serial.println("expect 0x80 if the chip is alive; 0x00/0xFF = still no response");
}

void loop() {
  SPI.beginTransaction(SPISettings(1000000, MSBFIRST, SPI_MODE0));
  digitalWrite(CS_PIN, LOW);
  SPI.transfer(0x03);            // READ instruction
  SPI.transfer(0x0E);            // CANSTAT address
  uint8_t canstat = SPI.transfer(0x00);
  digitalWrite(CS_PIN, HIGH);
  SPI.endTransaction();

  Serial.print("raw CANSTAT = 0x");
  if (canstat < 0x10) Serial.print('0');
  Serial.println(canstat, HEX);

  delay(1000);
}
