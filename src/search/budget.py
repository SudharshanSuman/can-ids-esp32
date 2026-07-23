"""Memory/flash budget model for TinyLM-Guard on an ESP32 (+MCP2515).

Single source of truth for "how big can the model be". Both the architecture
search (hp_search.py) and the docs import these numbers, and they mirror exactly
what the firmware's static forward-pass buffers cost at runtime.

Target board: ESP32-WROOM-32 (the usual MCP2515 pairing).
  physical SRAM      520 KB, but ~200 KB is IRAM / cache / ROM-reserved, so the
                     usable DRAM heap is ~320 KB;
  flash              4 MB (>= 1 MB free for app + model even with OTA layout).

We subtract everything the firewall needs *besides* the neural net, then keep a
margin so that enlarging the context window (the buffer that scales worst) can
never push us into an out-of-memory reset on the road.
"""

from __future__ import annotations

from dataclasses import dataclass

KB = 1024

# ---- SRAM (the binding constraint: activations must be RAM-resident) --------
SRAM_USABLE_DRAM = 320 * KB     # of 520 KB physical; rest is IRAM/cache/ROM
SYS_RESERVE = 80 * KB           # FreeRTOS + TWAI + SPI/MCP2515 + task stacks +
                                # RX queues + heap fragmentation + serial log
CONTEXT_MARGIN = 40 * KB        # headroom so a bigger context window / transient
                                # peak can't OOM-reset mid-drive
MODEL_RAM_BUDGET = SRAM_USABLE_DRAM - SYS_RESERVE - CONTEXT_MARGIN   # ~200 KB

# ---- flash (weights live here, memory-mapped; not usually the limit) --------
FLASH_MODEL_BUDGET = 512 * KB   # generous cap for int8 weights + tables + code δ

VOCAB = 921                     # 662 ROAD IDs + 256 bytes + specials (fixed)
FRAME_LEN = 9
MAX_CAN_ID = 4095               # ROAD id LUT is dense to here (uint16)


@dataclass(frozen=True)
class Arch:
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    context_frames: int
    vocab: int = VOCAB

    @property
    def seq_len(self) -> int:
        return self.context_frames * FRAME_LEN

    @property
    def valid_heads(self) -> bool:
        return self.d_model % self.n_heads == 0

    def tuple(self) -> tuple:
        """Identity used to resume a search (must match hp_search key())."""
        return (self.d_model, self.n_layers, self.n_heads, self.d_ff,
                self.context_frames)

    # ---- flash: int8 weights + float bias/norm + vocab tables ----
    def flash_bytes(self) -> int:
        d, L, dff, V, S = (self.d_model, self.n_layers, self.d_ff,
                           self.vocab, self.seq_len)
        int8 = V * d + S * d + L * (3 * d * d + d * d + dff * d + d * dff)
        f32 = (9 * d + L * (2 * d + 3 * d + d + 2 * d + dff + d) + 2 * d) * 4
        tables = (MAX_CAN_ID + 1) * 2 + (662 + 1) * 4        # id LUT + thr table
        return int8 + f32 + tables

    # ---- peak activation RAM: mirrors the firmware's static float buffers ----
    # X, K, V, H each [seq_len, d_model]; plus a d_ff MLP scratch and a vocab
    # logits scratch. This is the number that must stay under MODEL_RAM_BUDGET.
    def ram_bytes(self) -> int:
        d, S, dff, V = self.d_model, self.seq_len, self.d_ff, self.vocab
        return (4 * S * d + dff + V + S + d) * 4

    def params(self) -> int:
        d, L, dff, V, S = (self.d_model, self.n_layers, self.d_ff,
                           self.vocab, self.seq_len)
        return V * d + S * d + 9 * d + L * (
            3 * d * d + 3 * d + d * d + d + 2 * d + 2 * d
            + dff * d + dff + d * dff + d) + 2 * d

    def fits(self) -> bool:
        return (self.valid_heads
                and self.ram_bytes() <= MODEL_RAM_BUDGET
                and self.flash_bytes() <= FLASH_MODEL_BUDGET)

    def summary(self) -> str:
        return (f"d={self.d_model} L={self.n_layers} H={self.n_heads} "
                f"ff={self.d_ff} ctx={self.context_frames}(seq{self.seq_len}) | "
                f"{self.params()/1000:.0f}k params | "
                f"flash {self.flash_bytes()/KB:.0f}KB | "
                f"RAM {self.ram_bytes()/KB:.0f}KB | "
                f"{'FITS' if self.fits() else 'OVER'}")


if __name__ == "__main__":
    print(f"MODEL_RAM_BUDGET  = {MODEL_RAM_BUDGET/KB:.0f} KB")
    print(f"FLASH_MODEL_BUDGET= {FLASH_MODEL_BUDGET/KB:.0f} KB\n")
    # the current shipped config
    cur = Arch(d_model=64, n_layers=2, n_heads=4, d_ff=256, context_frames=16)
    print("current:", cur.summary())
