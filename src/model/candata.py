"""TinyLM-Guard tokenizer and data loading for the CAN byte-stream language model.

The model reads a capture as a *sentence*: each CAN frame becomes 9 tokens laid
out in a fixed order

    [ ID , b0 , b1 , b2 , b3 , b4 , b5 , b6 , b7 ]

and captures are flattened into one long token stream (windows never cross a
capture — a boundary would be a false "sentence" adjacency). A decoder-only
transformer is then trained to predict the next token; frames whose tokens are
*surprising* given the recent context (high negative log-likelihood) are flagged
as intrusions. Because payload bytes are modelled too, the LM catches masquerade
attacks (a legitimate ID carrying forged data), not just unexpected IDs.

Vocabulary layout (small on purpose — fits an ESP32 flash table):
    0                 PAD    (left-padding at a capture's start)
    1                 BOS    (unused placeholder, reserved)
    2                 UNK_ID (a CAN ID never seen in training -> e.g. fuzzing)
    3   .. 258        byte value v  ->  token 3 + v          (256 tokens)
    259 .. 259+K-1    known CAN ID rank r -> token 259 + r   (K = #train IDs)

Everything here is pure numpy/pandas so it also serves as the reference the
Phase-5 C exporter and Phase-6 firmware must reproduce bit-for-bit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"

FRAME_LEN = 9          # tokens per CAN frame: 1 ID + 8 payload bytes
PAD, BOS, UNK_ID = 0, 1, 2
BYTE_OFFSET = 3        # byte value v -> token BYTE_OFFSET + v
ID_OFFSET = 3 + 256    # first known-ID token id (=259)

BYTE_COLS = [f"b{i}" for i in range(8)]


@dataclass
class Vocab:
    """Maps CAN IDs to token ids. Bytes and specials are fixed by the layout."""

    id_list: list[int]                 # training CAN IDs, sorted; rank = index

    @property
    def size(self) -> int:
        return ID_OFFSET + len(self.id_list)

    def id_lut(self, max_id: int) -> np.ndarray:
        """Dense lookup: can_id -> token, unseen ids -> UNK_ID. Vectorized encode."""
        lut = np.full(max_id + 1, UNK_ID, dtype=np.int32)
        for rank, cid in enumerate(self.id_list):
            if cid <= max_id:
                lut[cid] = ID_OFFSET + rank
        return lut

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"id_list": self.id_list}))

    @staticmethod
    def load(path: Path) -> "Vocab":
        return Vocab(id_list=list(json.loads(path.read_text())["id_list"]))

    @staticmethod
    def build_from(df: pd.DataFrame) -> "Vocab":
        return Vocab(id_list=sorted(int(x) for x in df["can_id"].unique()))


def load_processed(dataset: str) -> pd.DataFrame:
    src = PROCESSED_DIR / f"{dataset}.parquet"
    if not src.exists():
        raise SystemExit(f"{src} not found — run the Phase-1 parser for '{dataset}'.")
    cols = ["can_id", "label", "capture", *BYTE_COLS]
    return pd.read_parquet(src, columns=cols)


def encode_capture(g: pd.DataFrame, lut: np.ndarray) -> np.ndarray:
    """One capture (time-sorted) -> flat int32 token stream of length 9*n_frames."""
    n = len(g)
    toks = np.empty((n, FRAME_LEN), dtype=np.int32)
    cid = g["can_id"].to_numpy()
    cid = np.where(cid < len(lut), cid, 0)          # guard against oversized ids
    toks[:, 0] = lut[cid]
    for i in range(8):
        toks[:, 1 + i] = BYTE_OFFSET + g[f"b{i}"].to_numpy(dtype=np.int32)
    return toks.reshape(-1)


def frame_labels(g: pd.DataFrame) -> np.ndarray:
    return g["label"].to_numpy(dtype=np.int8)


# ---- training-chunk builder ------------------------------------------------

def build_chunks(streams: list[np.ndarray], seq_len: int,
                 max_tokens: int | None, rng: np.random.Generator) -> np.ndarray:
    """Cut each capture's stream into non-overlapping, frame-aligned chunks.

    Returns an int32 array [num_chunks, seq_len]. Chunks start on frame
    boundaries (seq_len is a multiple of FRAME_LEN) so a token's slot type is
    always position % FRAME_LEN. Optionally caps the total token budget.
    """
    assert seq_len % FRAME_LEN == 0
    chunks = []
    total = 0
    for s in streams:
        n = (len(s) // seq_len) * seq_len
        if n == 0:
            continue
        c = s[:n].reshape(-1, seq_len)
        chunks.append(c)
        total += c.size
    all_chunks = np.concatenate(chunks, axis=0)
    rng.shuffle(all_chunks)                          # shuffle chunk order
    if max_tokens is not None and all_chunks.size > max_tokens:
        keep = max(1, max_tokens // seq_len)
        all_chunks = all_chunks[:keep]
    return all_chunks


# ---- per-frame scoring windows (for evaluation / thresholding) --------------

def frame_windows(stream: np.ndarray, seq_len: int):
    """Yield, for every frame in a capture, the length-`seq_len` token window
    ending at that frame (left-padded with PAD at the capture start).

    Returns (windows[int32 N,seq_len], the last FRAME_LEN of each row are the
    frame's own tokens = the targets to score). Built lazily in the caller to
    bound memory; here we return an index helper instead of the full array.
    """
    n_frames = len(stream) // FRAME_LEN
    return n_frames


def make_window_batch(stream: np.ndarray, frame_idx: np.ndarray,
                      seq_len: int) -> np.ndarray:
    """Materialize windows for a batch of frame indices. Row i = tokens of the
    window ending just after frame frame_idx[i] (its 9 tokens are the last 9)."""
    out = np.full((len(frame_idx), seq_len), PAD, dtype=np.int32)
    for r, f in enumerate(frame_idx):
        end = (f + 1) * FRAME_LEN
        start = end - seq_len
        if start < 0:
            out[r, -end:] = stream[:end]
        else:
            out[r] = stream[start:end]
    return out
