# TinyLM-Guard enclosure

A 3D-printable two-part case for the in-line CAN firewall hardware: ESP32
DevKit, MCP2515 (untrusted/OBD side), SN65HVD230 (trusted/ECU side), and the
BSS138 level shifter.

**Assembled size: 112.8 × 89.8 × 35.4 mm.** Fits any common printer bed.

![preview](enclosure_preview.png)

---

## ⚠ Read this before printing

**The board dimensions in `enclosure.py` are nominal, not measured from your
actual hardware.** Module outlines vary between suppliers — the SN65HVD230
breakout especially, which ships in at least three different outlines. I had
no way to measure your boards.

Put calipers on all four, edit the `BOARDS` table at the top of
`enclosure.py`, and re-run it. That is why this ships as a script and not just
a pair of STLs.

```python
BOARDS = {
    "esp32":   dict(w=28.5, l=51.5, x=9.0,  y=10.0),   # w = X, l = Y
    "mcp2515": dict(w=28.0, l=40.0, x=45.0, y=10.0),
    "sn65":    dict(w=17.0, l=40.0, x=80.0, y=10.0),
    "shifter": dict(w=13.0, l=17.0, x=45.0, y=57.0),
}
```

Then:

```bash
python3 enclosure.py && python3 fitcheck.py && python3 render.py
```

`fitcheck.py` will tell you if anything now interferes. It is not decorative —
it caught two real defects in this design (see *Design notes* below).

---

## Files

| File | What it is |
|---|---|
| `tinylm_guard_base.stl` | The tray: board pockets, screw bosses, cable openings |
| `tinylm_guard_lid.stl` | Lid with vents, countersunk screw holes, raised label |
| `enclosure.py` | Parametric generator — **edit this, not the STLs** |
| `fitcheck.py` | Interference / fit / printability checks |
| `render.py` | Preview images |

## Print settings

Nothing here is exotic — no supports needed if you orient as described.

| Setting | Value |
|---|---|
| Material | PETG preferred (a car gets hot); PLA is fine for bench/demo use |
| Layer height | 0.2 mm |
| Walls / perimeters | 3 |
| Infill | 20 % |
| Supports | **None** |
| Orientation | Base: open side **up**. Lid: label side **up**. |

Both parts print flat on their largest face in that orientation. The only
bridge is the top of the USB opening (14 mm span) — fine on any printer.

Rough usage: base ≈ 79 cm³, lid ≈ 32 cm³ of enclosed volume; expect around
55–70 g of filament for the pair at 20 % infill.

## Hardware needed

- 4 × M3 self-tapping screws, 10–12 mm — they cut their own thread into the
  2.7 mm pilot holes in the bosses. Do not force them; back out and retry if
  they bind.

## Assembly

1. Drop each board into its pocket. It rests on a ledge with **7.9 mm of
   clearance underneath**, so soldered header pins hang free and you can wire
   underneath the boards.
2. Route the CAN harnesses in through the **open-top side notches** — left is
   the untrusted/OBD side, right is the trusted/ECU side. They're notches
   rather than holes specifically so you don't have to thread connectors
   through.
3. USB stays accessible through the front opening for reflashing and for
   driving the live demo over serial.
4. Seat the lid and fit the four screws.

The left/right split is deliberate: untrusted in on one side, trusted out on
the other, so the enclosure itself shows the in-line firewall topology when
you present it.

## Design notes

Two things `fitcheck.py` caught that would have wasted a print:

- **Lid rim vs screw bosses.** Both wanted the outer few millimetres of the
  cavity — a 1.9 mm interference that meant the lid simply would not close.
  Fixed by cutting clearance pockets through the rim at each boss, so the lid
  plate seats on the boss tops instead.
- **The ESP32's own retaining lip blocked its USB port.** The lip stood at
  exactly connector height, directly in the plug path. Fixed by notching the
  lip on the USB side only — the ledge the board rests on is untouched.

## Known limitations

- **Boards are retained by the pocket lip, not clamped.** For a bench demo
  that's fine. If you're going to move it around, stick a thin foam pad on the
  lid's underside to press the boards down.
- **Not sealed and not automotive-rated.** No gasket, no strain relief, no IP
  rating. The dev boards inside aren't automotive-qualified either (temp, EMI,
  vibration), which the firmware README already notes. This is a bench and
  presentation enclosure, not a shippable in-vehicle part.
- **Cable notches are open-topped**, so the case is not dust-tight.
- The `INNER_H = 30 mm` cavity assumes you wire *under* the boards through the
  pocket voids. If your headers point up and you're plugging DuPont connectors
  on top, raise `INNER_H` to about 40 mm.
