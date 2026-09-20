# TinyLM-Guard enclosure

A 3D-printable two-part case for the in-line CAN firewall hardware: ESP32
DevKit, MCP2515 (untrusted/OBD side), SN65HVD230 (trusted/ECU side), and the
BSS138 level shifter.

**Assembled size: 112.8 × 89.8 × 51.4 mm.** Fits any common printer bed.

**v2 change:** the box is taller (30 → 46 mm cavity) and the ESP32 sits
component/header-side **down**, with a much deeper void under its pocket
(24 mm vs the default 7.9 mm) — the wires plug in on the underside of the
board now, not up toward the lid. Its power cable exits through a combined
floor-and-wall opening at the front-left corner instead of the old side-wall
USB cutout. See *Design notes* below for why it's shaped that way.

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
bridge is the top of the power-cable corner opening (20 mm span) — fine on
any printer.

Rough usage: base ≈ 105 cm³, lid ≈ 32 cm³ of enclosed volume; expect around
70–90 g of filament for the pair at 20 % infill.

## Hardware needed

- 4 × M3 self-tapping screws, 10–12 mm — they cut their own thread into the
  2.7 mm pilot holes in the bosses. Do not force them; back out and retry if
  they bind.

## Assembly

1. Drop each board into its pocket. Three of the four (MCP2515, SN65HVD230,
   level shifter) rest on a ledge with 7.9 mm of clearance underneath for
   soldered header pins. **The ESP32 is different: mount it component/header
   side down**, so its jumper wires drop into the 24 mm void below instead of
   standing up toward the lid.
2. Route the ESP32's power cable out through the **front-left corner
   opening** — it's cut through both the floor and the wall together on
   purpose (see *Design notes*), so it clears the cable regardless of exactly
   which way the connector ends up facing once the board is flipped.
3. Route the CAN harnesses in through the **open-top side notches** — left is
   the untrusted/OBD side, right is the trusted/ECU side. They're notches
   rather than holes specifically so you don't have to thread connectors
   through.
4. Seat the lid and fit the four screws.

The left/right split is deliberate: untrusted in on one side, trusted out on
the other, so the enclosure itself shows the in-line firewall topology when
you present it.

## Design notes

Two things `fitcheck.py` caught that would have wasted a print (v1):

- **Lid rim vs screw bosses.** Both wanted the outer few millimetres of the
  cavity — a 1.9 mm interference that meant the lid simply would not close.
  Fixed by cutting clearance pockets through the rim at each boss, so the lid
  plate seats on the boss tops instead.
- **The ESP32's own retaining lip blocked its USB port.** The lip stood at
  exactly connector height, directly in the plug path. Fixed in v1 by
  notching the lip; superseded in v2 by the flipped mounting below.

**v2 — flipped ESP32 mounting.** The ESP32 is now mounted component/header
side down, because that's how the jumper wires were actually routed on the
physical hardware — the wires were standing up into the lid in v1, which is
exactly the "jumper wires blocking the lid" problem this revision fixes.
Two consequences, both handled:

- The void under the ESP32 pocket is 24 mm deep (vs. the 7.9 mm default for
  the other three boards) — enough for header pins *and* jumper-wire
  connector housings *and* some slack, not just bare pins.
- The power cable's exit point had to change. With the board flipped, I don't
  know the exact angle the USB connector ends up facing (it depends on which
  axis it was flipped about), so rather than cut one small hole that might
  miss, the opening is **one continuous cut through the floor, the front
  wall, and part of the under-void** — a corner scoop, not a discrete hole.
  A cable exits through whichever part of that opening lines up with the
  connector. The trade-off: the platform's front-edge ledge support is
  sacrificed across that ~20 mm width — the board is still held on the other
  three sides plus the ledge outside that zone, so this doesn't affect
  fit, but it's a deliberate compromise, not an oversight.

If the ESP32 ends up sitting in a substantially different position or angle
than this assumes, the fix is the same as always: adjust `BOARDS["esp32"]`
(position) or the `tunnel_len` / `CABLE_TUNNEL_W` constants in
`build_base()` (opening size/reach), then re-run
`enclosure.py && fitcheck.py`.

## Known limitations

- **Boards are retained by the pocket lip, not clamped.** For a bench demo
  that's fine. If you're going to move it around, stick a thin foam pad on the
  lid's underside to press the boards down.
- **Not sealed and not automotive-rated.** No gasket, no strain relief, no IP
  rating. The dev boards inside aren't automotive-qualified either (temp, EMI,
  vibration), which the firmware README already notes. This is a bench and
  presentation enclosure, not a shippable in-vehicle part.
- **Cable notches and the power-cable corner opening are open**, so the case
  is not dust-tight.
- The front-left corner opening is generously sized on purpose (forgiving of
  the exact cable angle), which also means it's not a snug, finished-looking
  cutout — expect to see a visible gap around the cable, not a tight port.
