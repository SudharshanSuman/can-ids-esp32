# TinyLM-Guard enclosure — Fusion 360 script

`TinyLMGuardEnclosure/TinyLMGuardEnclosure.py` builds the same enclosure as
`../enclosure.py` (the trimesh/Python version), but as real Fusion parametric
bodies — sketches, extrudes, and combine features in the timeline — instead
of an imported mesh.

**This has not been run inside Fusion 360.** I have no Fusion installation to
test in. It's a direct, mechanical translation of the already-validated
geometry from `../enclosure.py` (verified watertight, zero interference, via
`../fitcheck.py`), using the Fusion API's documented calls — but "should work
from reading the docs" isn't the same as "ran it and watched it work." If it
throws an error partway through, the message box will show a full traceback —
send me that and I'll fix the exact call.

## Install

1. Copy the whole `TinyLMGuardEnclosure` folder into Fusion's Scripts folder
   (the folder name must match the `.py` filename inside it — already true
   here):
   - Windows: `%APPDATA%/Autodesk/Autodesk Fusion 360/API/Scripts`
   - macOS: `~/Library/Application Support/Autodesk/Autodesk Fusion 360/API/Scripts`
2. In Fusion: **Utilities → Scripts and Add-Ins** (or `Shift+S`) → **Scripts**
   tab → `TinyLMGuardEnclosure` → **Run**.
3. It creates two components, `TinyLMGuard_Base` and `TinyLMGuard_Lid`, in the
   active design.

Re-running the script deletes and rebuilds both components, so the workflow is
the same as the Python version: **edit the constants at the top of the
script, run again.**

## Before you print

Same warning as the Python version: the `BOARDS` dimensions are nominal, not
measured from your actual hardware. Measure your ESP32, MCP2515, SN65HVD230,
and level-shifter boards with calipers, edit `BOARDS` in the script, and
re-run before trusting the fit.

## What's different from the Python/trimesh version

Left out on purpose — both are quick to add by hand in Fusion, and both were
the least certain part of the API translation:

- **The raised "TinyLM-Guard" label on the lid.** Add it yourself: `Sketch →
  Text` on the lid's top face, then `Extrude` it up ~0.8 mm.
- **The countersink bevel on the lid's screw holes.** Add it yourself:
  `Chamfer` on the top edge of each of the four lid holes, ~1.2 mm × 45°.

Everything else — the board pockets, the header-pin clearance voids, the
screw bosses, the lid's nesting rim with its relief cuts at each boss, the USB
opening (including the notch through the ESP32 pocket's own retaining lip),
and the two CAN harness notches — is a 1:1 transcription of the validated
geometry.

## Exporting

Once you're happy with it in Fusion: right-click each component in the
browser tree → **Save As Mesh** (or **Save Copy As** → STL) to get STLs back
out, same as the Python version produces directly.
