"""TinyLM-Guard enclosure -- native Fusion 360 script.

Builds the same two-part enclosure as ../enclosure.py (the trimesh/Python
version) but as real Fusion parametric bodies -- sketches, extrudes, and
combine (boolean) features you can see and edit in Fusion's timeline --
instead of an imported mesh.

    NOT TESTED INSIDE FUSION 360.
This was written from the Fusion API directly, mechanically translating the
same box/cylinder/union/cut recipe already validated (watertight, no
interference, correct fit) in the trimesh version. I have no Fusion
installation available to run it in. Run it once, and if it throws partway
through, send me the exact error message from the text box it pops up --
that traceback tells me precisely which API call to fix.

HOW TO INSTALL
    1. Copy this whole "TinyLMGuardEnclosure" folder (the one containing this
       .py file) into Fusion's Scripts folder:
         Windows: %APPDATA%/Autodesk/Autodesk Fusion 360/API/Scripts
         macOS:   ~/Library/Application Support/Autodesk/Autodesk Fusion 360/API/Scripts
       (Fusion requires the folder name to match the .py filename -- keep
       both named "TinyLMGuardEnclosure".)
    2. In Fusion: Utilities tab -> Scripts and Add-Ins (or Shift+S) -> Scripts
       tab -> select TinyLMGuardEnclosure -> Run.
    3. It creates two components in the active design: "TinyLMGuard_Base" and
       "TinyLMGuard_Lid". Re-running deletes and rebuilds both, so editing the
       constants below and running again is the intended workflow -- the same
       as re-running enclosure.py.

BEFORE YOU PRINT: the BOARDS dimensions below are nominal, not measured from
your actual modules (see the trimesh version's README for why). Measure your
four boards with calipers and edit BOARDS before trusting the fit.

Intentionally left out of this version (do these manually in Fusion instead --
both are quick, and both were the least certain part of the API translation):
  - the raised "TinyLM-Guard" label on the lid: Sketch > Text on the lid's top
    face, then Extrude a millimeter.
  - the countersink bevel on the lid's screw holes: Chamfer tool on the top
    edge of each hole, ~1.2 mm x 45 deg.
"""

import adsk.core
import adsk.fusion
import adsk.cam
import traceback

app = None
ui = None

# --------------------------------------------------------------------------
# PARAMETERS -- mirrors ../enclosure.py exactly (all mm). Edit, then re-run.
# --------------------------------------------------------------------------
WALL = 2.4
FLOOR = 2.4
INNER_H = 46.0     # v2: raised from 30mm -- the original height only
                   # budgeted for bare header pins, not a jumper-wire bundle.

PCB_T = 1.6
UNDER = 7.9        # default void depth; the ESP32 overrides this -- see BOARDS
LIP = 2.5
RIM = 2.5
FIT = 0.6
LEDGE = 3.0
POCKET_D = PCB_T + LIP

LID_T = 3.0
LID_LIP = 3.0
LID_LIP_W = 3.0
LID_GAP = 0.4

BOSS_R = 3.2
BOSS_PILOT = 1.35
LID_HOLE = 1.7

CABLE_TUNNEL_W = 20.0   # v2: replaces USB_W/USB_H -- see build_base()
CAN_NOTCH_W = 14.0

# MEASURE YOUR OWN BOARDS -- see module docstring.
# v2: the ESP32 is mounted flipped (component/header side down), so its
# jumper wires drop into the floor-side void instead of standing up toward
# the lid -- hence the much deeper "under" value for that one board only.
BOARDS = {
    "esp32":   dict(w=28.5, l=51.5, x=9.0,  y=10.0, under=24.0),
    "mcp2515": dict(w=28.0, l=40.0, x=45.0, y=10.0),
    "sn65":    dict(w=17.0, l=40.0, x=80.0, y=10.0),
    "shifter": dict(w=13.0, l=17.0, x=45.0, y=57.0),
}


def plat_h(b):
    """Total platform height for one board (varies -- see 'under' above)."""
    return b.get("under", UNDER) + PCB_T + LIP

INNER_W, INNER_D = 108.0, 85.0
OW, OD = INNER_W + 2 * WALL, INNER_D + 2 * WALL
OH = FLOOR + INNER_H

BOSS_INSET = 4.5
BOSSES = [(BOSS_INSET, BOSS_INSET),
          (INNER_W - BOSS_INSET, BOSS_INSET),
          (BOSS_INSET, INNER_D - BOSS_INSET),
          (INNER_W - BOSS_INSET, INNER_D - BOSS_INSET)]

MM = 0.1   # Fusion's API is always centimetres internally, regardless of
           # the document's displayed units.


def cm(mm_value):
    return mm_value * MM


def inner(x, y):
    return WALL + x, WALL + y


def board_center(b):
    return inner(b["x"] + b["w"] / 2, b["y"] + b["l"] / 2)


# --------------------------------------------------------------------------
# Primitives -- same (size, center) convention as enclosure.py's B()/cyl(),
# so every call below is a near-verbatim transcription of the trimesh version.
# --------------------------------------------------------------------------
def _plane_at_z(comp, z_mm):
    planes = comp.constructionPlanes
    inp = planes.createInput()
    inp.setByOffset(comp.xYConstructionPlane, adsk.core.ValueInput.createByReal(cm(z_mm)))
    return planes.add(inp)


def box(comp, w_mm, d_mm, h_mm, cx_mm, cy_mm, cz_mm, name="box"):
    """Axis-aligned box of size (w, d, h) centered at (cx, cy, cz)."""
    z0 = cz_mm - h_mm / 2
    plane = _plane_at_z(comp, z0)
    sk = comp.sketches.add(plane)
    p1 = adsk.core.Point3D.create(cm(cx_mm - w_mm / 2), cm(cy_mm - d_mm / 2), 0)
    p2 = adsk.core.Point3D.create(cm(cx_mm + w_mm / 2), cm(cy_mm + d_mm / 2), 0)
    sk.sketchCurves.sketchLines.addTwoPointRectangle(p1, p2)
    ext = comp.features.extrudeFeatures
    feat = ext.addSimple(sk.profiles.item(0), adsk.core.ValueInput.createByReal(cm(h_mm)),
                         adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
    b = feat.bodies.item(0)
    b.name = name
    return b


def cyl(comp, r_mm, h_mm, cx_mm, cy_mm, cz_mm, name="cyl"):
    """Cylinder of radius r, height h, centered at (cx, cy, cz)."""
    z0 = cz_mm - h_mm / 2
    plane = _plane_at_z(comp, z0)
    sk = comp.sketches.add(plane)
    center = adsk.core.Point3D.create(cm(cx_mm), cm(cy_mm), 0)
    sk.sketchCurves.sketchCircles.addByCenterRadius(center, cm(r_mm))
    ext = comp.features.extrudeFeatures
    feat = ext.addSimple(sk.profiles.item(0), adsk.core.ValueInput.createByReal(cm(h_mm)),
                         adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
    b = feat.bodies.item(0)
    b.name = name
    return b


def union(comp, target, tools):
    tools = [t for t in tools if t is not None]
    if not tools:
        return target
    combines = comp.features.combineFeatures
    coll = adsk.core.ObjectCollection.create()
    for t in tools:
        coll.add(t)
    inp = combines.createInput(target, coll)
    inp.operation = adsk.fusion.FeatureOperations.JoinFeatureOperation
    combines.add(inp)
    return target


def cut(comp, target, tools):
    tools = [t for t in tools if t is not None]
    if not tools:
        return target
    combines = comp.features.combineFeatures
    coll = adsk.core.ObjectCollection.create()
    for t in tools:
        coll.add(t)
    inp = combines.createInput(target, coll)
    inp.operation = adsk.fusion.FeatureOperations.CutFeatureOperation
    combines.add(inp)
    return target


# --------------------------------------------------------------------------
# BASE -- transcribed from enclosure.py's build_base()
# --------------------------------------------------------------------------
def build_base(comp):
    outer = box(comp, OW, OD, OH, OW / 2, OD / 2, OH / 2, "outer")
    cavity = box(comp, INNER_W, INNER_D, INNER_H + 10,
                OW / 2, OD / 2, FLOOR + (INNER_H + 10) / 2, "cavity_cut")
    shell = cut(comp, outer, [cavity])

    solids_extra, cutters = [], []

    for bname, b in BOARDS.items():
        cx, cy = board_center(b)
        ph = plat_h(b)
        solids_extra.append(box(comp, b["w"] + 2 * RIM, b["l"] + 2 * RIM, ph,
                                cx, cy, FLOOR + ph / 2, f"{bname}_platform"))
        cutters.append(box(comp, b["w"] + FIT, b["l"] + FIT, POCKET_D + 6,
                           cx, cy, FLOOR + ph - POCKET_D + (POCKET_D + 6) / 2,
                           f"{bname}_pocket_cut"))
        cutters.append(box(comp, b["w"] - 2 * LEDGE, b["l"] - 2 * LEDGE, ph + 2,
                           cx, cy, FLOOR + (ph + 2) / 2, f"{bname}_void_cut"))

    for bx, by in BOSSES:
        wx, wy = inner(bx, by)
        solids_extra.append(cyl(comp, BOSS_R, INNER_H, wx, wy, FLOOR + INNER_H / 2, "boss"))
        cutters.append(cyl(comp, BOSS_PILOT, INNER_H + 2, wx, wy, FLOOR + INNER_H / 2 + 3,
                           "boss_pilot_cut"))

    base = union(comp, shell, solids_extra)

    # v2: power-cable pass-through for the flipped ESP32. With the board
    # mounted component/header-side down, the exact facing direction of the
    # USB connector after the flip depends on which axis it was flipped
    # about -- straight down through the floor, or down-and-out through the
    # front wall, or somewhere between. Rather than guess the angle, this
    # cuts one continuous open corner: floor + front wall + part of the
    # under-void, from outside the case to deep under the board. A cable
    # exits through whichever part of that opening lines up with the
    # connector.
    esp = BOARDS["esp32"]
    ux, _ = inner(esp["x"] + esp["w"] / 2, 0)
    esp_ph = plat_h(esp)
    tunnel_len = 26.0
    tunnel_y_span = WALL + tunnel_len
    cutters.append(box(comp, CABLE_TUNNEL_W, tunnel_y_span, esp_ph + 2,
                       ux, tunnel_y_span / 2, FLOOR + (esp_ph + 2) / 2,
                       "cable_tunnel_cut"))

    # CAN harness entries: open-top notches, untrusted side then trusted side
    notch_z = FLOOR + 12
    for wx in (WALL / 2, OW - WALL / 2):
        cutters.append(box(comp, WALL + 6, CAN_NOTCH_W, INNER_H,
                           wx, OD / 2, notch_z + INNER_H / 2, "can_notch_cut"))

    return cut(comp, base, cutters)


# --------------------------------------------------------------------------
# LID -- transcribed from enclosure.py's build_lid() (label/countersink
# omitted; see module docstring for why)
# --------------------------------------------------------------------------
def build_lid(comp):
    plate = box(comp, OW, OD, LID_T, OW / 2, OD / 2, LID_T / 2, "lid_plate")

    lw, ld = INNER_W - LID_GAP, INNER_D - LID_GAP
    rim_outer = box(comp, lw, ld, LID_LIP, OW / 2, OD / 2, -LID_LIP / 2, "rim_outer")
    rim_inner_cut = box(comp, lw - 2 * LID_LIP_W, ld - 2 * LID_LIP_W, LID_LIP + 2,
                        OW / 2, OD / 2, -LID_LIP / 2, "rim_inner_cut")
    rim = cut(comp, rim_outer, [rim_inner_cut])

    lid = union(comp, plate, [rim])

    # screw clearance holes + rim relief at each boss (same collision fix as
    # the trimesh version: the nesting rim and the screw bosses both want the
    # outer few mm of the cavity, so the rim must be relieved at each boss or
    # the lid never seats).
    cutters = []
    for bx, by in BOSSES:
        wx, wy = inner(bx, by)
        cutters.append(cyl(comp, LID_HOLE, LID_T + 4, wx, wy, LID_T / 2, "lid_hole_cut"))
        cutters.append(cyl(comp, BOSS_R + 0.6, LID_LIP + 1, wx, wy, -(LID_LIP + 1) / 2,
                           "boss_relief_cut"))

    for i in range(6):
        sx = 24 + i * 9.0
        cutters.append(box(comp, 3.0, 34.0, LID_T + 4, sx, OD * 0.34, LID_T / 2, "vent_cut"))

    return cut(comp, lid, cutters)


# --------------------------------------------------------------------------
def _remove_existing(root, name):
    for i in range(root.occurrences.count - 1, -1, -1):
        occ = root.occurrences.item(i)
        if occ.component.name == name:
            occ.deleteMe()


def run(context):
    global app, ui
    app = adsk.core.Application.get()
    ui = app.userInterface
    try:
        design = adsk.fusion.Design.cast(app.activeProduct)
        if not design:
            ui.messageBox("No active Fusion design. Create or open a design first, then run this script.")
            return

        root = design.rootComponent

        # Idempotent re-run: editing BOARDS/constants above and running again
        # should replace the old bodies, not pile up duplicates.
        _remove_existing(root, "TinyLMGuard_Base")
        _remove_existing(root, "TinyLMGuard_Lid")

        base_occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
        base_occ.component.name = "TinyLMGuard_Base"
        build_base(base_occ.component)

        lid_occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
        lid_occ.component.name = "TinyLMGuard_Lid"
        build_lid(lid_occ.component)

        ui.messageBox(
            "TinyLM-Guard enclosure built.\n\n"
            "Components: TinyLMGuard_Base, TinyLMGuard_Lid\n"
            f"Assembled size: {OW:.1f} x {OD:.1f} x {OH + LID_T:.1f} mm\n\n"
            "Board footprints are nominal -- measure your actual ESP32 / MCP2515 / "
            "SN65HVD230 / level-shifter boards, edit the BOARDS dict at the top of "
            "this script, and run again before printing.\n\n"
            "Not added by this script (quick to do by hand in Fusion):\n"
            "  - lid label: Sketch > Text, then Extrude\n"
            "  - screw-hole countersinks: Chamfer on each lid hole's top edge"
        )

    except:  # noqa: E722 -- Fusion's own script template catches bare, on purpose
        if ui:
            ui.messageBox("TinyLM-Guard enclosure script failed:\n\n{}".format(traceback.format_exc()))
