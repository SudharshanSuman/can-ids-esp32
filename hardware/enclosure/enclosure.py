#!/usr/bin/env python3
"""Parametric 3D-printable enclosure for the TinyLM-Guard firewall hardware.

Holds the four modules of the in-line CAN firewall:
    ESP32 DevKit (WROOM-32) .... the brain, both firewall stages
    MCP2515 CAN module ......... untrusted / OBD-II side controller
    SN65HVD230 transceiver ..... trusted / ECU side
    BSS138 level shifter ....... 3.3V <-> 5V on the SPI lines

Each board drops into its own pocket: the PCB rests on a ledge with a void
underneath so soldered header pins hang free, and a raised lip around the
pocket locates it in X/Y.

    IMPORTANT -- MEASURE YOUR OWN BOARDS FIRST.
Module outlines vary between suppliers (the SN65HVD230 breakout especially).
Every dimension below is a nominal value. Put calipers on your four boards,
edit BOARDS, and re-run this script. That is the whole point of it being a
script rather than a static STL.

    python3 enclosure.py            # writes base + lid STL and a preview PNG
"""
from __future__ import annotations

import numpy as np
import trimesh
from trimesh.creation import box as _box

# --------------------------------------------------------------------------
# PARAMETERS -- edit these
# --------------------------------------------------------------------------
WALL = 2.4          # side wall thickness
FLOOR = 2.4         # floor thickness
INNER_H = 30.0      # cavity height above the floor (room for jumper wires)

PCB_T = 1.6         # PCB thickness
UNDER = 7.9         # clearance under each PCB for soldered header pins
LIP = 2.5           # height of the retaining lip above the PCB
RIM = 2.5           # platform wall thickness around each pocket
FIT = 0.6           # X/Y clearance so the PCB actually drops in (print tolerance)
LEDGE = 3.0         # width of the ledge the PCB rests on

PLAT_H = UNDER + PCB_T + LIP        # total platform height
POCKET_D = PCB_T + LIP              # how deep the pocket is cut from the top

LID_T = 3.0         # lid plate thickness
LID_LIP = 3.0       # depth of the lid's nesting rim
LID_LIP_W = 3.0     # width of that rim
LID_GAP = 0.4       # clearance so the lid actually seats

BOSS_R = 3.2        # screw boss outer radius
BOSS_PILOT = 1.35   # pilot hole radius -- M3 self-tapping
LID_HOLE = 1.7      # lid clearance hole radius for M3

USB_W, USB_H = 14.0, 12.0   # micro-USB opening. Generous on purpose: the plug's
                            # overmould has to clear the wall AND the ~10 mm of
                            # air between the wall and the ESP32's edge.
CAN_NOTCH_W = 14.0          # width of each open-top CAN harness notch

# Board footprints and where their PCB's min corner sits in inner coordinates.
# w = size along X, l = size along Y.
BOARDS = {
    "esp32":   dict(w=28.5, l=51.5, x=9.0,  y=10.0),
    "mcp2515": dict(w=28.0, l=40.0, x=45.0, y=10.0),
    "sn65":    dict(w=17.0, l=40.0, x=80.0, y=10.0),
    "shifter": dict(w=13.0, l=17.0, x=45.0, y=57.0),
}

INNER_W, INNER_D = 108.0, 85.0
OW, OD = INNER_W + 2 * WALL, INNER_D + 2 * WALL
OH = FLOOR + INNER_H

BOSS_INSET = 4.5
BOSSES = [(BOSS_INSET, BOSS_INSET),
          (INNER_W - BOSS_INSET, BOSS_INSET),
          (BOSS_INSET, INNER_D - BOSS_INSET),
          (INNER_W - BOSS_INSET, INNER_D - BOSS_INSET)]


def B(size, center):
    """Axis-aligned box from (size, center)."""
    m = _box(extents=size)
    m.apply_translation(center)
    return m


def cyl(r, h, center, sections=48):
    m = trimesh.creation.cylinder(radius=r, height=h, sections=sections)
    m.apply_translation(center)
    return m


def inner(x, y):
    """Inner-space (x, y) -> world (x, y)."""
    return WALL + x, WALL + y


def board_center(b):
    cx, cy = inner(b["x"] + b["w"] / 2, b["y"] + b["l"] / 2)
    return cx, cy


def union(meshes):
    return trimesh.boolean.union(meshes, engine="manifold")


def diff(a, cutters):
    return trimesh.boolean.difference([a] + cutters, engine="manifold")


# --------------------------------------------------------------------------
# BASE
# --------------------------------------------------------------------------
def build_base():
    solids, cutters = [], []

    # shell: outer block minus the cavity (cavity runs past the top -> open box)
    outer = B([OW, OD, OH], [OW / 2, OD / 2, OH / 2])
    cavity = B([INNER_W, INNER_D, INNER_H + 10],
               [OW / 2, OD / 2, FLOOR + (INNER_H + 10) / 2])
    shell = diff(outer, [cavity])
    solids.append(shell)

    # board platforms
    for b in BOARDS.values():
        cx, cy = board_center(b)
        solids.append(B([b["w"] + 2 * RIM, b["l"] + 2 * RIM, PLAT_H],
                        [cx, cy, FLOOR + PLAT_H / 2]))
        # pocket the PCB drops into, cut from the platform top downward
        cutters.append(B([b["w"] + FIT, b["l"] + FIT, POCKET_D + 6],
                         [cx, cy, FLOOR + PLAT_H - POCKET_D + (POCKET_D + 6) / 2]))
        # void under the PCB for header pins -- starts at the floor, never cuts it
        cutters.append(B([b["w"] - 2 * LEDGE, b["l"] - 2 * LEDGE, PLAT_H + 2],
                         [cx, cy, FLOOR + (PLAT_H + 2) / 2]))

    # screw bosses
    for bx, by in BOSSES:
        wx, wy = inner(bx, by)
        solids.append(cyl(BOSS_R, INNER_H, [wx, wy, FLOOR + INNER_H / 2]))
        cutters.append(cyl(BOSS_PILOT, INNER_H + 2, [wx, wy, FLOOR + INNER_H / 2 + 3]))

    base = union(solids)

    # --- openings -------------------------------------------------------
    # USB: enclosed hole on the -Y wall, lined up with the ESP32's connector.
    esp = BOARDS["esp32"]
    ux, _ = inner(esp["x"] + esp["w"] / 2, 0)
    pcb_top = FLOOR + PLAT_H - POCKET_D + PCB_T
    cutters.append(B([USB_W, WALL + 6, USB_H], [ux, WALL / 2, pcb_top + 1.5]))
    # ...and notch the ESP32 pocket's own retaining lip, which otherwise stands
    # square in the plug path at exactly connector height. Only the lip is
    # removed (from the PCB surface up); the ledge the board rests on stays.
    cutters.append(B([USB_W, RIM + 1.0, LIP + 2],
                     [ux, WALL + esp["y"] - RIM / 2, pcb_top + (LIP + 2) / 2]))

    # CAN harness entries: open-top notches on the -X and +X walls, so a
    # made-up harness drops in instead of having to be threaded through.
    notch_z = FLOOR + 12
    for wx in (WALL / 2, OW - WALL / 2):
        cutters.append(B([WALL + 6, CAN_NOTCH_W, INNER_H],
                         [wx, OD / 2, notch_z + INNER_H / 2]))

    return diff(base, cutters)


# --------------------------------------------------------------------------
# LID
# --------------------------------------------------------------------------
def text_mesh(s, height, depth, center_xy, font_size=14):
    """Extruded label. Returns None if the font path can't be built."""
    try:
        from matplotlib.textpath import TextPath
        from matplotlib.font_manager import FontProperties
        from shapely.geometry import Polygon
        from shapely.ops import unary_union

        fp = FontProperties(family="DejaVu Sans", weight="bold")
        tp = TextPath((0, 0), s, size=font_size, prop=fp)
        polys = []
        for verts, codes in tp.iter_segments(simplify=False, curves=True):
            pass
        # build polygons from the path's closed subpaths
        subpaths, cur = [], []
        for pts, code in tp.iter_segments(curves=True):
            if code == 1:                 # MOVETO
                if len(cur) > 2:
                    subpaths.append(cur)
                cur = [tuple(pts[-2:])]
            elif code in (2, 3, 4):       # LINETO / CURVE3 / CURVE4
                for i in range(0, len(pts), 2):
                    cur.append((pts[i], pts[i + 1]))
            elif code == 79:              # CLOSEPOLY
                if len(cur) > 2:
                    subpaths.append(cur)
                cur = []
        if len(cur) > 2:
            subpaths.append(cur)
        if not subpaths:
            return None

        shapes = [Polygon(p).buffer(0) for p in subpaths if len(p) > 2]
        geom = unary_union(shapes)
        # unary_union gives a Polygon or a MultiPolygon (one per glyph);
        # extrude_polygon only takes a single Polygon, so do them one by one.
        polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        parts = [trimesh.creation.extrude_polygon(p, height=depth) for p in polys]
        m = trimesh.util.concatenate(parts)
        c = m.bounds.mean(axis=0)
        m.apply_translation([center_xy[0] - c[0], center_xy[1] - c[1], height])
        return m
    except Exception as e:                # noqa: BLE001
        print(f"  (label skipped: {e})")
        return None


def build_lid():
    solids, cutters = [], []
    plate = B([OW, OD, LID_T], [OW / 2, OD / 2, LID_T / 2])
    solids.append(plate)

    # nesting rim on the underside
    lw, ld = INNER_W - LID_GAP, INNER_D - LID_GAP
    rim_outer = B([lw, ld, LID_LIP], [OW / 2, OD / 2, -LID_LIP / 2])
    rim_inner = B([lw - 2 * LID_LIP_W, ld - 2 * LID_LIP_W, LID_LIP + 2],
                  [OW / 2, OD / 2, -LID_LIP / 2])
    solids.append(diff(rim_outer, [rim_inner]))

    lid = union(solids)

    # screw holes + rim relief.
    # The nesting rim and the screw bosses both sit in the outer few mm of the
    # cavity, so without this relief the rim lands on top of the bosses and the
    # lid never closes. Cut a clearance pocket through the rim at each boss and
    # let the lid plate seat on the boss tops instead.
    for bx, by in BOSSES:
        wx, wy = inner(bx, by)
        cutters.append(cyl(LID_HOLE, LID_T + 4, [wx, wy, LID_T / 2]))
        cutters.append(cyl(BOSS_R + 0.6, LID_LIP + 1,
                           [wx, wy, -(LID_LIP + 1) / 2]))
        # countersink: cone opening upward at the lid's top face
        cs = trimesh.creation.cone(radius=3.1, height=3.1, sections=48)
        cs.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
        cs.apply_translation([wx, wy, LID_T])
        cutters.append(cs)

    # ventilation slots over the ESP32 / MCP2515 area
    for i in range(6):
        sx = 24 + i * 9.0
        cutters.append(B([3.0, 34.0, LID_T + 4], [sx, OD * 0.34, LID_T / 2]))

    cutters = [c for c in cutters if c is not None]
    lid = diff(lid, cutters)

    # raised label
    lbl = text_mesh("TinyLM-Guard", LID_T, 0.8, (OW / 2, OD * 0.80), font_size=11)
    if lbl is not None:
        lid = union([lid, lbl])
    return lid


# --------------------------------------------------------------------------
def report(name, m):
    ok = m.is_watertight and m.is_winding_consistent
    print(f"  {name:5s} {str(m.extents.round(1)):28s} "
          f"vol={m.volume/1000:7.1f} cm3  watertight={m.is_watertight} "
          f"winding_ok={m.is_winding_consistent} bodies={m.body_count}")
    return ok


def main():
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    print("building base ...")
    base = build_base()
    print("building lid ...")
    lid = build_lid()

    print("\nmesh validation:")
    ok = report("base", base) & report("lid", lid)

    base.export(f"{here}/tinylm_guard_base.stl")
    lid.export(f"{here}/tinylm_guard_lid.stl")
    print(f"\nwrote tinylm_guard_base.stl  ({os.path.getsize(here+'/tinylm_guard_base.stl')/1024:.0f} KB)")
    print(f"wrote tinylm_guard_lid.stl   ({os.path.getsize(here+'/tinylm_guard_lid.stl')/1024:.0f} KB)")
    print(f"\nouter size: {OW:.1f} x {OD:.1f} x {OH + LID_T:.1f} mm (assembled)")
    if not ok:
        print("\n!! mesh is not watertight -- do not print until fixed")
    return base, lid


if __name__ == "__main__":
    main()
