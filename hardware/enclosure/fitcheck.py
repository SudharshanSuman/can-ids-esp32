#!/usr/bin/env python3
"""Fit checks. Catches the things that only show up after you've already
spent three hours printing: parts that interfere, boards that don't fit their
pocket, and openings that landed in the wrong place.
"""
import numpy as np
import trimesh

import enclosure as E

FAIL = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)


def main():
    base = trimesh.load("tinylm_guard_base.stl")
    lid = trimesh.load("tinylm_guard_lid.stl")

    print("mesh integrity")
    for n, m in (("base", base), ("lid", lid)):
        check(f"{n} watertight", m.is_watertight)
        check(f"{n} consistent winding", m.is_winding_consistent)
        check(f"{n} single body", m.body_count == 1, f"bodies={m.body_count}")
        check(f"{n} positive volume", m.volume > 0, f"{m.volume/1000:.1f} cm3")

    print("\nassembly interference")
    # seat the lid: plate underside rests on the wall/boss tops at z = OH
    seated = lid.copy()
    seated.apply_translation([0, 0, E.OH])
    inter = trimesh.boolean.intersection([base, seated], engine="manifold")
    vol = 0.0 if inter.is_empty else inter.volume
    check("lid seats without interfering with base", vol < 1.0,
          f"overlap volume = {vol:.3f} mm3")

    print("\nboard pockets (does the PCB physically drop in?)")
    ledge_z = E.FLOOR + E.PLAT_H - E.POCKET_D
    for name, b in E.BOARDS.items():
        cx, cy = E.board_center(b)
        # a slab the size of the real PCB, sitting on the ledge
        pcb = E.B([b["w"], b["l"], E.PCB_T], [cx, cy, ledge_z + E.PCB_T / 2])
        hit = trimesh.boolean.intersection([base, pcb], engine="manifold")
        v = 0.0 if hit.is_empty else hit.volume
        check(f"{name} PCB clears its pocket", v < 1.0, f"overlap = {v:.3f} mm3")

    print("\nopenings")
    # USB opening must actually line up with the ESP32's board edge
    esp = E.BOARDS["esp32"]
    ux, _ = E.inner(esp["x"] + esp["w"] / 2, 0)
    pcb_top = E.FLOOR + E.PLAT_H - E.POCKET_D + E.PCB_T
    # probe the whole plug path: from outside the wall to the ESP32's board edge
    y0, y1 = -4.0, E.WALL + esp["y"]
    probe = E.B([6, y1 - y0, 3], [ux, (y0 + y1) / 2, pcb_top + 1.5])
    hit = trimesh.boolean.intersection([base, probe], engine="manifold")
    v = 0.0 if hit.is_empty else hit.volume
    check("USB opening is clear through the wall", v < 1.0, f"obstruction = {v:.2f} mm3")

    # each CAN notch should be open from outside to inside
    for side, wx in (("-X (OBD/untrusted)", 0.0), ("+X (ECU/trusted)", E.OW)):
        probe = E.B([E.WALL + 8, 6, 6],
                    [wx, E.OD / 2, E.FLOOR + 12 + 6])
        hit = trimesh.boolean.intersection([base, probe], engine="manifold")
        v = 0.0 if hit.is_empty else hit.volume
        check(f"CAN notch {side} is open", v < 1.0, f"obstruction = {v:.2f} mm3")

    print("\nprintability")
    check("base fits a 220x220 bed", base.extents[0] < 220 and base.extents[1] < 220,
          f"{base.extents[0]:.0f} x {base.extents[1]:.0f} mm")
    check("no wall thinner than 1.2 mm by design",
          min(E.WALL, E.FLOOR, E.RIM - E.FIT / 2, E.LID_T) >= 1.2,
          f"thinnest = {min(E.WALL, E.FLOOR, E.RIM - E.FIT/2, E.LID_T):.2f} mm")

    print("\n" + ("ALL CHECKS PASSED" if not FAIL else f"{len(FAIL)} FAILED: {FAIL}"))
    return not FAIL


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
