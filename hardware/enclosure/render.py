#!/usr/bin/env python3
"""Render preview images of the enclosure so the geometry can be eyeballed
before anything is sent to a printer."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import enclosure as E


def shade(mesh, base_rgb, light=(0.45, 0.35, 0.82)):
    """Flat lambert shading per triangle."""
    n = mesh.face_normals
    l = np.array(light, dtype=float)
    l /= np.linalg.norm(l)
    inten = 0.35 + 0.65 * np.clip(n @ l, 0, 1)
    return np.clip(np.array(base_rgb)[None, :] * inten[:, None], 0, 1)


def draw(ax, mesh, rgb, elev=32, azim=-56, zoom=1.0):
    tris = mesh.vertices[mesh.faces]
    pc = Poly3DCollection(tris, facecolors=shade(mesh, rgb),
                          edgecolors=(0, 0, 0, 0.14), linewidths=0.16)
    ax.add_collection3d(pc)
    b = mesh.bounds
    ctr = b.mean(axis=0)
    r = (b[1] - b[0]).max() / 2 * zoom
    ax.set_xlim(ctr[0] - r, ctr[0] + r)
    ax.set_ylim(ctr[1] - r, ctr[1] + r)
    ax.set_zlim(ctr[2] - r, ctr[2] + r)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1, 1, 1))
    ax.set_proj_type("ortho")
    ax.set_axis_off()


ORANGE = (0.96, 0.62, 0.20)
STEEL = (0.55, 0.68, 0.82)


def main():
    base = trimesh.load("tinylm_guard_base.stl")
    lid = trimesh.load("tinylm_guard_lid.stl")

    fig = plt.figure(figsize=(15, 11), facecolor="white")

    ax = fig.add_subplot(2, 2, 1, projection="3d")
    draw(ax, base, ORANGE, elev=38, azim=-58)
    ax.set_title("Base — board pockets, screw bosses, cable notches",
                 fontsize=11, weight="bold")

    ax = fig.add_subplot(2, 2, 2, projection="3d")
    draw(ax, base, ORANGE, elev=89, azim=-90, zoom=0.82)
    ax.set_title("Base — top view (board layout)", fontsize=11, weight="bold")

    ax = fig.add_subplot(2, 2, 3, projection="3d")
    lid_up = lid.copy()
    lid_up.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    draw(ax, lid_up, STEEL, elev=34, azim=-58)
    ax.set_title("Lid — underside (nesting rim)", fontsize=11, weight="bold")

    ax = fig.add_subplot(2, 2, 4, projection="3d")
    lid_ex = lid.copy()
    lid_ex.apply_translation([0, 0, E.OH + 26])
    combo = trimesh.util.concatenate([base, lid_ex])
    tris = combo.vertices[combo.faces]
    cols = np.vstack([shade(base, ORANGE), shade(lid_ex, STEEL)])
    pc = Poly3DCollection(tris, facecolors=cols,
                          edgecolors=(0, 0, 0, 0.14), linewidths=0.16)
    ax.add_collection3d(pc)
    b = combo.bounds
    ctr = b.mean(axis=0)
    r = (b[1] - b[0]).max() / 2
    ax.set_xlim(ctr[0] - r, ctr[0] + r)
    ax.set_ylim(ctr[1] - r, ctr[1] + r)
    ax.set_zlim(ctr[2] - r, ctr[2] + r)
    ax.view_init(elev=22, azim=-60)
    ax.set_box_aspect((1, 1, 1))
    ax.set_proj_type("ortho")
    ax.set_axis_off()
    ax.set_title("Exploded assembly", fontsize=11, weight="bold")

    fig.suptitle("TinyLM-Guard enclosure  —  "
                 f"{E.OW:.1f} × {E.OD:.1f} × {E.OH + E.LID_T:.1f} mm assembled",
                 fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig("enclosure_preview.png", dpi=115, facecolor="white")
    print("wrote enclosure_preview.png")

    # --- annotated footprint plan, to check pocket placement ------------
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    ax2.add_patch(plt.Rectangle((0, 0), E.OW, E.OD, fc="#f4f4f4", ec="k", lw=1.6))
    ax2.add_patch(plt.Rectangle((E.WALL, E.WALL), E.INNER_W, E.INNER_D,
                                fc="white", ec="k", lw=1.0, ls="--"))
    for name, b in E.BOARDS.items():
        x, y = E.inner(b["x"], b["y"])
        ax2.add_patch(plt.Rectangle((x - E.RIM, y - E.RIM),
                                    b["w"] + 2 * E.RIM, b["l"] + 2 * E.RIM,
                                    fc="#ffe0b8", ec="#c86a00", lw=1.2))
        ax2.add_patch(plt.Rectangle((x, y), b["w"], b["l"],
                                    fc="#2e7d32", alpha=.55, ec="#14401a", lw=1.2))
        ax2.text(x + b["w"] / 2, y + b["l"] / 2,
                 f"{name}\n{b['w']}×{b['l']}", ha="center", va="center",
                 fontsize=9, weight="bold", color="white")
    for bx, by in E.BOSSES:
        wx, wy = E.inner(bx, by)
        ax2.add_patch(plt.Circle((wx, wy), E.BOSS_R, fc="#9e9e9e", ec="k", lw=1))
    ax2.set_xlim(-6, E.OW + 6)
    ax2.set_ylim(-6, E.OD + 6)
    ax2.set_aspect("equal")
    ax2.set_title("Board layout plan (green = PCB, orange = pocket wall, grey = screw boss)",
                  fontsize=12, weight="bold")
    ax2.set_xlabel("mm")
    ax2.set_ylabel("mm")
    ax2.grid(alpha=.25)
    fig2.tight_layout()
    fig2.savefig("enclosure_layout.png", dpi=120, facecolor="white")
    print("wrote enclosure_layout.png")


if __name__ == "__main__":
    main()
