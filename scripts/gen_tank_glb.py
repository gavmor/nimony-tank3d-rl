#!/usr/bin/env python3
"""Generates a compact CC0 low-poly articulated glTF 2.0 binary tank asset
(`assets/tank.glb`) with three named nodes: `Hull`, `Turret`, and `Barrel`.

Vertex attributes: POSITION (VEC3), NORMAL (VEC3), COLOR_0 (VEC4).
COLOR_0.a == 0.0 marks team-tinted armor plates (multiplied by team tint in cgltf_shim.c);
COLOR_0.a == 1.0 marks literal-color hardware (tracks, road wheels, headlights, exhaust).
"""
import json
import math
import os
import struct


def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vcross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def vnorm(v):
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / l, v[1] / l, v[2] / l) if l > 1e-8 else (0.0, 1.0, 0.0)


class MeshBuilder:
    def __init__(self):
        self.pos = []
        self.nrm = []
        self.col = []

    def add_tri(self, p0, p1, p2, c):
        n = vnorm(vcross(vsub(p1, p0), vsub(p2, p0)))
        for p in (p0, p1, p2):
            self.pos.append(p)
            self.nrm.append(n)
            self.col.append(c)

    def add_quad(self, p0, p1, p2, p3, c):
        self.add_tri(p0, p1, p2, c)
        self.add_tri(p0, p2, p3, c)

    def add_prism(self, verts8, c):
        # verts8: bottom (0..3 CCW from below: -x-z, +x-z, +x+z, -x+z), top (4..7 same)
        b0, b1, b2, b3, t0, t1, t2, t3 = verts8
        self.add_quad(t0, t3, t2, t1, c)  # +Y top
        self.add_quad(b0, b1, b2, b3, c)  # -Y bottom
        self.add_quad(b1, t1, t2, b2, c)  # +X front
        self.add_quad(b3, t3, t0, b0, c)  # -X rear
        self.add_quad(b2, t2, t3, b3, c)  # +Z right
        self.add_quad(b0, t0, t1, b1, c)  # -Z left

    def add_box(self, cx, cy, cz, hx, hy, hz, c):
        v = [
            (cx - hx, cy - hy, cz - hz),
            (cx + hx, cy - hy, cz - hz),
            (cx + hx, cy - hy, cz + hz),
            (cx - hx, cy - hy, cz + hz),
            (cx - hx, cy + hy, cz - hz),
            (cx + hx, cy + hy, cz - hz),
            (cx + hx, cy + hy, cz + hz),
            (cx - hx, cy + hy, cz + hz),
        ]
        self.add_prism(v, c)

    def add_cyl_x(self, x0, x1, cy, cz, r0, r1, segs, c):
        ring0, ring1 = [], []
        for i in range(segs):
            a = 2.0 * math.pi * i / segs
            ca, sa = math.cos(a), math.sin(a)
            ring0.append((x0, cy + ca * r0, cz + sa * r0))
            ring1.append((x1, cy + ca * r1, cz + sa * r1))
        for i in range(segs):
            j = (i + 1) % segs
            self.add_quad(ring0[i], ring1[i], ring1[j], ring0[j], c)
            self.add_tri((x0, cy, cz), ring0[j], ring0[i], c)
            self.add_tri((x1, cy, cz), ring1[i], ring1[j], c)

    def add_cyl_z(self, cx, cy, z0, z1, r, segs, c):
        ring0, ring1 = [], []
        for i in range(segs):
            a = 2.0 * math.pi * i / segs
            ca, sa = math.cos(a), math.sin(a)
            ring0.append((cx + ca * r, cy + sa * r, z0))
            ring1.append((cx + ca * r, cy + sa * r, z1))
        for i in range(segs):
            j = (i + 1) % segs
            self.add_quad(ring0[i], ring0[j], ring1[j], ring1[i], c)
            self.add_tri((cx, cy, z0), ring0[i], ring0[j], c)
            self.add_tri((cx, cy, z1), ring1[j], ring1[i], c)


def build_hull():
    m = MeshBuilder()
    armor = (0.95, 0.95, 0.95, 0.0)        # team-tinted main armor
    armor_dk = (0.72, 0.72, 0.72, 0.0)     # team-tinted skirts/trim
    stripe = (1.15, 1.15, 0.95, 0.0)       # bright team stripe
    track = (0.14, 0.15, 0.17, 1.0)        # dark steel treads
    wheel = (0.24, 0.26, 0.28, 1.0)        # road wheels
    grille = (0.17, 0.19, 0.21, 1.0)       # engine deck
    lamp = (1.00, 0.94, 0.68, 1.0)         # headlights

    # Sloped main hull chassis (tapered nose glacis & rear bevel)
    hull_v = [
        (-2.05, -0.34, -1.10), (1.85, -0.34, -1.10),
        (1.85, -0.34, 1.10), (-2.05, -0.34, 1.10),
        (-1.88, 0.44, -1.04), (1.42, 0.44, -1.04),
        (1.42, 0.44, 1.04), (-1.88, 0.44, 1.04),
    ]
    m.add_prism(hull_v, armor)

    # Sloped front nose beak
    nose_v = [
        (1.85, -0.34, -1.06), (2.26, -0.02, -0.96),
        (2.26, -0.02, 0.96), (1.85, -0.34, 1.06),
        (1.42, 0.44, -1.04), (2.26, 0.14, -0.96),
        (2.26, 0.14, 0.96), (1.42, 0.44, 1.04),
    ]
    m.add_prism(nose_v, armor)

    # Armored side track skirts + track runs + 5 road wheels per side
    for sz in (-1.0, 1.0):
        m.add_box(0.0, -0.58, sz * 1.34, 2.12, 0.38, 0.32, track)
        m.add_box(0.02, -0.10, sz * 1.42, 2.16, 0.16, 0.24, armor_dk)
        for wx in (-1.62, -0.82, 0.0, 0.82, 1.62):
            m.add_cyl_z(wx, -0.62, sz * 1.34 - 0.35, sz * 1.34 + 0.35, 0.34, 8, wheel)

    # Racing stripe, engine deck grille, twin headlights, rear exhausts
    m.add_box(0.95, 0.47, 0.0, 0.72, 0.04, 0.34, stripe)
    m.add_box(-1.26, 0.47, 0.0, 0.56, 0.04, 0.76, grille)
    m.add_box(2.22, 0.16, -0.68, 0.08, 0.09, 0.15, lamp)
    m.add_box(2.22, 0.16, 0.68, 0.08, 0.09, 0.15, lamp)
    m.add_cyl_x(-2.22, -1.96, 0.24, -0.52, 0.11, 0.11, 6, grille)
    m.add_cyl_x(-2.22, -1.96, 0.24, 0.52, 0.11, 0.11, 6, grille)
    return m


def build_turret():
    m = MeshBuilder()
    armor = (1.06, 1.06, 1.06, 0.0)
    mantlet = (0.78, 0.78, 0.78, 0.0)
    cupola = (0.30, 0.32, 0.35, 1.0)
    rack = (0.20, 0.22, 0.24, 1.0)

    # Faceted wedge turret (narrower at front and top)
    tur_v = [
        (-1.12, -0.28, -0.82), (0.86, -0.28, -0.64),
        (0.86, -0.28, 0.64), (-1.12, -0.28, 0.82),
        (-0.96, 0.34, -0.66), (0.64, 0.34, -0.48),
        (0.64, 0.34, 0.48), (-0.96, 0.34, 0.66),
    ]
    m.add_prism(tur_v, armor)
    # Armored gun mantlet + commander cupola + rear bustle stowage
    m.add_box(0.84, 0.04, 0.0, 0.22, 0.24, 0.34, mantlet)
    m.add_box(-0.32, 0.41, -0.24, 0.26, 0.09, 0.26, cupola)
    m.add_box(-1.26, 0.06, 0.0, 0.18, 0.18, 0.58, rack)
    return m


def build_barrel():
    m = MeshBuilder()
    steel = (0.24, 0.27, 0.30, 1.0)
    dark = (0.15, 0.17, 0.19, 1.0)
    # Tapered main gun tube + bore evacuator + muzzle brake
    m.add_cyl_x(0.45, 2.68, 0.02, 0.0, 0.11, 0.085, 8, steel)
    m.add_cyl_x(1.22, 1.72, 0.02, 0.0, 0.15, 0.145, 8, dark)
    m.add_box(2.74, 0.02, 0.0, 0.18, 0.135, 0.145, dark)
    return m


def export_glb(out_path, parts):
    bin_chunks = bytearray()
    buffer_views = []
    accessors = []
    meshes = []
    nodes = []

    def append_blob(data_bytes):
        while len(bin_chunks) % 4 != 0:
            bin_chunks.append(0)
        offset = len(bin_chunks)
        bin_chunks.extend(data_bytes)
        bv_idx = len(buffer_views)
        buffer_views.append({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(data_bytes),
            "target": 34962,
        })
        return bv_idx

    for idx, (name, mb) in enumerate(parts):
        n = len(mb.pos)
        pos_b = b"".join(struct.pack("<3f", *p) for p in mb.pos)
        nrm_b = b"".join(struct.pack("<3f", *v) for v in mb.nrm)
        col_b = b"".join(struct.pack("<4f", *c) for c in mb.col)
        pmin = [min(p[k] for p in mb.pos) for k in range(3)]
        pmax = [max(p[k] for p in mb.pos) for k in range(3)]

        bv_p = append_blob(pos_b)
        bv_n = append_blob(nrm_b)
        bv_c = append_blob(col_b)

        acc_p = len(accessors)
        accessors.append({
            "bufferView": bv_p, "componentType": 5126, "count": n,
            "type": "VEC3", "min": pmin, "max": pmax,
        })
        acc_n = len(accessors)
        accessors.append({
            "bufferView": bv_n, "componentType": 5126, "count": n, "type": "VEC3",
        })
        acc_c = len(accessors)
        accessors.append({
            "bufferView": bv_c, "componentType": 5126, "count": n, "type": "VEC4",
        })

        meshes.append({
            "name": name,
            "primitives": [{
                "attributes": {"POSITION": acc_p, "NORMAL": acc_n, "COLOR_0": acc_c},
                "mode": 4,
            }],
        })
        nodes.append({"name": name, "mesh": idx})

    while len(bin_chunks) % 4 != 0:
        bin_chunks.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "nimony-tank3d-rl/gen_tank_glb.py (CC0)"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_chunks)}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_chunks), 0x004E4942))
        f.write(bin_chunks)
    print(f"Generated {out_path} ({total_len} bytes, nodes={[p[0] for p in parts]})")


if __name__ == "__main__":
    export_glb("assets/tank.glb", [
        ("Hull", build_hull()),
        ("Turret", build_turret()),
        ("Barrel", build_barrel()),
    ])
