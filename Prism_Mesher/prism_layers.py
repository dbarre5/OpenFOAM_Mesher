#!/usr/bin/env python3
"""Extrude prism layers from an OBJ surface and write an OpenFOAM polyMesh.

Example:
    python prism_layers.py body.obj -o case --layers 5 --first-height 0.001 --ratio 1.2

Triangles give triangular prisms, quads give hexahedra, n-gons give n-gonal prisms.
Patches: wall (input surface), outer (top of the layers), sides (open edges, if any).
No self-intersection / collision detection yet.
"""
import argparse
import sys
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------- input
def read_obj(path):
    points, faces = [], []
    with open(path) as fh:
        for line in fh:
            tok = line.split()
            if not tok:
                continue
            if tok[0] == "v":
                points.append([float(x) for x in tok[1:4]])
            elif tok[0] == "f":
                loop = []
                for t in tok[1:]:
                    i = int(t.split("/")[0])
                    loop.append(i - 1 if i > 0 else len(points) + i)
                faces.append(loop)
    if not faces:
        sys.exit("No faces found in OBJ")
    return np.array(points, float), faces


def clean(points, faces, merge_tol):
    """Weld coincident vertices, drop collapsed faces and unused vertices."""
    tol = merge_tol * max(np.ptp(points, axis=0).max(), 1e-30)
    keys = np.round((points - points.min(axis=0)) / max(tol, 1e-30)).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    new_faces = []
    for f in faces:
        loop = [int(inverse[v]) for v in f]
        loop = [v for i, v in enumerate(loop) if v != loop[i - 1]]
        if len(loop) >= 3:
            new_faces.append(loop)
    used = sorted({v for f in new_faces for v in f})
    remap = {v: i for i, v in enumerate(used)}
    return points[first][used], [[remap[v] for v in f] for f in new_faces]


def edge_map(faces):
    """edge -> [(face, a, b)], with (a, b) in that face's winding order."""
    edges = {}
    for fi, f in enumerate(faces):
        for i, a in enumerate(f):
            b = f[(i + 1) % len(f)]
            edges.setdefault((min(a, b), max(a, b)), []).append((fi, a, b))
    for e, uses in edges.items():
        if len(uses) > 2:
            sys.exit(f"Non-manifold edge {e}: shared by {len(uses)} faces")
        if len(uses) == 2 and uses[0][1] == uses[1][1]:
            sys.exit(f"Inconsistent face orientation at edge {e}; fix the OBJ normals")
    return edges


# ---------------------------------------------------------------- geometry
def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def area_vector(p):
    """Area vector and centre of a polygon (triangle fan about the vertex mean)."""
    c = p.mean(axis=0)
    tri = 0.5 * np.cross(p - c, np.roll(p, -1, axis=0) - c)
    s = tri.sum(axis=0)
    w = np.linalg.norm(tri, axis=1)
    centres = (p + np.roll(p, -1, axis=0) + c) / 3.0
    centre = (w[:, None] * centres).sum(axis=0) / w.sum() if w.sum() > 0 else c
    return s, centre


def orient(points, faces, closed, direction):
    """Reorder face loops so that their normals point in the extrusion direction."""
    flip = direction == "inward"
    if closed:
        # signed volume < 0 means the OBJ normals point into the body
        o = points.mean(axis=0)
        vol = sum(np.dot(s, c - o) for s, c in (area_vector(points[f]) for f in faces)) / 3
        if vol < 0:
            flip = not flip
    return [f[::-1] for f in faces] if flip else faces


def vertex_directions(points, faces):
    """Angle-weighted vertex normals, nudged toward the worst face where needed."""
    normals = np.zeros_like(points)
    around = [[] for _ in points]
    for f in faces:
        s, _ = area_vector(points[f])
        n = unit(s)
        if not n.any():
            sys.exit("Zero-area face in input surface")
        for i, v in enumerate(f):
            a = unit(points[f[i - 1]] - points[v])
            b = unit(points[f[(i + 1) % len(f)]] - points[v])
            normals[v] += np.arccos(np.clip(np.dot(a, b), -1, 1)) * n
            around[v].append(n)

    worst = np.ones(len(points))
    for v in range(len(points)):
        d = unit(normals[v])
        N = np.array(around[v])
        best, best_dot = d, (N @ d).min()
        if best_dot < 0.9:  # sharp feature: try to improve visibility
            for it in range(100):
                d = unit(d + 0.5 / (1 + 0.2 * it) * N[np.argmin(N @ d)])
                if (N @ d).min() > best_dot:
                    best, best_dot = d, (N @ d).min()
        normals[v], worst[v] = best, best_dot
    return normals, worst


def stretch(directions, worst, max_stretch=2.0):
    """Lengthen vertex steps so layer heights are measured normal to the faces."""
    scale = 1.0 / np.clip(worst, 1.0 / max_stretch, 1.0)
    return directions * scale[:, None]


# ---------------------------------------------------------------- mesh
def build_mesh(points, faces, directions, heights):
    nv, nf, nl = len(points), len(faces), len(heights)
    offsets = np.concatenate([[0.0], np.cumsum(heights)])
    mesh_points = np.vstack([points + t * directions for t in offsets])

    def pid(v, k):
        return k * nv + v

    def cid(f, k):
        return k * nf + f

    def side(a, b, k):  # normal points out of the face that traverses a -> b
        return [pid(a, k), pid(b, k), pid(b, k + 1), pid(a, k + 1)]

    edges = edge_map(faces)
    internal, wall, outer, sides = [], [], [], []

    for k in range(nl - 1):  # faces between layers
        for f, loop in enumerate(faces):
            internal.append((cid(f, k), cid(f, k + 1), [pid(v, k + 1) for v in loop]))

    for uses in edges.values():
        if len(uses) == 2:
            (f1, a, b), (f2, _, _) = sorted(uses)
            for k in range(nl):
                internal.append((cid(f1, k), cid(f2, k), side(a, b, k)))
        else:
            f1, a, b = uses[0]
            for k in range(nl):
                sides.append((cid(f1, k), side(a, b, k)))

    for f, loop in enumerate(faces):
        wall.append((cid(f, 0), [pid(v, 0) for v in loop[::-1]]))
        outer.append((cid(f, nl - 1), [pid(v, nl) for v in loop]))

    internal.sort(key=lambda x: (x[0], x[1]))  # OpenFOAM upper-triangular order
    patches = [("wall", "wall", wall), ("outer", "patch", outer)]
    if sides:
        patches.append(("sides", "patch", sides))
    return mesh_points, internal, patches, nf * nl


def cell_volumes(points, internal, patches, ncells):
    uses = [[] for _ in range(ncells)]  # (outward area vector, face centre)
    for own, nei, f in internal:
        s, c = area_vector(points[f])
        uses[own].append((s, c))
        uses[nei].append((-s, c))
    for _, _, plist in patches:
        for own, f in plist:
            uses[own].append(area_vector(points[f]))
    vol = np.zeros(ncells)
    bad_pyramids = 0
    for i, faces in enumerate(uses):
        centre = np.mean([c for _, c in faces], axis=0)
        pyr = [np.dot(s, c - centre) / 3 for s, c in faces]
        vol[i] = sum(pyr)
        bad_pyramids += min(pyr) <= 0
    return vol, bad_pyramids


# ---------------------------------------------------------------- output
def header(cls, obj, location="constant/polyMesh"):
    return (f"FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {cls};\n"
            f'    location "{location}";\n    object {obj};\n}}\n\n')


def write_list(path, cls, rows):
    with open(path, "w") as fh:
        fh.write(header(cls, path.name))
        fh.write(f"{len(rows)}\n(\n")
        fh.writelines(r + "\n" for r in rows)
        fh.write(")\n")


def write_polymesh(case, points, internal, patches):
    mesh = case / "constant" / "polyMesh"
    mesh.mkdir(parents=True, exist_ok=True)
    boundary_faces = [x for _, _, plist in patches for x in plist]
    all_faces = [f for _, _, f in internal] + [f for _, f in boundary_faces]
    write_list(mesh / "points", "vectorField",
               [f"({p[0]:.12g} {p[1]:.12g} {p[2]:.12g})" for p in points])
    write_list(mesh / "faces", "faceList",
               [f"{len(f)}({' '.join(map(str, f))})" for f in all_faces])
    write_list(mesh / "owner", "labelList",
               [str(x[0]) for x in internal] + [str(x[0]) for x in boundary_faces])
    write_list(mesh / "neighbour", "labelList", [str(x[1]) for x in internal])
    start, rows = len(internal), []
    for name, ptype, plist in patches:
        rows.append(f"    {name}\n    {{\n        type {ptype};\n"
                    f"        nFaces {len(plist)};\n        startFace {start};\n    }}")
        start += len(plist)
    write_list(mesh / "boundary", "polyBoundaryMesh", rows)

    # minimal system files so checkMesh runs; existing files are left alone
    system = case / "system"
    system.mkdir(exist_ok=True)
    stubs = {
        "controlDict": "application checkMesh;\nstartFrom startTime;\nstartTime 0;\n"
                       "stopAt endTime;\nendTime 1;\ndeltaT 1;\nwriteControl timeStep;\n"
                       "writeInterval 1;\n",
        "fvSchemes": "ddtSchemes {}\ngradSchemes {}\ndivSchemes {}\nlaplacianSchemes {}\n"
                     "interpolationSchemes {}\nsnGradSchemes {}\n",
        "fvSolution": "",
    }
    for name, body in stubs.items():
        if not (system / name).exists():
            (system / name).write_text(header("dictionary", name, "system") + body)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("obj")
    ap.add_argument("-o", "--case", default="case", help="OpenFOAM case directory")
    ap.add_argument("-n", "--layers", type=int, default=5, help="number of cells through the layer")
    ap.add_argument("-r", "--ratio", type=float, default=1.2, help="expansion ratio")
    ap.add_argument("-f", "--first-height", type=float, required=True,
                    help="first cell height, in OBJ units")
    ap.add_argument("--direction", choices=["outward", "inward"], default="outward",
                    help="relative to the body if closed, else to the OBJ face normals")
    ap.add_argument("--merge-tol", type=float, default=1e-8,
                    help="vertex weld tolerance relative to model size")
    args = ap.parse_args()
    if args.layers < 1 or args.ratio <= 0 or args.first_height <= 0:
        ap.error("layers must be >= 1; ratio and first height must be positive")

    points, faces = clean(*read_obj(args.obj), args.merge_tol)
    closed = all(len(u) == 2 for u in edge_map(faces).values())
    faces = orient(points, faces, closed, args.direction)
    directions, worst = vertex_directions(points, faces)
    directions = stretch(directions, worst)
    heights = args.first_height * args.ratio ** np.arange(args.layers)

    mpoints, internal, patches, ncells = build_mesh(points, faces, directions, heights)
    vol, bad = cell_volumes(mpoints, internal, patches, ncells)
    write_polymesh(Path(args.case), mpoints, internal, patches)

    print(f"surface: {len(points)} points, {len(faces)} faces, {'closed' if closed else 'open'}")
    print(f"layers:  {args.layers}, total thickness {heights.sum():.6g}, last cell {heights[-1]:.6g}")
    print(f"mesh:    {ncells} cells, {len(mpoints)} points, min volume {vol.min():.3e}")
    if (worst <= 0).any():
        print(f"WARNING: {(worst <= 0).sum()} vertices have no valid extrusion direction")
    if (vol <= 0).any() or bad:
        print(f"WARNING: {(vol <= 0).sum()} negative-volume cells, {bad} cells with inverted face pyramids")
    print(f"written to {Path(args.case) / 'constant' / 'polyMesh'}")


if __name__ == "__main__":
    main()
