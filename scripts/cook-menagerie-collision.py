# Run with: uv run --no-project --with mujoco==4.0.1 --with scipy==1.18.1 \
#   --with trimesh==5.2.2 --with numpy==2.5.5 \
#   python scripts/cook-menagerie-collision.py /path/to/mujoco_menagerie
"""Cook collision geometry in link coordinates from Menagerie eea4c7431b63da8278b0ff31638e0b0e941cec0e."""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def cook(points):
    points = np.unique(points.astype(float), axis=0)
    points = points[ConvexHull(points).vertices]
    full = ConvexHull(points)
    # A triangulated convex polyhedron with 34 vertices has at most 64 faces.
    if len(points) <= 34:
        return points, 0.0
    best = None
    for seed in range(min(12, len(full.simplices))):
        chosen = list(full.simplices[seed])
        chosen.append(int(np.argmin(points @ full.equations[seed, :3])))
        candidate = refine(points, chosen)
        if best is None or candidate[1] < best[1]:
            best = candidate
    return best


def refine(points, chosen):
    while True:
        subset = points[chosen]
        hull = ConvexHull(subset)
        surface = trimesh.Trimesh(subset, hull.simplices, process=False)
        _, distance, _ = trimesh.proximity.closest_point_naive(surface, points)
        inside = (points @ hull.equations[:, :3].T + hull.equations[:, 3] <= 1e-10).all(axis=1)
        distance[inside] = 0
        farthest = int(distance.argmax())
        if len(chosen) == 34 or distance[farthest] == 0:
            # Distance to a convex set is convex: its maximum on the full hull
            # is attained at a vertex. The reverse distance is zero by inclusion.
            return subset, float(distance[farthest])
        chosen.append(farthest)


def cook_model(source, destination):
    model = mujoco.MjModel.from_xml_path(str(source))
    meshes = []
    for i in range(model.ngeom):
        if not (model.geom_contype[i] or model.geom_conaffinity[i]):
            continue
        link = model.body(model.geom_bodyid[i]).name
        if not model.geom_bodyid[i]:
            continue
        kind = mujoco.mjtGeom(int(model.geom_type[i])).name.removeprefix("mjGEOM_").lower()
        w, x, y, z = model.geom_quat[i]
        rotation = Rotation.from_quat([x, y, z, w])
        position = model.geom_pos[i]
        size = model.geom_size[i]
        name = model.geom(i).name or f"{link}-{i}"
        if kind == "mesh":
            j = model.geom_dataid[i]
            start = model.mesh_vertadr[j]
            points, error = cook(model.mesh_vert[start:start + model.mesh_vertnum[j]])
            name = model.mesh(j).name
            error_mm = error * 1830
            print(f"{name:7} {len(points):2} vertices {error_mm:.6f} mm at 1.83x", file=sys.stderr)
            if error_mm > 2:
                raise ValueError(f"{name} exceeds the 2 mm race-scale hull error limit")
            shape = dict(kind="hull", points=(rotation.apply(points) + position).tolist())
        elif kind == "cylinder":
            theta = np.arange(24) * (2 * np.pi / 24)
            points = [[size[0] * np.cos(t), size[0] * np.sin(t), z] for z in (-size[1], size[1]) for t in theta]
            shape = dict(kind="hull", points=(rotation.apply(points) + position).tolist())
        elif kind == "capsule":
            a, b = rotation.apply([[0, 0, -size[1]], [0, 0, size[1]]]) + position
            shape = dict(kind=kind, a=a.tolist(), b=b.tolist(), radius=float(size[0]))
        elif kind == "sphere":
            shape = dict(kind=kind, center=position.tolist(), radius=float(size[0]))
        elif kind == "box":
            shape = dict(kind=kind, center=position.tolist(), quaternion=[x, y, z, w], halfExtents=size.tolist())
        else:
            raise ValueError(f"Unsupported geometry: {kind}")
        meshes.append(dict(name=name, link=link, contype=int(model.geom_contype[i]),
                           conaffinity=int(model.geom_conaffinity[i]), **shape))
    destination.write_text("[\n" + ",\n".join(json.dumps(mesh, separators=(",", ":")) for mesh in meshes) + "\n]\n")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    output = Path(__file__).resolve().parents[1] / "src"
    for name, xml in (
        ("go1", "unitree_go1/go1.xml"),
        ("berkeley", "berkeley_humanoid/berkeley_humanoid.xml"),
        ("op3", "robotis_op3/op3.xml"),
    ):
        cook_model(root / xml, output / f"{name}-collision-meshes.json")
