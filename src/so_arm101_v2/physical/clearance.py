"""How far the arm's moving links are above the table at a pose, from the scene's geometry (kinematics only).

One implementation for the tools that move the real arm outside the policy runner (``tools/level_jog.py``,
``tools/level_server.py``, ``tools/claude_arm.py``). The height is only as true as the joint angles it is given:
pass angles obtained through the joint map that describes the real arm (``measured_20261201_so101`` since the
bubble-level check of 2026-12-01; under the map before it these heights were wrong by up to 55 mm).

The lowest point is taken over every geom of the named bodies: all vertices of a mesh, the corners of a box, the
surface of a sphere, capsule or cylinder. The table is z = 0 of the bench scenes.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

JAW_BODIES = ("gripper", "moving_jaw_so101_v1")                       # the gripper body carries the fixed jaw
MOVING_BODIES = ("lower_arm", "wrist", "gripper", "wrist_camera_mount", "moving_jaw_so101_v1")   # Menagerie SO-101 names

_BOX_CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)


def lowest_point_m(mujoco: Any, model: Any, data: Any, bodies: Iterable[str]) -> float:
    """Lowest z (metres) of the named bodies' geoms at the pose ``data`` holds (call mj_forward or mj_kinematics first)."""
    bodies = tuple(bodies)
    missing = [name for name in bodies if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) < 0]
    if missing:
        # A guard that silently measures nothing would pass every pose (the SO-100 scene names its links differently).
        raise ValueError(f"the model has no body named {missing}: clearance is defined for the Menagerie SO-101 scenes")
    geom = mujoco.mjtGeom
    low = np.inf
    for g in range(model.ngeom):
        if model.body(model.geom_bodyid[g]).name not in bodies:
            continue
        kind = int(model.geom_type[g])
        position = data.geom_xpos[g]
        rotation = data.geom_xmat[g].reshape(3, 3)
        size = model.geom_size[g]
        if kind == geom.mjGEOM_MESH:
            mesh = int(model.geom_dataid[g])
            vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
            z = float((vertices @ rotation.T + position)[:, 2].min())
        elif kind == geom.mjGEOM_BOX:
            z = float((position + (_BOX_CORNERS * size) @ rotation.T)[:, 2].min())
        elif kind == geom.mjGEOM_SPHERE:
            z = float(position[2] - size[0])
        elif kind == geom.mjGEOM_CAPSULE:
            z = float(position[2] - abs(rotation[2, 2]) * size[1] - size[0])
        elif kind == geom.mjGEOM_CYLINDER:
            # half-length along the axis plus the rim's reach below the axis
            z = float(position[2] - abs(rotation[2, 2]) * size[1] - np.hypot(rotation[2, 0], rotation[2, 1]) * size[0])
        else:
            z = float(position[2] - model.geom_rbound[g])      # anything else: its bounding sphere (conservative)
        low = min(low, z)
    if not np.isfinite(low):
        raise ValueError(f"the bodies {bodies} carry no geoms")
    return float(low)


__all__ = ["JAW_BODIES", "MOVING_BODIES", "lowest_point_m"]
