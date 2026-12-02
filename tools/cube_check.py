#!/usr/bin/env python3
"""Where the wrist camera says the cube is, under a joint map, for frames taken by tools/level_server.py (`frame`).

Pan and camera check of 2026-12-01: the cube is put at its nominal place by ruler (centred on the arm's midline,
8.5 in from the base's front edge). x off = pan (1 degree is about 5 mm at the cube); y off = reach geometry or camera.

  tools/cube_check.py [--maps measured_20260908b_so101 measured_20261201_so101] frames/<name>.json ...
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SCENE = ROOT / "simulation_code/model/bench_pick_replace_v1_so101_servo_lift100_rel30_m1201/scene_bench_pick_replace_v1.xml"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", type=Path, nargs="+")
    p.add_argument("--maps", nargs="+", default=["measured_20260908b_so101", "measured_20261201_so101"])
    args = p.parse_args(argv)
    import cv2
    from so_arm101_v2.contracts.bench import BenchConfig
    from so_arm101_v2.contracts.joint_map import load_joint_map
    from so_arm101_v2.contracts.physical import physical_normalized_to_act
    from so_arm101_v2.physical import placement as P
    from so_arm101_v2.physical.lerobot_backend import observation_from_bgr
    bench = BenchConfig.load(SCENE.parent / "bench_config.json")
    nominal = np.asarray(bench.cube_center[:2], dtype=float) * 1000.0
    out = []
    for record in args.records:
        r = json.loads(record.read_text())
        bgr = cv2.imread(str(record.parent / r["frame"]))
        obs = observation_from_bgr(bgr, bench.lens_model)
        act = physical_normalized_to_act(r["physical_normalized"])
        row = dict(frame=r["frame"], label=r["label"], physical=[round(v, 2) for v in r["physical_normalized"]], nominal_xy_mm=nominal.round(1).tolist())
        for name in args.maps:
            cam_pos, cam_mat = P.camera_pose_at_qpos(SCENE, load_joint_map(name).act_to_mujoco(act))
            found = P.locate_cube(obs, bench.lens_model, cam_pos, cam_mat)
            if found.get("found"):
                xy = np.asarray(found["cube_xy_mm"])
                row[name] = dict(cube_xy_mm=xy.tolist(), off_xy_mm=(xy - nominal).round(1).tolist(), clipped=found["clipped_at_frame_edge"],
                                 pan_equivalent_deg=round(float(np.degrees(np.arctan2(xy[0] - nominal[0], nominal[1]))), 2))
            else:
                row[name] = dict(found=False, reason=found.get("reason"))
        out.append(row)
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
