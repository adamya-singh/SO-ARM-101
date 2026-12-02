"""Jaw height at the grasp reach under both joint maps (bench check of 2026-12-02; simulation only, never moves the arm).

  targets          servo readings that put the grasp pocket over (0, 280) mm at given heights (corrected map's IK)
  predict P0..P5   the lowest point of the jaws that each joint map predicts for measured servo readings

The corrected map (measured_20261201_so101) is confirmed in the air at the survey pose and contradicted where the table
carried the arm (notes/level-check-20261201.md); a ruler under the jaws at the reach, held in the air, decides.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
SCENES = dict(corrected='bench_pick_replace_v1_so101_servo_lift100_rel30_m1201', old='bench_pick_replace_v1_so101_servo_lift100_rel30')


def predict(physical) -> dict:
    import mujoco
    from so_arm101_v2.contracts.bench import BenchConfig
    from so_arm101_v2.contracts.coordinates import JOINT_NAMES
    from so_arm101_v2.contracts.physical import physical_normalized_to_act
    from so_arm101_v2.physical.clearance import JAW_BODIES, lowest_point_m
    out = {}
    for key, name in SCENES.items():
        folder = ROOT / 'simulation_code/model' / name
        bench = BenchConfig.load(folder / 'bench_config.json')
        model = mujoco.MjModel.from_xml_path(str(folder / 'scene_bench_pick_replace_v1.xml')); data = mujoco.MjData(model)
        q = bench.joint_map_object.act_to_mujoco(physical_normalized_to_act(np.asarray(physical, dtype=np.float32)))
        for joint, value in zip(JOINT_NAMES, q):
            data.qpos[model.joint(joint).qposadr[0]] = float(value)
        mujoco.mj_forward(model, data)
        tips = [float(data.site(n).xpos[2]) for n in ('fixed_jaw_tip', 'moving_jaw_tip')]
        out[key] = dict(joint_map=bench.joint_map, lowest_jaw_mm=round(lowest_point_m(mujoco, model, data, JAW_BODIES) * 1000, 1), tip_sites_z_mm=[round(t * 1000, 1) for t in tips],
                        pitch_joints_deg=[round(float(np.degrees(v)), 1) for v in q[1:4]], wrist_roll_deg=round(float(np.degrees(q[4])), 1))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('targets'); t.add_argument('--xy', type=float, nargs=2, default=(0.0, 280.0)); t.add_argument('--heights', type=float, nargs='+', default=(60.0, 40.0, 20.0))
    t.add_argument('--grip', type=float, default=13.53)
    q = sub.add_parser('predict'); q.add_argument('physical', type=float, nargs=6)
    a = p.parse_args(argv)
    if a.cmd == 'predict':
        print(json.dumps(predict(a.physical), indent=1)); return 0
    import claude_arm
    kin = claude_arm.Kinematics()
    seed = kin.physical(np.asarray(kin.bench.viewing_qpos, dtype=np.float64))
    for z in a.heights:
        physical = kin.ik(np.array([a.xy[0], a.xy[1], z]) / 1000.0, 0.0, 5.0, seed, a.grip)
        seed = physical
        print(json.dumps(dict(pocket_height_mm=z, physical=[round(float(v), 2) for v in physical], predicted=predict(physical))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
