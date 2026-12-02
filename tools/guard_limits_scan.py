#!/usr/bin/env python3
"""Where the scripted teacher's COMMANDS put the jaws, for calibrating the physical runner's workspace guard.

Simulation only, CPU only (nothing is rendered), never touches hardware. For a bench scene it draws placements from
the scene's placement regime, runs the privileged teacher on each (as the suite screen does), and passes every
executed command through the scene's joint map and kinematics, exactly as ``physical/guards.py`` does with the
command the runner is about to send. It reports the lowest commanded jaw-tip height and the extent of the commanded
jaw midpoint, over the episodes the teacher completes, next to the guard's present limits.

``--also-map NAME`` passes the same commands through a second joint map on the same model: for a scene built on the
old joint map this shows where those commands put the real jaws (the corrected map is the real arm's geometry).

  PYTHONNOUSERSITE=1 PYTHONPATH=src python tools/guard_limits_scan.py --model <scene.xml> --count 600 --workers 8 --out <json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _episode(task):
    model_path, index, centre, yaw, offset, also_map = task
    from so_arm101_v2.contracts.joint_map import load_joint_map
    from so_arm101_v2.contracts.physical import act_to_physical_normalized
    from so_arm101_v2.contracts.pick_place import PickPlaceEvaluationState, evaluate_pick_place_step, load_pick_place_contract
    from so_arm101_v2.physical.guards import _Kinematics
    from so_arm101_v2.simulation.adapter import MujocoTaskAdapter
    from so_arm101_v2.simulation.bench import bench_suite
    from so_arm101_v2.simulation.privileged import PrivilegedStagedController

    adapter = MujocoTaskAdapter(model_path)
    try:
        bench = adapter.bench
        scenario = bench_suite(bench, [offset], label="guard_scan", repeats=1, square_centers=[centre], square_yaws=[yaw]).scenarios[0]
        contract = load_pick_place_contract("bench_pick_replace_v1", bench_config=bench)
        kinematics = _Kinematics(model_path)
        maps = [bench.joint_map_object] + ([load_joint_map(also_map)] if also_map else [])
        adapter.reset(scenario)
        controller = PrivilegedStagedController()
        controller.reset(adapter)
        state = PickPlaceEvaluationState()
        rows = [[] for _ in maps]           # per map: (tip height, midpoint x, midpoint y) of each executed command
        measured_low = np.inf
        ok, reason = False, "incomplete"
        for _ in range(contract.max_actions):
            command = adapter.apply_policy_command(controller.predict(None, adapter.current_act(), adapter))
            for k, joint_map in enumerate(maps):
                middle, tip = kinematics.jaw(joint_map.act_to_mujoco(command.executed_act))
                rows[k].append((tip, float(middle[0]), float(middle[1])))
            adapter.advance_control_period()
            measured_low = min(measured_low, float(min(adapter.data.site("fixed_jaw_tip").xpos[2], adapter.data.site("moving_jaw_tip").xpos[2])))
            measurement, _ = adapter.pick_place_measurement(command)
            state, result = evaluate_pick_place_step(contract, measurement, state)
            if result.invalidated:
                reason = "safety_invalidation"
                break
            if result.terminated or result.truncated:
                ok, reason = bool(result.success), "success" if result.success else "incomplete"
                break
        out = dict(index=index, centre=list(centre), yaw_deg=float(np.degrees(yaw)), ok=ok, reason=reason, steps=len(rows[0]),
                   measured_min_tip_m=measured_low)
        for k, joint_map in enumerate(maps):
            a = np.asarray(rows[k])
            low = int(np.argmin(a[:, 0]))
            out[joint_map.name] = dict(min_tip_m=float(a[low, 0]), min_tip_step=low, x=[float(a[:, 1].min()), float(a[:, 1].max())],
                                       y=[float(a[:, 2].min()), float(a[:, 2].max())])
        first = np.asarray(act_to_physical_normalized(adapter.current_act()))
        out["final_physical"] = [round(float(v), 2) for v in first]
        return out
    except (RuntimeError, ValueError) as exc:
        return dict(index=index, centre=list(centre), yaw_deg=float(np.degrees(yaw)), ok=False, reason=f"error: {str(exc)[:120]}")
    finally:
        adapter.close()


def summarize(episodes: list[dict], name: str) -> dict:
    done = [e for e in episodes if e["ok"]]
    tips = np.asarray([e[name]["min_tip_m"] for e in done])
    return dict(
        episodes=len(done),
        min_tip_m=dict(lowest=round(float(tips.min()), 4), p01=round(float(np.percentile(tips, 1)), 4), median=round(float(np.median(tips)), 4),
                       highest=round(float(tips.max()), 4)),
        lowest_episode=done[int(np.argmin(tips))]["index"],
        midpoint_x_m=[round(min(e[name]["x"][0] for e in done), 4), round(max(e[name]["x"][1] for e in done), 4)],
        midpoint_y_m=[round(min(e[name]["y"][0] for e in done), 4), round(max(e[name]["y"][1] for e in done), 4)])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--count", type=int, default=600, help="placements drawn (the teacher completes most, not all)")
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--also-map", default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    from so_arm101_v2.contracts.bench import scene_bench_config, scene_dependency_hash
    from so_arm101_v2.contracts.placement import PlacementRegime, placement_draws
    from so_arm101_v2.physical.guards import EpisodeGuards, GuardLimits
    from dataclasses import asdict

    bench = scene_bench_config(args.model)
    regime = PlacementRegime.from_mapping(bench.placement)
    draws = placement_draws(args.seed, args.count, regime)
    rng = np.random.default_rng(args.seed)
    tasks = [(str(args.model), i, (x, y), yaw, tuple(float(v) for v in rng.uniform(-regime.cube_offset_m, regime.cube_offset_m, size=2)), args.also_map)
             for i, (x, y, yaw) in enumerate(draws)]
    if args.workers > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            episodes = list(pool.map(_episode, tasks, chunksize=4))
    else:
        episodes = [_episode(t) for t in tasks]
    from collections import Counter
    guards = EpisodeGuards(args.model, bench)
    out = dict(model=str(args.model.resolve().relative_to(ROOT)), scene_dependencies_sha256=scene_dependency_hash(args.model),
               joint_map=bench.joint_map, seed=args.seed, drawn=args.count, outcomes=dict(Counter(e["reason"].split(":")[0] for e in episodes)),
               guard_limits=asdict(GuardLimits()), guard_box_m=[round(v, 4) for v in guards.box],
               measured_min_tip_m=round(min(e["measured_min_tip_m"] for e in episodes if e["ok"]), 4),
               commanded={name: summarize(episodes, name) for name in [bench.joint_map] + ([args.also_map] if args.also_map else [])},
               episodes=episodes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "episodes"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
