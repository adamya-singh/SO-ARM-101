"""Measure ACT training speed for one combination of speed switches, on the real training step (2026-11-28).

The loop is tools/vla_finetune.py's (same data stream, shift draws, loss, clipping, AdamW), without W&B, evals or
checkpoints. Prints one BENCH json line: samples/s after warm-up, the phase breakdown, and every step's loss so a
variant can be compared with the plain path. One variant per process, so nothing leaks between them.

  PYTHONNOUSERSITE=1 python tools/train_speed_bench.py --name base --steps 120
"""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
E = ROOT / "artifacts/so_arm101_v2/bench_pick_replace_v1/experiments"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--warm", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--amp", choices=("bf16", "fp16", "off"), default="bf16")
    p.add_argument("--channels-last", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--cudnn-benchmark", action="store_true")
    p.add_argument("--fused", action="store_true")
    p.add_argument("--tf32", action="store_true")
    p.add_argument("--lazy-sync", action="store_true", help="read loss and grad norm from the GPU every 20 steps, not every step")
    p.add_argument("--profile", action="store_true", help="synchronise after each phase and report where the time goes")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--compile-mode", default="default")
    p.add_argument("--torch-profile", type=int, default=0, help="profile this many steps after warm-up with torch.profiler and print the top operators")
    p.add_argument("--fallback-random", action="store_true", help="compile: draw dropout and latent noise from the eager random stream")
    p.add_argument("--score", action="store_true", help="also time one held-out scoring pass and one scratch save")
    a = p.parse_args()

    import torch
    from pi05_finetune import Batches, lr_factor
    from so_arm101_v2.learning.pi05 import CaptureSource, QuantileStats
    from so_arm101_v2.learning.vla_models import DEFAULTS, MasterWeights, VLAConfig, build_model

    if a.fallback_random:
        import torch._inductor.config as inductor_config
        inductor_config.fallback_random = True
    if a.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
    if a.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dirs = [E / "so101_benchmark_20261106/so101/cap2400", E / "physics_v2_20261108/capture7200"]
    limits, cuts = [None, 4800], [None, 250]
    defaults = dict(DEFAULTS["act"]); defaults.update(max_steps=40000, batch_size=a.batch, micro_batch=a.batch)
    config = VLAConfig(kind="act", random_shift=12, seed=202, **defaults)
    device = torch.device("cuda")
    torch.manual_seed(config.seed)
    sources = [CaptureSource.load(Path((d / "train_manifest.path").read_text().strip()), name=d.name, episode_limit=n, cut_action=c)
               for d, n, c in zip(dirs, limits, cuts)]
    stats = QuantileStats.from_json(json.loads((E / "inherited_generalization_20261127/test_s202/stats.json").read_text()))
    model, info = build_model(config, stats, "cuda")
    model.accelerate(channels_last=a.channels_last, compile=a.compile, compile_mode=a.compile_mode)
    named = [(n, q) for n, q in model.policy.named_parameters() if q.requires_grad]
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(a.amp)
    autocast = (lambda: torch.autocast("cuda", dtype=dtype)) if dtype else contextlib.nullcontext
    weights = MasterWeights([q for _, q in named])
    groups = model.param_groups(list(zip([n for n, _ in named], weights.master)))
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, weight_decay=config.weight_decay, **({"fused": True} if a.fused else {}))
    shift_gen = torch.Generator().manual_seed(config.seed + 7919)
    torch.manual_seed(config.seed)
    batches = Batches(sources, config.micro_batch, config.chunk_horizon, config.seed, threads=8)
    model.train()
    losses, grads, phases = [], [], dict(data=0.0, forward=0.0, backward=0.0, optim=0.0)
    sync = torch.cuda.synchronize if a.profile else (lambda: None)
    t_start = None
    prof = None
    for step in range(a.steps):
        if a.torch_profile and step == a.warm:
            from torch.profiler import ProfilerActivity, profile
            prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]); prof.__enter__(); t_prof = time.time()
        if prof is not None and step == a.warm + a.torch_profile:
            torch.cuda.synchronize(); wall = time.time() - t_prof; prof.__exit__(None, None, None)
            ev = prof.key_averages()
            print(f"PROFILE wall {wall:.2f} s for {a.torch_profile} steps; self cuda total {sum(e.self_device_time_total for e in ev) / 1e6:.2f} s; self cpu total {sum(e.self_cpu_time_total for e in ev) / 1e6:.2f} s")
            print(ev.table(sort_by="self_cuda_time_total", row_limit=22, max_name_column_width=48))
            print(ev.table(sort_by="self_cpu_time_total", row_limit=22, max_name_column_width=48))
            return 0
        if step == a.warm:
            torch.cuda.synchronize(); t_start = time.time(); phases = dict.fromkeys(phases, 0.0)
        factor = lr_factor(step, config.warmup_steps, config.max_steps, config.final_lr_fraction)
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * factor
        t0 = time.time()
        frames, st, tg = batches.next()
        t1 = time.time()
        with autocast():
            loss, per_joint = model.loss(frames, st, tg, generator=shift_gen)
        sync(); t2 = time.time()
        loss.backward()
        sync(); t3 = time.time()
        weights.pull_grads()
        norm = torch.nn.utils.clip_grad_norm_(weights.master, config.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        weights.push()
        if a.lazy_sync:
            losses.append(loss.detach()); grads.append(norm)
            if (step + 1) % 20 == 0:
                losses = [float(x) for x in losses]; grads = [float(x) for x in grads]
        else:
            losses.append(float(loss.detach())); grads.append(float(norm))
        sync(); t4 = time.time()
        for k, v in zip(phases, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
            phases[k] += v
    torch.cuda.synchronize()
    seconds = time.time() - t_start
    n = a.steps - a.warm
    batches.pool.shutdown(wait=False, cancel_futures=True)
    score_s = save_s = None
    if a.score:     # the two things a run does every 2,500 steps besides training
        from so_arm101_v2.learning.vla_models import HeldoutScorer
        heldout = CaptureSource.load(Path((dirs[0] / "heldout_manifest.path").read_text().strip()), name="heldout")
        scorer = HeldoutScorer(heldout, sources)
        t = time.time(); curve = scorer.score(model); torch.cuda.synchronize(); first = time.time() - t
        t = time.time(); curve = scorer.score(model); torch.cuda.synchronize(); score_s = [round(first, 2), round(time.time() - t, 2)]
        t = time.time()
        torch.save(dict(step=1, master=[m.detach().cpu() for m in weights.master], optimizer=optimizer.state_dict()), a.out.with_suffix(".scratch"))
        save_s = round(time.time() - t, 2); a.out.with_suffix(".scratch").unlink()
        print("SCORE", score_s, "SAVE", save_s, curve["heldout_start_90"], flush=True)
    row = dict(name=a.name, samples_per_s=round(n * a.batch / seconds, 1), ms_per_step=round(1000 * seconds / n, 2),
               gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), score_seconds=score_s, scratch_save_seconds=save_s,
               phases_ms={k: round(1000 * v / n, 2) for k, v in phases.items()} if a.profile else None,
               losses=[float(x) for x in losses], grads=[float(x) for x in grads], args={k: str(v) for k, v in vars(a).items()})
    print("BENCH", json.dumps({k: v for k, v in row.items() if k not in ("losses", "grads")}), flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
