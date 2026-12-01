# Brief: find the root cause of "CUDA error: unknown error" in ACT training (2026-12-01)

You are asked to find why ACT training runs on this machine die with `RuntimeError: CUDA error: unknown error`,
and to plan a fix. Do not apply the fix. Everything below was read from this repository and this machine on
2026-12-01; where something is a guess it says so.

## Your task

1. Find the root cause, or narrow it to the smallest set of candidates the evidence allows, and say how sure you are.
2. Plan a fix that removes the crash without the current workaround's cost (see "Workaround now in place").
3. Say what test would prove the fix, and how long that test must run to be convincing given the crash rate below.

## Rules while you work

- The GPU is shared through one queue (`tsp`, one job at a time). Do not start any GPU job outside it, and do not
  start one beside a running job: a second GPU process has throttled training 25x here before.
- The queue is full for days with experiments that matter. Do not cancel, reorder or edit queued jobs. If your plan
  needs a GPU test, write the command and say where in the queue it should go; do not queue it.
- Do not edit `simulation_code/queue_*.sh` in place: running jobs are executing them. (Atomic replace only, and only
  if asked.)
- Read-only investigation is fine: logs, code, `dmesg`, `nvidia-smi`, package versions, W&B run pages.

## The symptom

- Trainer: `tools/vla_finetune.py --model act` (ACT policy, ResNet-18 backbone, about 52M parameters), batch 128,
  bf16 autocast, 40,000 steps, about 100 minutes per run when it survives.
- Error text, every time:
  `RuntimeError: CUDA error: unknown error` followed by the standard note that CUDA errors may be reported
  asynchronously at a later call.
- Where the traceback points, in every failure I read (three runs, six tracebacks):
  `src/so_arm101_v2/learning/vla_models.py` line 49, in `frames_to_tensor`:
  `torch.from_numpy(np.ascontiguousarray(frames_uint8)).to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)`
  called from `model.loss(...)` at `tools/vla_finetune.py` line 467. Because the error is asynchronous, this line may
  only be where it surfaced, not where it happened.
- It is not tied to a step: first attempts died at steps 2,840, 2,960, 3,360, 5,000, 6,720, 10,720, 11,260, 13,680,
  14,320, 16,560, 20,700, 22,500, 24,600 and 24,640 of 40,000.
- It is not tied to hyperparameters: the failed and the finished runs cover the same grid of learning rate
  (3e-5, 1e-4, 3e-4), backbone learning rate (1e-5, 3e-5, 1e-4) and KL weight (1, 10).
- Rate: since the queue was restarted on 2026-11-30 10:05, 19 sweep trainings ended; 14 failed and 5 finished.
  Each failed job had one automatic retry (resume from a checkpoint written every 2,500 steps) and failed again.
- The retry often dies fast: second attempts lasted from 2 minutes to about an hour (for example 2 min, 5 min,
  7 min, 7 min, 13 min, 14 min, 15 min, 44 min, 48 min).
- No out-of-memory message. The GPU holds about 7.1 GB of 24 GB during training.

## Environment

- GPU: NVIDIA GeForce RTX 3090, 24 GB. Driver 610.88 (pinned on purpose; training identities record it).
- During training on 2026-12-01: 81 to 82 C, 332 W of a 370 W limit, fan 90%. `nvidia-smi` utilisation is known to
  read wrong under WSL.
- OS: Ubuntu under WSL2 on Windows, kernel `6.18.33.1-microsoft-standard-WSL2`. The GPU is reached through WSL's
  `dxg` path, not a native Linux driver.
- Python 3.10.20, PyTorch 2.7.1+cu126 (CUDA 12.6, cuDNN 9.5.1), conda env `lerobot`
  (`/home/win10ubuntu/miniforge3/envs/lerobot/bin/python`), `PYTHONNOUSERSITE=1`, `MUJOCO_GL=egl`.
- `dmesg` shows bursts of `misc dxg: dxgk: dxgkio_query_adapter_info: Ioctl failed: -2` and many
  `WSL (...) ERROR: UtilAcceptVsock:246: Waiting for abnormally long accept(12)`. I have not matched their
  timestamps to the crashes. No Xid lines are visible from inside WSL; the Windows Event Log was not read.
- Other GPU users: none seen in `nvidia-smi` beside the trainer. The user does run other projects on this GPU at
  times, always through the same queue.

## History that may matter

- 2026-11-18, experiment 51 (same trainer, older code path): the same error appeared in ACT fine-tunes. Setting
  `CUDA_LAUNCH_BLOCKING=1` made the runs finish. Nobody found the cause.
- 2026-11-27, experiments 58 and 59: 19 ACT trainings ran without that setting and without this error (per the
  comment in `simulation_code/queue_act_baseline_redo_20261128.sh`).
- 2026-11-28: three speed switches became the ACT default in `tools/vla_finetune.py` (`SPEED_SWITCHES`):
  channels-last memory format, `torch.compile`, fused AdamW. Also always on since then: loss read back every 20
  steps, and the resume checkpoint written in a background thread. Details: `notes/training-speed-20261128.md`.
  The trainer also uses `--loader-threads 8` and copies each batch to the GPU with `non_blocking=True` from
  memory that, as far as I can tell from line 49, is not pinned. These are suspects, not findings.
- 2026-11-28/29: the redo queue started. At least some sweep trainings finished cleanly then; I did not count how
  many failed before the restart.
- 2026-11-30: WSL was shut down and the queue was rebuilt at 10:05. The 14-of-19 failure rate is from after that.
- 2026-11-08: a power loss hit the machine mid-queue (older, probably unrelated).
- Rollouts and evaluations render through Mesa D3D12 under WSL2. Evaluation jobs (no training) have not shown this
  error in the last days.

## Workaround now in place (2026-12-01, commit 647aa9d)

`simulation_code/queue_act_baseline_redo_20261128.sh` now runs the trainer with `CUDA_LAUNCH_BLOCKING=1`
(`ABR_CUDA_BLOCKING=0` turns it off) and allows four attempts per training with a 60 second pause between them. The
14 failed trainings were re-queued with it. Cost: blocking launches nearly doubled run time in experiment 51. Whether
it prevents the crash under the current code path is not yet known; the first re-queued runs will show it. If
blocking launches do stop it, that itself is evidence (a timing or ordering problem between asynchronous GPU calls).

Experiments 62, 63, 71 and 72 are queued behind this one with their own scripts, which do not have the workaround.

## Where to look

- Failed runs: `artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/act_baseline_redo_20261128/runs/<name>/`
  with `train.log` (both attempts, tracebacks), `retry.log`, `progress.json`, `identity.json`, `wandb/`.
  Failed names include `lr3e-5_bb1e-4_kl10_steps40000_s101` and `lr3e-4_bb3e-5_kl10_steps40000_s202`.
  Finished ones for comparison include `lr3e-5_bb3e-5_kl10_steps40000_s101` and `lr1e-4_bb1e-5_kl1_steps40000_s101`.
- Queue history: `tsp -l` (ids 3 to 41 are this sweep; exit code 1 = failed), and
  `artifacts/so_arm101_v2/bench_pick_replace_v1/QUEUE_LOG.txt`.
- Code: `tools/vla_finetune.py` (training loop near lines 351 to 470, the checkpoint thread, the loader threads),
  `src/so_arm101_v2/learning/vla_models.py` (`frames_to_tensor`, `accelerate`), `tools/pi05_finetune.py` (`Batches`).
- Experiment 51's runs, for the earlier occurrence:
  `artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/offset_prevcmd_20261118/`.

## Questions worth answering

1. Do the crash times line up with anything outside the trainer: the `dxg` errors in `dmesg`, a checkpoint write,
   an evaluation pass every 2,500 steps, another process touching the GPU, Windows-side driver resets?
2. Is the true failing call something other than line 49? A run with `CUDA_LAUNCH_BLOCKING=1` that still crashes
   would give an honest traceback.
3. Which of the 2026-11-28 changes, if any, is needed for the crash? (`--speed none` is the old plain path.)
4. Is it thermal or power? 81 C at 332 W on a 3090 is high but within limits; memory junction temperature is not
   visible from here.
5. Is unpinned memory with `non_blocking=True`, read by eight loader threads while a checkpoint thread runs, a real
   race, or harmless?
6. Why does a retry right after a crash often die within minutes? Does the GPU or the WSL GPU path stay in a bad
   state after the first failure?

## What a good answer looks like

- The cause, or a ranked short list, each with the evidence for and against it from the files above.
- A fix plan: the change, where it goes, what it costs in speed, and whether it changes training numbers (runs
  record their settings in `identity.json`, so a change to the default path must be recorded there).
- A test plan with a pass bar. With about 14 failures in 19 runs of roughly 100 minutes, say how many clean hours
  would make you believe it is fixed.
- What you could not determine and what access would settle it (for example the Windows Event Log).
