#!/usr/bin/env bash
# Prove a queue script before its experiment is marked ready to send from the journal, without the GPU (2026-12-01):
#
#   tools/queue_rehearse.sh NN [--gpu-rehearsal-passed MARKER] [--keep]
#
# Runs the script named in notes/journal-writeups/NN.launch.json with --dry-run --json (the @@plan line), then for real
# against a FAKE task spooler (tools/fake_tsp.py) and a scratch results folder, at the end of the queue and with --front,
# and writes <results>/launch_rehearsal.json. What is checked is in tools/queue_rehearse.py and AGENTS.md
# ("Prepared, not queued"). Nothing reaches the real queue.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec python3 -I "$HERE/queue_rehearse.py" "$@"
