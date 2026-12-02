#!/usr/bin/env bash
# The only command the Agentic Journal runs on this machine to start an experiment (2026-12-01):
#
#   tools/journal_launch.sh send  <NN> <launchId> <end|next>    queue experiment NN's prepared script once
#   tools/journal_launch.sh check <NN> <launchId>               print the receipt of an earlier send
#
# It prints exactly one stdout line, `@@launch {json}`. The rules (a committed launch file and script, a passed rehearsal
# of exactly those files, one lock, one receipt, the queueing detached from the SSH connection) are in
# tools/journal_launch.py and in AGENTS.md ("Prepared, not queued").
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# A non-interactive SSH shell does not read ~/.bashrc, so the task spooler in ~/.local/bin may not be on PATH. Added at
# the end, so a tsp earlier on PATH (the tests' fake) still comes first.
command -v tsp >/dev/null 2>&1 || PATH="$PATH:$HOME/.local/bin"
export PATH
# The one queue: tsp's default socket is $TMPDIR/socket-ts.<uid>, so a TMPDIR set only in the SSH session would start a
# second task-spooler server running beside the first on the same GPU. Pin the default unless a socket is named.
[ -n "${TS_SOCKET:-}" ] || export TS_SOCKET="/tmp/socket-ts.$(id -u)"
exec python3 -I "$HERE/journal_launch.py" "$@"
