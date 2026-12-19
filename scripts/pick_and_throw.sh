#!/usr/bin/env bash
# Both terminals at once in tmux: perception (left) and the throw (right).
#
#   scripts/pick_and_throw.sh --tag 3                          robot scans and turns to tag 3; throw is a PREVIEW
#   scripts/pick_and_throw.sh --tag 3 --execute                then pick and throw with EMPTY jaws at 20 %
#   scripts/pick_and_throw.sh --tag 3 --execute --ball --speed 100
#   scripts/pick_and_throw.sh --tag 3 --rl --execute           right pane throws the RL policy (scripts/rl_throw.sh)
#   options: --speed PCT  --transit-speed PCT  --config FILE  --no-rviz  --rl  --policy FILE
#
# The left pane moves the robot (the scan). The right pane waits up to 15 min for the target, then
# asks for ENTER at every step. Ctrl+B then arrow keys switch panes; Ctrl+B D detaches;
# `tmux kill-session -t throwbot` stops both. Run on the host (tmux is not in the container).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_throwbot_env.sh"

usage() { sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
command -v tmux >/dev/null 2>&1 || die "tmux is not installed here: run scripts/perception.sh and scripts/throw.sh in two terminals"
tag="" perception=() throw=(--wait 900) thrower=throw.sh
while [ $# -gt 0 ]; do
  case "$1" in
    --tag) [ $# -ge 2 ] || die "--tag needs a marker ID"; tag="$2"; perception+=(--tag "$2"); shift 2 ;;
    --no-rviz) perception+=(--no-rviz); shift ;;
    --execute|--ball) throw+=("$1"); shift ;;
    --rl) thrower=rl_throw.sh; shift ;;
    --speed|--transit-speed|--config|--policy) [ $# -ge 2 ] || die "$1 needs a value"; throw+=("$1" "$2"); shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "Unknown option: $1" >&2; usage 2 ;;
  esac
done
[ -n "$tag" ] || die "give --tag N"
[ "$thrower" = rl_throw.sh ] || [[ " ${throw[*]} " != *" --policy "* ]] || die "--policy needs --rl"
tmux has-session -t throwbot 2>/dev/null && die "a 'throwbot' tmux session is already running: tmux attach -t throwbot"

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
q() { printf '%q ' "$@"; }
tmux new-session -d -s throwbot -n throwbot "$(q "$here/perception.sh" "${perception[@]}"); read -r -p 'perception finished: ENTER to close'"
tmux split-window -h -t throwbot "$(q "$here/$thrower" "${throw[@]}"); read -r -p 'throw finished: ENTER to close'"
tmux select-pane -t throwbot:0.1
exec tmux attach -t throwbot
