#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./offline.sh
if [[ ${1:-} == --full ]]; then
 python -m pytest -q lab20/src lab21/src --ignore=lab21/src/aruco_throw_alignment/test/test_characterize.py --ignore=lab21/src/aruco_throw_alignment/test/test_intrinsics_check.py
fi
python experiments/compare.py
for checkpoint in policy_45min policy; do
 python -m rl.test_pipeline --policy "lab20/src/ur7e_sim/outputs/rl/$checkpoint.npz" --target 1.0967 -0.1146 -0.9251
done
