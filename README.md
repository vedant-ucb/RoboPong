# RoboPong

How closely can a UR7e repeat a throw when the target moves? This snapshot connects the ArUco target estimate to the joint trajectory, the learned adjustment to that trajectory, and 145 reconstructed impacts.

## Reproduce the comparison

Only Python's standard library is needed for the measured errors.

    python3 experiments/compare.py

Each CSV row is one reconstructed impact relative to the commanded aim point projected onto the board. Distances are in millimetres. Positive downrange means long and positive lateral means robot left. For each policy we take the Euclidean distance for every throw, average separately within each hole, then weight the eight common holes equally.

| Controller | CSV experiment | Matched throws | Mean miss |
|---|---|---:|---:|
| Base + residual, 45 min | 2 | 39 | 32.40 mm |
| Base + residual, 90 min | 3 | 32 | 22.63 mm |
| Deterministic base | 4 | 33 | 23.62 mm |

Experiment 1 used an earlier grip and placement. H39 has no confirmed deterministic group. Both remain in the CSV. Labels inferred from video timing and approach motion are provisional. These rows reproduce the summary from processed data. They cannot independently establish contact times, absolute board pose or cup success. The 0.99 mm difference between the two lowest means is small relative to variation across targets.

## Replay both checkpoints offline

Use Linux with Python 3.12 and Bash. These commands run locally without ROS or a robot.

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    ./check.sh

The smoke test prints the comparison and simulates one shared XYZ target in metres for each checkpoint. A simulated hit says little about generalisation. To try another target from the repository root, run

    source offline.sh
    python -m rl.test_pipeline --policy lab20/src/ur7e_sim/outputs/rl/policy.npz --target 1.0967 -0.1146 -0.9251

## Follow one throw

1. Start in lab21/src/aruco_throw_alignment for detection, camera calibration and hexboard geometry. Camera extrinsics and the board pose are setup specific.
2. In lab20/src/ur7e_sim/rl, nominal.py defines the starting motion and aim_target.py handles target height. mdp.py represents the learned correction to the jerk profile. train.py selects on simulated holdout targets.
3. Under lab20/src/ur7e_sim/outputs/rl, policy_45min.npz is the earlier snapshot. policy.npz is the checkpoint kept after resumed training. The separate rl_trajectory GPU experiment has its own best.npz and is outside the measured three-way comparison.
4. lab20/src/ur7e_throw contains trajectory generation, limits and ROS interfaces. lab20/tools contains the motion refit utility. scripts contains lab-specific entry points.

To exercise CPU training, use a disposable clone because training writes into outputs. From the root with the environment active, run

    source offline.sh
    cd lab20/src/ur7e_sim
    python -m rl.train --cpu --workers 2 --iters 12 --batch 24

This short run exercises the training path. Wall-clock training budgets do not guarantee identical learned weights. Use the supplied checkpoints for replay. Verify the saved inputs from the root with `sha256sum -c SHA256SUMS`.

## Validation boundaries

Run `./check.sh --full` for the broader offline suite. It exits nonzero on five known upstream failures. Three playground tests hit a missing FastPace.wait_if_paused method. The historical Nov21 v5 grip configuration requests 4 mm squeeze with 5 mm acceptance tolerance and fails validation. The marker test expects IDs 5 and 7 while the current configuration lists eleven IDs. Preserve the validation checks. Do not deploy that grip configuration.

The two ROS-dependent test modules test_characterize.py and test_intrinsics_check.py require a separate ROS 2 Humble environment. A legacy joint-limit test referenced absent sim.py and plans/default.json and was omitted. GPU training requires Warp and MuJoCo Warp. ROS, GPU training, physical execution and new training runs are outside the verified replay. The hardware scripts require local calibration, driver configuration and a separately reviewed setup.

## Provenance and distribution

Derived from abath104/106a-labs, revision 1e85d3952bf6e8a1985b3e4850314b778df6ab53, branch rl-any-base-angle. Original ROS maintainer ashveenb. This snapshot preserves the upstream algorithms and separates lab history from the release. The processed results come from the RoboPong website data.

Original RoboPong code is licensed under MIT. Third-party materials remain under their own terms. See lab20/src/ur7e_sim/assets/ur7e/LICENSE for the robot meshes. The optional Hand-E visual meshes are omitted pending redistribution clearance. The simulator uses its built-in geometry fallback.
