# Gimbal navigation review, 2026-09-16

Research and diagnosis against local commit `93bca81`. No production code, calibration, checkpoint, or hardware was changed. Local source findings are confirmed below; their presence on the running Jetson/Pi still needs the launch command and deployed revision. This is a proposed training design, not a completed retrain.

**Recommendation: complete camera-to-navigation integration first, establish a useful scan controller, then train coordinated driving and camera attention.** More iterations of the current task will not close missing data paths or teach full-height rear obstacle avoidance through a low-obstacle-only channel.

The Markdown review covered the current gimbal handoff, sensor and training plans, hardware specification, driving diagnoses, and the related console, reconstruction, and office plans. Historical sections were checked against current executable code because many claims about implementation and calibration are superseded.

## What the current checkout actually does

| Finding | Evidence | Consequence |
|---|---|---|
| Camera depth is not connected to the driving observations or planner. | `control_node_v3.py:849` updates the LiDAR grid and extracts its rays; `camera_client.py:911` colours existing cloud points. Searches for `CameraLowChannel` and `CameraPlanner` construction find definitions and tests, but no production caller. | A coloured display does not mean the policy receives camera obstacles. The learned policy gets a camera channel in training that the default deployment does not populate. |
| The implemented camera obstacle channel intentionally excludes ordinary tall obstacles. | `camera_channel.py:195`, `:887`; `sim/camera_sim.py` classifies hits below the episode's `band_lo`. The robot cutoff is 0.07 m. | A box, wall, or chair leg in a LiDAR blind direction is not supplied as an ordinary obstacle by this channel. The premise that LiDAR already covers taller objects is wrong for blind bearings. |
| The camera planner is clearing-only. | `camera_planner.py` expressly forbids occupied votes and changes only the planner map, not the policy's rolling grid. | Even wiring it in would not provide complete rear/side obstacle sensing. Opening a planner route also does not remove a false obstacle from the policy or the forward safety input. |
| Camera distance normalization differs between sim and runtime. | `sim/tank_task.py` normalizes camera lows by 3.0 m; `tank_runtime_v3.py:242` always divides lows by 1.5 m. | Directly passing the new channel would encode 1 m as 0.667 where training expects 0.333. Fix both the producer and consumer contract together. |
| Gimbal attention stops depending on the policy when no route exists. | `control_node_v3.py:1511` returns before policy inference; learned targets are sent only during `POLICY_PHASES`. The worker falls back to a sweep, or holds with `--no-sweep`. | Independent inspection must remain possible while translation is stopped or planning fails. This is precisely when a boxed-in tank needs to look. |
| The gimbal feedback wiring was previously missing but is present locally now. | `HANDOFF_GIMBAL.md` September 9 addendum; `_feed_gimbal_obs()` and `set_aim()` call sites. | An older deployed revision can cause tiny repeated targets around centre. Do not assume that historical bug is still running. |

The runtime parity test does not catch the distance-scale defect: `test_runtime_v3.py:183` reconstructs metres from already-normalized sim values using the runtime's 1.5 m divisor. That verifies encoding round-trip consistency, not a real camera frame passing through the deployment path.

## Measurements from this review

Loaded `checkpoints/2026-09-09_04-44-42/model_3400.pt` and its TensorBoard events. Metadata confirms 263 observations, four actions, learned gimbal mode, level-4 ceiling, and rooms between 1.8 and 7.5 m. The event history starts in learned mode at iteration zero, consistent with the handoff's from-scratch run. The four exploration standard deviations are at the 0.15 floor; those are training noise, not the deterministic deployed actions.

A small diagnostic replay used 16 level-4 environments, seed 23, 300 decisions each, current local simulator, measured gimbal calibration, and deterministic actor means. This is 24 simulated seconds per environment with resets as needed, not a qualification benchmark.

| Metric | Normal simulated camera | Camera input replaced with all-clear values |
|---|---:|---:|
| Completed goal legs | 45 | 46 |
| Median absolute pan action | 0.311 | 0.308 |
| Median absolute achieved pan speed | 0 deg/s | 0 deg/s |
| 90th percentile absolute pan speed | 199 deg/s | 200 deg/s |
| Samples pointing into rear half, absolute pan > 90 deg | 75.8% | 78.0% |
| Tilt at 10th / 50th / 90th percentiles | 30 / 30 / 30 deg | 30 / 30 / 30 deg |

This reproduces holding and strongly biased pointing, with occasional fast motions. It does not prove why the physical servo moves slowly. The small all-clear comparison did not demonstrate a navigation benefit from the camera on these scenes; targeted blind-obstacle trials are necessary. Do not interpret 45 versus 46 arrivals as a statistically meaningful difference.

The calibration file records pan 279.55 deg/s, tilt 164.17 deg/s, feedback 17.97 Hz, approximately 170 ms pan command-to-motion latency, and 0.98 deg backlash. These are stored bench results, not fresh hardware measurements from this review. Current software pan limits are +/-180 deg and downward tilt is capped at +30 deg.

## Why it can think it is boxed in

There are three different decisions to diagnose: the map/planner says no route; the safety filter suppresses motion; or the policy receives a route but chooses to hesitate or rotate. Log which one is responsible before adjusting rewards.

The operator confirmed that the console reports blocked and shows no route, and sometimes engages an e-brake that requires manual release. This prioritizes planner-map evidence and the latched-stop reason. In this checkout, the ordinary forward-obstacle filter does not latch an e-stop. `control_node_v3.py:797` latches on implausible localization, `:860` on a map integration `MemoryError`, and explicit stop commands can also latch it. Read the event and safety reason immediately before engagement; there is no evidence yet identifying which occurred in the reported drive.

The project has already measured phantom rings, floor returns misclassified as obstacles, mount movement, and estimator/control delays. Many fixes exist locally. A repeat of the symptom does not establish a repeat of one particular cause.

The planner uses a 0.1797 m circular inflation radius on a 0.10 m planning grid. The body is 0.1905 m wide and 0.3048 m long including its front extension. A continuous circular approximation represents roughly 0.36 m diameter; grid coarsening also affects actual gap acceptance. A straight passage can therefore fit the oriented tank and still be rejected. Turning is different: the recorded offset rotation centre gives about 0.416 m full pivot diameter. Use orientation-aware rectangular footprint checks for tight manoeuvres, including the swept corners. Shrinking every safety margin to the half-width would make turning incorrect.

The stored LiDAR range measurements were about 6.5-7% LONG, not short. That historical result does not explain the present impression of objects being too close. Compare tape distance from the bumper, raw sensor distance, registered cloud geometry, occupied cells, inflated cells, policy rays, and veto reason on the same stationary scene. Repeat at several distances and bearings, then before/after a drive while parked at the same marked pose.

## The sensing design to train against

Maintain a 360-degree local representation containing occupied, observed-free, and unknown space, plus observation age and sensor source. Update it using LiDAR and deprojected depth in the same robot/world frame. Keep the global route map and the local collision representation consistent about new obstacles and cleared phantoms.

The camera must mark every obstacle intersecting the tank's collision envelope, including full-height hazards on the sides/rear, while retaining a separate low-object/traversability classification if useful. Ground clearance alone does not prove a loose cable or deformable object is safely traversable. Filter the floor and the robot's own body with calibrated geometry.

Clear only volumes traversed by valid measured rays. Missing depth, an occluded floor, or looking above an object is not proof that a complete 2D cell column is free. Preserve vertical coverage sufficiently to avoid clearing a low obstacle because a ray passed over it. Stale confidence can become unknown without declaring free space. A separate prompt collision path should use recent reliable returns rather than wait for slow persistent-map confirmation.

This design is consistent with established depth costmaps: Nav2's voxel layer supports 3D raycasting, multiple observation sources, and separate marking/clearing controls before projecting to a 2D planning space. It is a design reference, not a recommendation to replace this repository wholesale. [Nav2 voxel layer](https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/core_servers/costmap_2d/costmap_plugins/voxel/)

Pair each depth frame with measured pan/tilt and body pose at capture time. At 280 deg/s, 50 ms of angle error is 14 degrees; a point 0.5 m away can be misplaced laterally by roughly 12 cm. Fast scanning makes timestamp correctness more demanding.

Recheck the camera minimum-range model. The September 7 notes in `colour_fusion.py:154` supersede the old unmeasured 0.52 m assumption with a working cutoff near 0.35 m. However, the simulator and several explanatory formulas treat it as spherical slant range. RealSense's SDK deprojection explicitly sets `point[2] = depth`: depth is optical-axis Z, and minimum usable depth depends on the stream mode and image position. The manufacturer's 0.52 m figure is specified at maximum resolution. Neither value proves the near floor is universally visible. Verify fill rate and obstacle detection over pan, tilt, range, and the actual deployed depth/alignment settings. [RealSense SDK implementation](https://raw.githubusercontent.com/realsenseai/librealsense/master/src/rs.cpp), [D455 specifications](https://www.realsenseai.com/products/real-sense-depth-camera-d455f/)

The mast/deck can still physically occlude the camera. Raise or relocate the camera only if the measured blind-region map warrants it; update extrinsics, self-mask, footprint height, and simulator together. Tilting cannot see through the mast.

## How the gimbal should behave

Use a view controller that selects a useful direction and maintains it long enough to acquire evidence. A servo controller executes that target with calibrated rate/acceleration limits. This separates deciding where to look from generating smooth motion.

| Situation | Desired behaviour |
|---|---|
| Ordinary forward travel | Refresh near-side and rear regions that LiDAR does not reliably cover; inspect the upcoming route and turn envelope. |
| Turning beside furniture | Look at the region the body corners will sweep into before committing to the manoeuvre. |
| Reversing | Inspect the rear corridor and both rear corners; require sufficiently recent evidence for the commanded distance and speed. |
| Suspected false blockage | Stop translation if needed, inspect the disputed cells from useful angles, update both maps, then replan. Continue aiming even with no route. |
| Good, recent coverage | Hold or scan less; camera motion is not itself a success metric. |
| Changed scene or stale region | Revisit it even if it was observed earlier in the episode. |

Fast movement between useful views is desirable; fast movement through every view can be ineffective. The current low channel folds at 5 Hz and requires four confirming folds, about 0.6-0.8 s of continuous observation including scheduling. At 279.55 deg/s an 87-degree horizontal field crosses a bearing in about 0.31 s, insufficient for four consecutive folds during one pass. Choose dwell and scan rate from usable evidence acquisition time. Benchmark a faster fold path if compute allows, and mirror any change in simulation.

Give the attention controller camera-specific coverage/age, invalid-depth status, actual pan/tilt/rates, remaining travel to pan stops, motion intent, and route/blocked state. The current five gimbal inputs describe pose and rates, not what needs inspection. A compact local map plus explicit freshness is a sensible first design; add recurrent memory if it improves held-out results. The existing sin/cos pan encoding alone also hides the mechanical distinction between the two cable-limited end stops.

## Training sequence

1. **Prove the complete sensing path.** A synthetic and recorded camera-only obstacle must reach the actual controller observation, planner, and relevant collision guard. An empty-floor frame must not produce a surrounding cage. A temporarily occluded real obstacle must not disappear into free space. Check units, timestamps, source validity, and shape together.
2. **Build and grade a deterministic attention baseline.** Prioritize relevant blind/stale regions with dwell and hysteresis. Exercise it while driving, turning, reversing, and stopped without a route. Establish the camera benefit before learning attention.
3. **Train navigation using that baseline.** Use the same sensor, map, action timing, and view controller in simulation and deployment. Include camera-visible, LiDAR-hidden obstacles of several heights. Keep this trained baseline as a fallback candidate.
4. **Teach attention through demonstrations, then reinforcement learning.** Imitate the baseline's useful look choices, initially hold the navigation policy fixed, and then jointly fine-tune. Simply ignoring the gimbal outputs during phase A does not train those outputs; a plain phase-B resume does not supply an attention expert.
5. **Use tasks that require looking.** Paired scenes should initially produce the same LiDAR observation but have different correct actions after the camera inspects a blind region. Include side obstacles before turns, blocked rear escape, narrow-but-passable gaps, real dead ends, stale phantom barriers, and obstacles introduced after the camera looked away. Mix easy cases so the policy does not learn perpetual hesitation.
6. **Add realistic dynamics and failures.** Match speed-dependent servo response, feedback age, reversals/backlash, frame dropouts, near-range invalid depth, self-occlusion, extrinsic uncertainty, floor variation, wheel behaviour, and the complete sensing-to-braking delay. Use measured ranges rather than arbitrary pessimism. Add moving obstacles and map changes explicitly; the saved level-4 run did not train the existing level-5+ moving-obstacle curriculum.
7. **Grade deterministic execution and deployment before promotion.** Use the repository's expert and short sanity gates after changes, then fixed held-out scenes and multiple training seeds. More iterations are justified by those results, not a preset count.

There is research support for camera policies conditioned on navigation intent, map information, and heuristic guidance, but no paper establishes an optimal controller for this exact tank. [Learning Active Camera for Multi-Object Navigation](https://arxiv.org/abs/2210.07505) studies coordinated learned camera actions; [Learning where to look](https://www.cambridge.org/core/journals/robotica/article/abs/learning-where-to-look-for-visual-exploration-of-autonomous-mobile-robot-in-indoor-unknown-environments/BA1E233CD013347A24EC039EA274BF1A) likewise uses body actions and spatial maps. The staged design above is an engineering recommendation for this repository, to be tested against the baseline.

## Reward corrections and evaluation

Reward arriving safely and promptly, resolving uncertainty along feasible motion paths, and refreshing relevant blind regions. Charge unnecessary aim reversals and acceleration modestly. Do not pay directly for degrees rotated or raw point count: both can improve while navigation gets worse.

The current `cam_observed` mask is cumulative until reset. Its `look` term rewards first observations, not freshness, and can gain from body movement too. It does not provide a dedicated incentive to reinspect a changed rear region. Coverage statistics should distinguish newly visible space from enough evidence to support a manoeuvre.

The comments claiming policy-invariant shaping are also too strong. `sim/tank_task.py:2532` uses an undiscounted potential difference while PPO uses gamma 0.99 per decision. The discounted theorem requires `F = gamma * Phi(next) - Phi(current)` at the learner's transition time scale, with termination/truncation handled consistently. Here reward is aggregated over four body steps, so adding gamma blindly per body step is not the correction. Audit this before relying on the theorem; it is a code/theory mismatch, not proof that it caused the observed gimbal habit. [Ng, Harada and Russell](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf), [Calculus on MDPs](https://arxiv.org/abs/2208.09570)

Compare camera-disabled, fixed-camera, deterministic attention, and learned attention variants on the same held-out scenario sets. Sensor ablations of one policy measure dependence; separately training strong baselines measures whether the added capability improves achievable navigation.

Report collision/contact rate, goal success, false no-route duration, escape success, time to usable rear/side evidence, stale-space entry, clearance error against ground truth, scan-induced pauses, and servo tracking error. Include physically passable and genuinely blocked pairs so fewer false blockages cannot be achieved by ignoring real hazards. A learning curve or more visible gimbal movement is not sufficient acceptance evidence.

## Operator context and remaining questions

Confirmed during this review: the jerking occurs on the physical tank during autonomous goal driving with the gimbal enabled; the D455 and both mounts are unchanged, the camera has not been raised, and brief inspection pauses are acceptable. The console reports blocked with no route, and sometimes requires releasing an e-brake. The proposed baseline therefore uses the current mount and allows pause-observe-replan manoeuvres.

Only `auto` and `explore` phases send learned aim targets in the current node. During no-route periods, the worker normally switches to its scripted sweep after the previous aim expires; with `--no-sweep`, it holds instead. The reported autonomous session can therefore contain more than one source of gimbal commands. Log mode transitions and actual aim ownership before attributing every jerk to the model.

- Launch command, checkpoint, and deployed revision if available; a recent drive log containing the jerking, no-route period, and e-brake transition.
- One measured obstacle distance or passage width where the tank should have room.

These answers determine the next measurement and implementation details. They do not change the confirmed local wiring and observation-contract findings above.

## Change log

User instruction, September 16, 2026: record every change made during this work. Keep this log current as changes are made, including the affected files, what changed, why, and verification results. Distinguish proposed work from implemented changes and record any later reversals or corrections.

### September 16, 2026 - Research and review document

- **File:** `GIMBAL_TRAINING_REVIEW.md` (new).
- **Change:** Documented the project review, confirmed local sensing and control issues, checkpoint inspection and simulator probe results, research sources, proposed training sequence, operator answers, and remaining diagnostic questions.
- **Reason:** Establish what needs fixing and measuring before another gimbal training run.
- **Verification:** Inspected repository documentation and executable paths; inspected checkpoint metadata and training metrics; ran a short deterministic simulator probe and a camera-distance normalization comparison. These are diagnostic checks, not hardware validation or a full test-suite pass. Details and limitations appear above.
- **Implementation status:** Recommendations only. No production code, calibration, checkpoints, or hardware settings were changed; no training run was started.

### September 16, 2026 - Change-recording requirement

- **File:** `GIMBAL_TRAINING_REVIEW.md`.
- **Change:** Added this ongoing change log and recorded the earlier document creation.
- **Reason:** Preserve the user's instruction to note every change, with an auditable record of completed work.
- **Verification:** Read back the added section and checked repository status. The review document is the only changed file; no executable tests are needed for this documentation addition.
