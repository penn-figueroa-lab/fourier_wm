# Evaluation protocols

## Robotics benchmark validity

RoboMimic Square/Can and VP2 RoboSuite are different benchmarks. A meaningful
comparison fixes the source release, runtime, observations, action semantics,
initial states, goals, command budget and metrics before testing any model.
Native insertion/bin-placement success is not the project25-command criterion.

`robotics_dataset_goal25_v1` is the current unfiltered Square/Can protocol;
see the section below for its matched sampling and reporting rules.
`robotics_object_motion_goal25_v1` is retained as a separate motion-subset
diagnostic. It selects whole-episode validation/test windows from recorded states,
requiring start>=25 commands, a25-command goal offset, at least8cm net object
motion, and all26 source object positions inside the declared workspace
([-0.6,-0.6,0.79] to [0.6,0.6,1.5]m). Candidate starts are spaced5commands apart.
Seed42 balances source groups, then episodes, and samples without replacement.
These criteria define the object-motion subset; they do not describe all
RoboMimic tasks or a published benchmark. No learned outcome, zero-command
outcome or expert-replay pass/fail influences selection. Insufficient tasks
cause an error; thresholds are never relaxed to fill a list.

Recorded goals remain fixed even when local dynamics diverge. Every selected
task retains expert continuation and zero-command baselines. Report4cm
position-goal reaching by25, the original at25 success and endpoint error, initial success, newly acquired goals,
paired improvement over zero, and EEF/orientation/gripper errors as secondary
measurements. Keep falls and failures. Do not retarget goals to a local roll or
fall, discard difficult windows after observing results, or substitute hand
accuracy for object accuracy. Confidence intervals must resample whole source
episodes:50windows can overlap and are not necessarily50independent episodes.
The current Can MH holdout has only15episodes per split; Square has150.

Build a task list without private campaign code:

```sh
python -m fourier.motion_tasks --manifest prepared/manifests/validation.json --output tasks/validation-motion50.json
```

For a Can MH release without an HDF5 distribution column, add `--source-group MH`.
The builder verifies the prepared release, preserves source distribution labels,
writes a provenance receipt and refuses to overwrite an existing list. Generate
the test list from the whole-episode test manifest before final testing. Evaluate
using a resolved Square/Can config with `protocol.name=robotics_object_motion_goal25_v1`,
`tasks` pointing to that list and `protocol.num_eval` matching its count. The
evaluator checks eligibility against the actual source states again.

Both protocols verify exact requested resets (1e-7 flattened-state error),
finite states, the declared control/physics periods and each command's actual
simulation-time increment before accepting measurements. Policy evaluation
also checks front/wrist RGB at the recorded frame-zero reset against source
bytes (mean absolute error<=5on the0–255scale); this is camera calibration,
not an endpoint-dynamics tolerance. All source expert
replays are still recorded, including their errors. Finite cross-machine
replay divergence is a dynamics/reproduction diagnostic, not by itself proof
of a broken simulator. [RoboSuite explicitly warns about cross-machine action
playback drift](https://robosuite.ai/docs/algorithms/demonstrations.html#warnings).
This does not establish model quality or goal reachability: review the expert
and zero baselines, reset-image calibration and learned controller outcomes
before treating an environment as validated.

For RoboSuite, use VP2's separate published goal-task release, rather than
validation-video endpoints retargeted by local replay. Its published task
generator uses each stored `start_index` and the final stored goal state/image.
The official score is maximum Euclidean position error over corresponding
objects. The project25-command adaptation and any secondary4 cm threshold must
be labeled separately from published VP2 performance. Use the evaluation
metadata (OSC_POSITION, four actions,1Hz), not the goal demonstrations' seven
OSC_POSE collection actions. See the pinned-source equivalents of
[VP2 task generation](https://github.com/s-tian/vp2/blob/main/vp2/envs/base.py)
and [VP2 scoring](https://github.com/s-tian/vp2/blob/main/vp2/envs/robosuite_env.py).

RoboSuite's task is VP2 **PushCenterMulti**: a Panda moves two cubes, a
cylinder and a ball. Published task resets, camera bytes and evaluation control
metadata must pass calibration before learned-controller results are admitted.
The pinned publisher simulator fork is required to interpret this release.
`fourier.vp2_evaluation` and `fourier.vp2_native` implement the current policy
loop and isolated simulator adapter. Finite falls are retained, including all
25 commands after an object leaves the table. No source 7-input collection action
is used as a native 4-input evaluation command. The first control comparisons use
CEM-5 and a paired zero baseline; reset history repeats the earliest actual RGB
with zero past commands, then uses actual observations/commands only.

The public evaluator rejects retired `robotics_goal25`,
`native_reference_goal25_diagnostic_v1` and settled-goal protocols. Historical
runners and evidence live in a separate audit archive; the current dashboard
and result watchers do not consume them. In particular, local-replay goals
must not replace recorded or published benchmark goals.

Current robotics evaluations execute exactly **25 native commands per task**;
50 evaluation tasks do not mean a 50-command horizon. Longer 50-command tests
are deferred until the required 25-command comparisons are complete and
reviewed. They require separately frozen tasks, deadlines and result identities.

The existing Push-T/Cube reproduction selects goals 25 native commands ahead and allows 50 execution commands, replanning every 25. Its published task list, initial-success handling and native success predicates remain unchanged. Scene is a separately labeled dataset-goal project benchmark. OGBench Cube checks required object positions within 4 cm; Scene additionally requires the target button states and drawer/window positions within 4 cm.

## Optimizer diagnostics

`controller_suite.py` defines the current comparison: CEM with five-command
replanning; iLQR with and without measured-state TV-LQR; GN plan-once, GN with
five-command replanning, and both GN variants with TV-LQR. LeWM and DINO use
only CEM with five-command replanning. The horizon and execution budget are 25
native commands. Replanning shrinks the horizon to 25,20,15,10,5 and shifts the
previous solution as a warm start. Eight starts are parallel initializations
for one task, not eight independent evaluation tasks.

Current structured GN/iLQR configurations explicitly select `backend=jax`, ten iterations,
eight starts, analytical derivatives and native actuator boxes. They have no
additional unit step cap. Both minimize terminal latent MSE plus 0.1 times the
mean squared adjacent-command difference; magnitude regularization is zero.
This is also the default objective for new GN/iLQR solver instances and the
iLQR preset. Set `objective_smoothness=0` explicitly for a goal-only ablation.
Existing frozen experiments retain their declared objectives. Solver-only
comparisons must give CEM and GN/iLQR identical objective weights.
CEM uses goal MSE alone, 300 candidates,30 iterations and30 elites. This
objective difference is deliberate and must accompany reported comparisons.
The pinned upstream CEM implementation is unchanged. The project comparison
selects `BoundedCEMSolver`: it projects sampled commands into the native input
box before scoring and fits its next Gaussian to those feasible elites.
The original reproduction path can select upstream CEM without this adapter.
The comparison also uses five-command replanning and a 25-command budget,
which differ from the original 25-command replanning/50-command reproduction.

GN stacks the normalized goal and smoothness residuals, forms their analytical
action Jacobian, and solves the damped box-constrained quadratic subproblem.
It does not clip an unconstrained Newton direction. iLQR uses analytical
linearized dynamics, quadratic costs, control-limited backward QPs and a
nonlinear affine-policy forward rollout. Smoothness augments its internal state
with the previous command. This optimizer feedback is distinct from measured
state TV-LQR during execution. The external tracker minimizes squared state
tracking error plus squared input deviation with Q=I,R=I and terminal Q=I.

Both solvers evaluate step lengths 1,1/2,1/4,1/8 in parallel and retain the
incumbent if none improves actual rollout cost. This is finite candidate cost
minimization, not Armijo backtracking or a global convergence guarantee. Initial
normal-equation damping is `0.01/(2*d)` for target dimension d. GN keeps it fixed;
iLQR adapts it per start. Damping regularizes local steps, not the objective.

Full solves, start batches, candidate rollouts and TV-LQR are JAX JIT compiled
on the GPU. Torch retains the image encoder; DLPack exchanges device arrays.
FP32 model rollouts and analytical derivatives use FP64 QPs/normal equations.
The compiled QP enumerates faces only for one or two controls and uses a device
active set for larger problems, with a checked KKT certificate. Compilation is
reported separately from synchronized warm planning times. No fixed speedup
over CEM is assumed.

`sensitivity_backend=dense` is an explicit GN execution alternative to the
default contracted action sensitivities. It forms analytical state Jacobians
and propagates the same action Jacobian. Matrix shape and hardware determine
which implementation is faster; benchmark and accept each execution version.
It changes neither the objective nor the native-box QP.

New `timing_schema=disjoint_solver_gain_v2` records solver calls and TV-LQR gain
construction separately, excluding their respective compilation times. Earlier
feedback results' `plan_seconds` also included gain construction; do not add
their gain time again or compare that field directly to the new schema.
Solver-call time includes any encoding done inside the solver. The separate
`encoding_seconds` field records external feedback encoding only. Use total
observation-to-action time for comparisons that include all required encoding.

LeWM also has an explicit GPU Torch/autodiff comparison: GN and iLQR,
each either one 25-command plan or five-command shrinking-horizon replanning.
These use ten iterations, eight parallel starts and derivative chunks of eight,
with smoothness 0.1 and magnitude zero. CEM remains goal-only. The trained
embedding and action histories form the exact causal planning state; the image
encoder runs outside optimization. Both TF32 matmul and cuDNN are disabled for
accepted IEEE FP32 derivative execution. Each checkpoint must pass rollout,
derivative and native-environment acceptance before pilot/final evaluation.
This LeWM path is distinct from the structured analytical JAX implementation.
Primitive measured-state TV-LQR requires a separate validated LeWM adapter.

The older Torch `ilqr_restored` and projected-GN presets are historical
diagnostics with different settings, including 30 iterations or extra step
limits. They do not define the current comparison. Frozen experiments retain
their original source and numerical identity; code optimization requires a
new accepted execution version before deployment.

The bounded backward pass follows [Control-Limited DDP (ICRA 2014)](https://roboti.us/lab/papers/TassaICRA14.pdf),
using first derivatives of dynamics (iLQR). Neither success nor runtime dominance
over CEM is assumed. CPU and CUDA random streams differ; keep same-device controls
and report planning time separately from encoding and environment execution.

The historical JAX implementation is available only through
`planner=legacy_projected_gn`. It was formerly named `sqp` despite using projected
GN. Frozen experiments retain their own historical source; current code no
longer routes unknown planner names into that implementation.

## Measurements

The reporting scorecard for the fixed Square/Can object-motion suite uses
**reached by command25** as its primary goal-reaching metric: the declared
object is within4cm of its recorded goal at any measured command endpoint1–25.
Also report the existing **at command25** rate, mean/median final position
error in centimeters, and initial/newly acquired goal counts. A temporary
goal crossing and an accurate endpoint are different measurements. Continue
executing all25commands so the endpoint metric remains meaningful. Existing
endpoint results remain unchanged; this is an additional analysis of the same
logged trajectories, not a new execution protocol or a replacement result.

Report expert-continuation and zero-command baselines beside every learned
controller, including their errors. Object orientation, end-effector position
and orientation, and gripper opening are separate physical diagnostics. Exact
demonstration robot-pose matching is not required for positional goal success.
Keep all finite falls and failures. Report episode-cluster bootstrap95% intervals
for rates, mean error and paired error improvement over zero. These intervals
measure task sampling uncertainty for one checkpoint, not training-seed
variability. Fewer than two distinct source episodes cannot estimate
between-episode uncertainty. Keep insertion/bin-placement task success separate.
Do not infer a per-task success rate from an average error, image similarity or
a model's own latent training loss.

Generate a scorecard without rerunning the simulator:

```sh
python -m fourier.robotics_scorecard \
  --folder results/final__square__fourier \
  --tasks tasks/validation-motion50.json \
  --review final__square__fourier-review.json \
  --output reports/square-fourier-scorecard.json
```

The postprocessor requires all50fixed tasks in each of the three modes, a
matching technical review and source/checkpoint/task identities, all25native
commands and all26 measured states. It writes a separate provenance-bearing
sidecar and does not change scientific inputs or native scores. Its command
selection timing includes planning/encoding when invoked; native stepping is
reported separately. It does not claim solver-only latency.

The>=8cm eligibility rule makes the current suite an **object-transport
challenge**, not a representative measure of all RoboMimic phases. Preserve
these fixed tasks across methods. A future broader suite should freeze
source-defined approach, grasp/lift, transport and placement strata before
evaluating models; it must have a separate task-list identity. Do not add easy
windows or remove failures after observing scores. Final tests must remain
separate from the validation windows used for development.

Causal replay starts at recorded frame0 and executes the recorded prefix to the shared start index. The model sees only its declared observations and actual past commands. Object state/XML are used only for reset and scoring. Expert-continuation and zero-command baselines share exactly the same start and target. The controller always consumes 25 commands, without early stopping on native task success.

Campaigns reserve whole episodes for validation/test. Legacy50-window validation lists were selected without model outcomes or object-motion filtering; retain them as historical evidence. The new object-motion protocol uses its explicitly documented motion eligibility criteria and a separate task-list identity. Validation evidence is not final-test performance. Freeze any stricter pose tolerances and final-test tasks before final comparisons. Preserve initially satisfied counts and paired task uncertainty.

## Observations and timing

LeWM and structured manipulation variants receive front/wrist RGB plus measured EEF xyz, quaternion and two finger positions. DINO-image receives front RGB; DINO-proprio receives front RGB plus measured robot pose. These observation groups must be labeled separately; architecture rankings cannot silently claim matched observations.

Model preprocessing is 224 pixels. Native source images may be 84 pixels; preserve those bytes and use the same preprocessing at evaluation. Can/Square native commands have 0.05 s control intervals, unlike the VP² RoboSuite release's 1 s interval. Equal command counts do not imply equal physical duration.

# Square and Can: unfiltered 25-command dataset goals

`robotics_dataset_goal25_v1` samples 50 distinct valid start rows uniformly
without replacement from a whole-episode validation or test split. It calls
`fourier.evaluation.task_list`, the same sampler used by our OGBench dataset-goal
evaluations. The goal is the recorded frame 25 native commands later. There is
no object-motion threshold, workspace filter, source-group balancing, or
filtering by model/expert/zero-input outcomes. All models and training seeds
share one frozen task list per environment.

The simulator replays the recorded prefix causally and executes exactly 25
commands for the expert, zero-input baseline, and learned controller. The
continuous seven-channel control interface, trained observation inputs, weights,
4 cm object-position tolerance, and CEM replanning every five commands remain
unchanged. This is a project short-horizon dataset-goal evaluation, not the
official named OGBench task suite or full Square insertion/Can placement success.

Report goal reaching by command 25 on **all 50 windows**, endpoint reaching at
command 25, initially satisfied count, and the expert/zero-input baselines.
Additionally report newly reached goals divided by the number of initially
unsatisfied windows; if there are no such windows, that rate is undefined.
Keep physical endpoint errors and episode-cluster uncertainty alongside rates.
Do not treat 50 possibly correlated windows as 50 independent demonstrations.

Earlier `robotics_object_motion_goal25_v1` results used an 8 cm source-motion
filter and balanced source groups/episodes. Preserve them as separately labeled
motion-goal diagnostics. Their scores do not count toward this unfiltered release.
