# Adapting your stack and asking for help

This is a research framework, not a distribution of every downstream driving
stack. The default path is capture, export and offline model inspection first;
live perception/planning/control are connected through your own interfaces.
There is no requirement to publish your planner or copy the historical
competition implementation. See [the validator contract](VALIDATION.md).

## Work on the smallest failing boundary

Use this order rather than launching the entire system to diagnose every error:

1. Run the CPU tests and synthetic replay without MORAI. Deliberately failed
   replay cases are expected and exercise verdicts, not detector performance.
2. Use `doctor --live` for fresh Ego reception. This is read-only; it does not
   certify SaveSensorData, collision observation or a working controller.
3. Keep Ego parked, check native capture and inspect the files locally.
4. Stop or pause simulator work before expensive offline GPU checks on a
   resource-limited PC. Do not attribute a simulator slowdown to the model
   without CPU/GPU and telemetry evidence.
5. Connect the stack's readiness/route hook before the controller start hook.
   Check frames, units, topics and ownership on a clear, low-speed scene.

Common fixes belong in your configuration or a small integration wrapper:
workspace sourcing, launch commands, route API translation and message/frame
conversion. Changes to the evaluator's verdict rules, file integrity checks or
simulator message contract need separate regression tests. Do not hide a
broken interface by inflating timeouts, ignoring collisions or declaring a
missing input optional without explaining the resulting limitation.

For online detector integration, explicitly assign sensor bundling, acquisition
clock provenance, frame transforms, stale-data rejection and ego-footprint
handling to the adapter. A new raw-native MRP inference produced an Ego-vehicle
proposal; do not pass raw detector boxes straight to the planner or invent a
box threshold merely to hide it. Qualify any calibrated point/output filtering
against nearby real objects as well. These integration steps and the historical
production wrapper's postprocessing are not supplied by a packet schema.

## A useful AI-agent handoff

An AI coding agent can help adapt a wrapper, inspect a message schema or reduce
an error to a test. Give it a bounded task and evidence, rather than permission
to make a vehicle move or clean the whole machine. For example:

```text
I am integrating morai-sim-reliable-perception at commit <SHA> with my own
<ROS distribution / stack revision>, using MRP <build> on <OS>.

Goal: adapt the readiness/route wrapper. Do not change planner/controller
algorithms, simulator assets, raw captures, model files, or global services.
Do not send control commands or start a live drive without my approval.

Reproduction: <minimal command and sanitized config>
Expected: <one observable outcome>
Actual: <exact error, small log excerpt, exit code>
Inputs/outputs: <topic types, frame IDs, units, rate and timestamp convention>
Already checked: <CPU replay / fresh Ego / parked capture / offline inference>

First inspect the current interface and explain the mismatch. Make the
smallest local fix, add a mock/offline regression test where possible, and
report what is still unverified. Never treat a passing mock as a live drive.
```

An agent cannot infer an unavailable vendor schema, account permission or
calibration from a screenshot alone. If the problem depends on a licensed
simulator behavior, record the build and a minimal reproduction and leave an
issue rather than claiming it solved.

## What to include in an issue

Use [the issue form](https://github.com/fluffyluv/morai-sim-reliable-perception/issues/new/choose).
Include the framework commit, Python/OS, MRP and ROS-message versions; add GPU,
driver and image details only for model/build problems. State which boundary
passed and which failed, with the exact command, expected result and actual
error. For live runs distinguish a driving verdict from a telemetry or cleanup
failure. If reproducible only under heavy load, include resource observations.

Prefer a tiny synthetic fixture, redacted config and relevant log lines. Do
not upload credentials, access tokens, license/account files, vendor maps,
unreviewed recordings, full bags, private workspace paths or whole datasets.
Runtime evidence can embed your command arguments, scenario contents and local
paths; inspect it before sharing. Dataset/weight access remains a separate
[request process](DATA_AND_WEIGHTS.md), not an issue attachment.

Issues can document unsupported configurations as well as bugs. A report is
most useful when another person can reproduce the specific boundary without
your complete computer environment; integration support is not a guarantee
that every ROS stack, GPU or MORAI build will work unchanged.
