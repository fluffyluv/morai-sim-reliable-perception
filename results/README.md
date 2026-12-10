# Experimental results

These are development comparisons from the submitted manuscript. Different tables use different models, evaluation regions, precision modes, and input records; their numbers are not interchangeable.

## Combined detection development

`detection_common30.csv` compares configurations on the same 4,614-scene development validation split. Center-distance AP is averaged over 0.5, 1, 2, and 4 m gates inside XY radius <30 m. The main FP32 mAP comparison is 76.62 → 96.39%. Training data, image input, and training settings changed together, so this is not an isolated data or architecture ablation.

The metric follows [nuScenes-style matching/AP conventions](../docs/FOUNDATIONS.md#detection-metric),
adapted to three MORAI classes in the local ego/LiDAR frame. This is not an
official nuScenes benchmark, nuScenes-data experiment or NDS score.

## Matched collection-composition comparison

`matched_data_composition.csv` evaluates two 5,000-scene Sunny 13:00 training datasets against each validation set. Architecture, 512×1056 input, initialization, seed, and 24 epochs are matched. The train splits contain 4,255/4,250 scenes and receive 25,536/25,512 optimizer updates. Evaluation uses AMP over the full model region.

| Validation set | Old-data model mAP [%] | Revised-data model mAP [%] |
| --- | ---: | ---: |
| Old, 745 scenes | 83.47 | 87.63 |
| New, 750 scenes | 89.93 | 91.00 |

This is a single-seed, same-map comparison of revised layouts and splits, not a 30,750-scene quantity ablation. Cross-dataset geometric overlap was not audited. Obstacle AP at 30–50 m decreased, and new-set Vehicle AP declined slightly; not every class or range improved. Do not treat 83.47 → 91.00%, which changes validation sets, as the gain.

## Fixed-model processing time

`inference_latency.csv` and `benchmark_protocol.json` describe final-checkpoint measurements on an RTX 5060 Ti 16 GB. Each setting has 384 post-warmup measurements from 96 unique inputs. The practical parallel-branch configuration changes from 140.36 to 99.86 ms mean after camera TensorRT and head optimization.

Timing spans in-memory JPEG preprocessing, GPU inference, and CPU box return. It excludes disk reading, ROS/LAN transfer, tracking, planning, and control. The 420.09 ms `original` row restores a materialized pooling tensor in the final model for comparison; it is neither the original paper's benchmark nor a historical first-model measurement. Full-region mAP stays near 94.068%; it is not the 30 m FP32 score above. Strict numerical parity was not established for every output score.

## Collection time

`dataset_acquisition_time_audit.json` sums one recorded accepted-scene timer per final scene: 149,984.09 s, or 41.66 h for 30,750 scenes, averaging 4.88 s/scene. Capture and settling waits are included; retries, outer setup, pauses, conversion, and transfer are excluded. The sum spans collection sessions and is not calendar time or complete pipeline throughput.

## Temporal consistency

The historical tracker adapts [Jaeyoung Jo's ROS1/C++ EKF implementation](https://github.com/jaeyoungjo99/ekf-multi-object-tracking).
Its separately hosted modified fork and the boundary between core tracking,
surrounding motion/UUID policies and this public release are documented in
[tracking provenance](../docs/FOUNDATIONS.md#historical-tracking).
The rows below are preserved experiment summaries; this companion does not
bundle the historical tracker/policy nodes, bags or a complete MOT replay kit.

`temporal_consistency.csv` collects separate recorded-input diagnostics. Pedestrian association uses 351/354 input frames and 906/907 output ticks for same/opposite-direction pairs. ID replacement candidates are defined by proximity to reference object positions, not a standard MOT benchmark. Same-direction multi-ID ticks fall from 138 to 15 while mean XY error changes from 0.17626 to 0.17849 m.

A separate motion-classification replay reduces a stationary pedestrian track's false-dynamic duration from 2.614 to 0.951 s; an additional false track still contributes 1.839 s. Existing walking recordings incur 0–0.073 s additional dynamic-entry delay. A separate 14-scene replay evaluates 5,822 of 5,986 inputs: vehicle 2 m correspondence recall changes from 80.26 to 85.86%, with precision changing from 98.14 to 96.88%.

In a stationary-box planner replay with recorded ego fixed, UUID inheritance reduces retained avoidance entries from three to one. These results do not establish an actual closed-loop success-rate gain.

## Validator archive

`validator_archive_snapshot.csv` summarizes an October 31 archive snapshot: 75 deduplicated playable recordings, comprising 50 collision, nine standstill, eight timeout, one route-failure, and seven success labels. These are selected stored verdicts from mixed GT-object and BEVFusion runs, not independently attributed perception failures or an overall success-rate sample.
