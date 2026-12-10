# Historical reference dataset card

This card describes the **requested historical MR training data**, not a public
download and not data newly collected in MRP. The code targets MRP `26.R1.H3`;
these 30,750 scenes were collected with competition MR `25.S4.MolitCamp03`.
See [access conditions](DATA_AND_WEIGHTS.md) before requesting a transfer.

## Composition and preserved splits

| Cohort | Train | Development validation |
| --- | ---: | ---: |
| Sunny 11:00 | 4,250 | 750 |
| Sunny 13:00 | 4,250 | 750 |
| Sunny 15:00 | 4,250 | 750 |
| Foggy 11:00 | 4,250 | 750 |
| Foggy 13:00, original supported export | 4,249 | 750 |
| Foggy 13:00, replacement scene | 1 | 0 |
| Foggy 15:00 | 4,250 | 750 |
| Sunny 11:00 obstacle supplement | 212 | 38 |
| Sunny 13:00 obstacle supplement | 212 | 38 |
| Sunny 15:00 obstacle supplement | 212 | 38 |
| **Total** | **26,136** | **4,614** |

The delivery candidate preserves these assignments. It does not make a new
split or present a validation alias as an independent test set. Layout IDs and
exact four-image/LiDAR content groups did not overlap across train/validation
in the 2026-12-11 audit. This is narrower than independence of map, asset,
viewpoint or nearby layouts: both splits share the simulator/map domain and
were used during development.

The retained training annotations contain 26,911 vehicle, 19,186 pedestrian and
24,512 obstacle boxes, covering 122 asset names in their original metadata.
Animal semantics are retained in provenance and mapped to Pedestrian for
training. There are 1,500 scenes with no retained training boxes after the
original collection/annotation policy; that does not prove the entire camera
view is free of every possible object. No annotations were added or removed
by packaging.

## File and coordinate contract

- Four original-resolution **Q90 RGB JPEGs** per scene: front/back 1280×720,
  front-left/front-right 640×480. Existing JPEG bytes are preserved, not
  recompressed. This is not a lossless PNG release.
- Little-endian float32 **XYZI**, 19,200 points per scene. These existing
  **training** files already use unit intensity `[0,1]`. Do **not** divide by
  255 again. New MRP native capture and live ROS `ros255` inputs have a separate
  conversion step; do not confuse the two paths.
- X forward, Y left, Z up in the native LiDAR frame. Zero returns are retained
  in the file; the reference model pipeline applies its invalid-point policy.
- Training boxes are `[cx, cy, cz, length, width, height, yaw_rad]` with a
  geometric-center origin. They are upright fixed-yaw enclosures of the native
  full-roll/pitch/yaw corners, not resized catalog dimensions.
- Native LiDAR `Instance` and `Instance_8Points` text is included unchanged.
  Parent/component identity, asset and original semantic fields remain in the
  JSON annotations. Do not merge a composite asset's component boxes by parent
  ID alone.
- Camera matrices and image sizes remain in each scene's JSON record. A
  calibration summary is included; tiny historical floating-point differences
  are not rounded away in the records.

The portable candidate contains JSON infos rather than executable Python
pickles. Sensor files and labels are unmodified, but filenames in the infos
are prefixed by cohort and sample IDs are namespaced to be portable. Source
manifests and infos are identified by SHA256; original private home/workspace
paths and full acquisition logs are not copied into a delivery.

## What was checked

The compact [qualification record](../results/private_delivery_verification.json)
identifies the private candidates, original/cleaned weight hashes and actual
restored-input checks. No download link is embedded in that record.

All 123,000 JPEGs decoded at their declared dimensions. The 30,750 XYZI files
were checked for complete finite records and unit intensity. The 61,500 native
annotation files parsed, and every retained training box was compared with its
native-corner enclosure. Selected sensor/GT bytes matched their source
manifest checksums. These checks cover **215,250 sensor/GT files**, not every
file in the much larger preserved archival tree.

This is integrity and geometric-consistency evidence, not a visual review of
every scene, perfect annotation, sensor simultaneity or an accuracy guarantee.
The single-frame dataset supplies no synchronized motion/velocity supervision,
MOT identity benchmark or real-world generalization benchmark. Very sparse
and zero-LiDAR-return distant objects remain an important limitation of the
sensing/model setup; broad asset coverage cannot guarantee recognition.

## Small inspection candidate

A 46-scene inspection subset retains original train/validation membership
(28/18). It was deliberately selected for class diversity, far range and
animal examples across cohorts, not sampled for an unbiased AP estimate.
Inspect it before requesting or restoring the full dataset. Its private
archive and the metadata-cleaned model candidate can be verified with
[`tools/verify_delivery.py`](../tools/verify_delivery.py).

## Receiving an approved bundle

The author provides the agreed files, `BUNDLE.json`, `FILES.jsonl` and
`SHA256SUMS` through an approved private channel. No access approval, hosting
subscription or redistribution right is implied by the existence of local
candidates. Code's Apache-2.0 license does not automatically license this data.

First check the manifest/checksums against the identity communicated by the
author, then verify the shards and member bytes **without extraction**:

```bash
python tools/verify_delivery.py --bundle /path/to/approved_bundle/BUNDLE.json --contents
```

The verifier reads files only: it never downloads, extracts, unpickles,
executes a checkpoint or contacts MORAI. It rejects unsafe paths, links,
duplicate/unexpected members, missing files and checksum mismatches. A valid
checksum proves agreement with a trusted manifest, not who authored it or
whether you have permission to redistribute it.

Restore the verified shards into a **new empty directory**, preserving their
relative paths. `infos/train.json` and `infos/val.json` are ready for
[`run.py check/train/infer`](BEVFUSION.md); do not feed this already-derived
package through native-MRP conversion again. Keep the requested weights in a
separate directory and review [the model card](REFERENCE_MODEL.md).
