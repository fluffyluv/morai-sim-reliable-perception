# Data and model distribution proposal

Measured 2026-12-11. This is a storage and access proposal, not an announcement
that data or model downloads are already public. Access remains
[request-based](DATA_AND_WEIGHTS.md). No paid subscription or upload was made
to prepare this guide.

## What would be distributed

| Material | Measured size | Proposed treatment |
| --- | ---: | --- |
| Framework code, configs, examples, paper-result tables | Small Git checkout | Public GitHub; no dataset/model binaries in Git |
| Reference E12 checkpoint | 215,840,895 bytes, 205.84 MiB | One requested, checksum-identified checkpoint plus model card/config |
| Selected training payload, 30,750 scenes | 18,081,274,180 bytes, 18.08 GB | Candidate request-based dataset package; not yet packaged/revalidated |
| Entire preserved training export trees | 63,341,543,877 bytes, 63.34 GB | Archival source; not a mandatory user download |
| TensorRT engine, compiler cache, old checkpoints | Environment-specific or redundant | Do not distribute as the normal installation path |

The candidate payload contains 123,000 Q90 RGB JPEGs (8.50 GB), 30,750 native
XYZI scans (9.45 GB), native 3D GT (35.2 MB), and training infos/calibration
(104.3 MB). The full inventory includes other native modalities, alternate
point files, per-scene JSON and provenance. See the machine-readable
[inventory](../results/release_storage_inventory.json) for the exact scope.
Archive compression ratio and derived conversion overhead are not yet measured.

Before delivery, create a versioned manifest, SHA256 list, class/sensor/coordinate
description and explicit split groups. Keep native files distinct from derived
JPEG/unit-intensity/upright-box training inputs. Prefer 1–2 GB shards for resume
and selective download; do not call these proposed shards existing files.

MORAI binaries, maps, asset catalogs, simulator credentials and personal license
files are excluded. Availability of local data is not proof of redistribution
permission. Confirm applicable simulator/data terms and the release conditions
before uploading either data or trained weights. Upstream code notices remain
separate from dataset/model permissions.

## Delivery options and costs

Prices below were checked against official pages on 2026-12-11, in USD before
tax. Quotas and terms can change.

| Option | Price / limitation | Fit for this project |
| --- | --- | --- |
| Existing private Drive, individually approved | Depends on the owner's existing plan/quota; quota was not verified | Lowest-effort first transfer after rights review; no public folder link |
| Hugging Face gated dataset/model | Free public storage is best-effort, not an unlimited entitlement; PRO is $9/month | Good dataset/model cards and manual approval; confirm storage eligibility first |
| Cloudflare R2 Standard | Current $0.015/GB-month; new/re-subscribed pay-as-you-go accounts from 2027-01-01: $0.0185/GB-month; 10 GB-month free tier | Low storage cost and signed links; requires an approval and link-issuance workflow |
| GitHub Release | Each release asset must be under 2 GiB | Suitable for a small unrestricted model if later approved, not request-gated dataset access |

Hugging Face gating defaults to automatic approval. Choose **manual approval**
for this project's contact-first policy. Gating controls initial access, not
what a downloaded file can technically be copied into. A private draft is not
the same as an approved public gated release.

For R2, budgeting a 20 GB dataset+model package gives storage-only costs of about
**$0.15/month now**, or **$0.19/month** for a new 2027 subscription. A 65 GB
archive budget gives about **$0.83/month now**, or **$1.02/month** at the new rate.
These examples assume the 10 GB free tier is otherwise unused, full-month
storage and request volumes within the free tier. R2 egress is free, but request
charges, billing rounding, optional Workers and taxes can add cost. Existing
pre-2027 subscriptions retain the old storage rate until 2027-03-15.

Sources: [HF storage limits](https://huggingface.co/docs/hub/storage-limits),
[HF pricing](https://huggingface.co/pricing),
[HF dataset gating](https://huggingface.co/docs/hub/datasets-gated),
[R2 pricing](https://developers.cloudflare.com/r2/pricing/),
[GitHub Release limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases).

## Recommended next step

Keep code and installation instructions on GitHub. Start with one requested
E12 checkpoint and a reviewed small sample, not the full 63 GB archive. After
redistribution conditions are confirmed, use manually gated Hugging Face for
the approximately 18 GB training package and checkpoint if its storage policy
accepts the project. Use R2 signed links only if predictable hosting cost and
custom approvals are more important than a ready-made dataset/model page.
