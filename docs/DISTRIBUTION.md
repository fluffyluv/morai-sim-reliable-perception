# Data and model distribution proposal

Measured 2026-12-11. This is a storage and access proposal, not an announcement
that data or model downloads are already public. Access remains
[request-based](DATA_AND_WEIGHTS.md). No paid subscription or upload was made
to prepare this guide.

## What would be distributed

| Material | Measured size | Proposed treatment |
| --- | ---: | --- |
| Framework code, configs, examples, paper-result tables | Small Git checkout | Public GitHub; no dataset/model binaries in Git |
| Metadata-cleaned E12 weights | 200,074,947 bytes; 156.27 MB compressed bundle | Requested, tensor-identical derivative with a model card; original 215,840,895-byte checkpoint is preserved |
| Portable training candidate, 30,750 scenes | 18,324,333,390 bytes; 12.26 GB in 18 tar.gz shards | Privately packaged after full selected-input audit; not approved/publicly uploaded |
| Curated inspection candidate, 46 scenes | 28.23 MB; 18.83 MB compressed | Inspect first; selection is not an unbiased evaluation subset |
| Entire preserved training export trees | 63,341,543,877 bytes, 63.34 GB | Archival source; not a mandatory user download |
| TensorRT engine, compiler cache, old checkpoints | Environment-specific or redundant | Do not distribute as the normal installation path |

The candidate payload contains 123,000 Q90 RGB JPEGs (8.50 GB), 30,750 existing
unit-intensity **training** XYZI scans (9.45 GB), native LiDAR 3D GT (35.2 MB)
and portable JSON metadata. Do not apply the native-MRP `/255` conversion to
these already-derived training scans. The earlier
[storage inventory](../results/release_storage_inventory.json) is a rough
filename-selection estimate, not the final package layout. The preserved
trees include other modalities, alternate point files and private provenance
that are not part of the requested delivery candidate.

The private candidate now has versioned manifests, per-file/shard SHA256,
class/sensor/coordinate descriptions and unchanged split groups. Shards were
bounded by about 1 GiB of uncompressed members, so each is below 2 GiB.
Use [the delivery verifier](../tools/verify_delivery.py) to check archive and
member bytes without extracting. Preparing candidates does not approve their
transfer or redistribution. Review the [dataset card](REFERENCE_DATASET.md).
The [qualification summary](../results/private_delivery_verification.json)
contains measured identities and sizes, not private file listings/downloads.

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
| Existing private Drive, individually approved | Existing quota was checked privately and can hold the current compressed candidates; no upload made | Lowest-effort first transfer after rights review; no public folder link |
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

Keep code and installation instructions on GitHub. Start with the requested
metadata-cleaned E12 checkpoint and a reviewed small sample, not the full 63 GB archive. After
redistribution conditions are confirmed, use manually gated Hugging Face for
the approximately 18 GB training package and checkpoint if its storage policy
accepts the project. Use R2 signed links only if predictable hosting cost and
custom approvals are more important than a ready-made dataset/model page.
