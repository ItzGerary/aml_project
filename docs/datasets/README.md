# Dataset Inventory

## Overview

The project investigates knowledge transfer between four
static fingerspelling image datasets.

| Dataset | Language | Images | Classes |
|---------|----------|-------:|--------:|
| LSM | Mexican Sign Language | 279716 | 21 |
| ArSL | Arabic Sign Language | 54049 | 32 |
| ASL | American Sign Language | 65774 | 24 |
| LSE | Spanish Sign Language | 66942 | 23 |
| Total | | 466481 | 100 |

Counts represent acquired image files before cleaning,
duplicate removal and evaluation-related exclusions.

The 100 classes are language-specific labels, not
necessarily 100 unique physical hand configurations.

## Individual Dataset Documentation

- [Mexican Sign Language](lsm.md)
- [Arabic Sign Language](arsl.md)
- [American Sign Language](asl.md)
- [Spanish Sign Language](lse.md)

## Raw Dataset Locations

    data/raw/lsm/MSL-ABC/
    data/raw/arsl/ArASL_Database_54K_Final/
    data/raw/asl/dataset5/
    data/raw/lse/192/Original/

Original compressed archives are retained for reproducibility.

## Proposed Evaluation Protocols

### LSM

Preserve the official signer-independent test partition.
Generate a signer-independent validation partition from
the original training signers.

### ArSL

Investigate recording metadata and duplicate groups.
Construct reproducible stratified, duplicate-aware splits.

Signer independence cannot currently be established.

### ASL

Use signer-independent partitions with three training
signers, one validation signer and one test signer.

Selected experiments may use alternative held-out signers
to evaluate sensitivity to the partition.

Explicit dataset licensing terms remain to be confirmed
before redistribution.

### LSE

Preserve the official Evaluation partition.

Provisionally exclude development groups with ambiguous
recording identifiers shared with Evaluation.

Complete the cross-partition duplicate audit before
finalizing the evaluation protocol.

Signer independence cannot currently be established.

## Common Preprocessing

- Three-channel RGB model inputs.
- Grayscale channel replication when necessary.
- Aspect-ratio-preserving resizing.
- Padding to 128 x 128 pixels.
- Consistent ImageNet normalization.
- Conservative training augmentations.
- No horizontal flipping by default.
- Preserve natural background differences.

## Low-Resource Sampling

Construct balanced subsets with:

- 5 examples per class.
- 20 examples per class.

Prioritize signer and recording diversity where reliable
metadata is available.

Use temporally separated frames when recording diversity
is limited.

Low-resource subsets must be drawn exclusively from the
final training partition.

Validation and test partitions must remain fixed across
methods being compared.

## Data Leakage Prevention

- Audit all images for corruption.
- Detect exact duplicates.
- Investigate near-duplicate images.
- Preserve verified signer and recording groups.
- Prevent duplicate groups from crossing partitions.
- Never use test performance to select preprocessing,
  training hyperparameters or dataset partitions.

## Research Considerations

Potential explanatory variables for transferability:

- Training image count.
- Class count and class balance.
- Signer diversity.
- Recording diversity.
- Image resolution.
- Color modality.
- Background variability.
- Temporal redundancy.
- Feature-space dataset similarity.
- Task-vector similarity.

Associations between these variables and transfer performance
are exploratory and should not be interpreted as causal
without controlled experiments.

Evaluation protocols differ between datasets. Cross-dataset
absolute scores should therefore be interpreted carefully,
while transfer gains should primarily be measured relative
to the corresponding target-only baseline.

## Acquisition Status

- [x] LSM acquisition and preliminary inspection.
- [x] ArSL acquisition and preliminary inspection.
- [x] ASL acquisition and preliminary inspection.
- [x] LSE acquisition and preliminary inspection.
- [x] Individual dataset documentation.
- [ ] Complete corruption and duplicate audit.
- [ ] Finalize all evaluation protocols.
- [ ] Generate unified manifests.
- [ ] Generate reproducible dataset partitions.
- [ ] Generate low-resource subsets.
- [ ] Implement unified PyTorch dataset loaders.
