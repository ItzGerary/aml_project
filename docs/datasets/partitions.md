# Experimental dataset partitioning

## 1. Experimental protocol

All primary experiments use fixed dataset partitions.

Partition-generation seed: 42.

Model-training seeds: 42, 123, 2026.

Partition generation is independent of model-training
randomness.

Training partitions are used for parameter optimization
and low-resource subset generation.

Validation partitions are used for model selection.

Test partitions are reserved for final evaluation.

## 2. Input inventory

The partitioning procedure uses the validated cleaned
manifest containing 458,339 images and 100
language-specific classes.

No additional images are excluded during partitioning.

## 3. Dataset-specific strategies

### LSM

Signer-independent partitioning.

Training signers:

S1, S2, S4, S6, S7, S8, S9, S11, S12,
S13, S14, S15, S16, S17, S19.

Validation signers:

S3, S5, S10.

Test signers:

S18, S20.

The original official test inventory is preserved.

### ASL

Signer-independent partitioning.

- Training: C, D, E.
- Validation: B.
- Test: A.

### ArSL

Similarity-group-aware stratified partitioning.

Target proportions:

- Training: 70%.
- Validation: 15%.
- Test: 15%.

All strong similarity connected components are
assigned entirely to one experimental partition.

The greedy allocation objective balances:

- Per-class image counts.
- Overall image counts.
- Similarity group counts.
- Group-size strata.

Group-size strata:

1, 2, 3-5, 6-10, 11-20, and 21+ images.

Groups are processed in a reproducibly shuffled order.

The objective gives additional weight to class balance
and weights relative errors by desired partition size.

### LSE

Preserve cleaned official partitions.

The official evaluation partition is mapped to the
experimental test partition.

Filename-derived recording hints are preserved as
partitioning constraints.

## 4. ArSL allocation refinement

The initial allocation balanced class and image counts
but concentrated larger similarity groups in validation
and test.

The corrected allocation additionally balances group
counts and group-size distributions.

| Metric | Initial | Corrected |
|--------|--------:|----------:|
| Training group proportion (%) | 89.17 | 69.82 |
| Validation group proportion (%) | 5.42 | 15.08 |
| Test group proportion (%) | 5.41 | 15.10 |
| Training mean group size | 2.14 | 2.74 |
| Validation mean group size | 7.54 | 2.69 |
| Test mean group size | 7.55 | 2.68 |

The refinement was performed before model training,
using metadata and grouping information only.

## 5. Final image distribution

| Dataset | Train | Validation | Test | Total |
|---------|------:|-----------:|-----:|------:|
| LSM     | 209034 | 43058 | 27619 | 279711 |
| ArSL    | 33941  | 7203  | 7190  | 48334 |
| ASL     | 39329  | 13898 | 12547 | 65774 |
| LSE     | 56093  | 6106  | 2321  | 64520 |
| Total   | 338397 | 70265 | 49677 | 458339 |

## 6. Partitioning group distribution

| Dataset | Train | Validation | Test |
|---------|------:|-----------:|-----:|
| LSM     | 15    | 3    | 2 |
| ArSL    | 12388 | 2676 | 2679 |
| ASL     | 3     | 1    | 1 |
| LSE     | 1110  | 1105 | 69 |

## 7. Validation

- All 168 automated tests passed.
- All 458,339 cleaned images assigned exactly once.
- All existing metadata preserved.
- Complete class coverage in every dataset partition.
- No exact pixel duplicates.
- No overlapping partitioning groups.
- No known signer overlap.
- All 94,568 strong ArSL similarity edges preserved.
- Original LSM test inventory preserved.
- Original LSE evaluation inventory preserved.
- Byte-for-byte partition reproducibility verified.

## 8. ArSL balance

Maximum deviations from target proportions:

- Overall image proportions: 0.222 percentage points.
- Per-class proportions: 1.084 percentage points.
- Overall group proportions: 0.181 percentage points.

All group-size strata closely follow the intended
70/15/15 distribution.

## 9. Methodological limitations

LSM and ASL use known signer-independent partitions.

ArSL and LSE cannot be claimed to be signer-independent
because verified signer metadata is unavailable.

Similarity groups and filename-derived recording hints
are leakage-prevention constraints rather than verified
independent recording identities.

ASL has only one primary test signer.
LSM has only two primary test signers.

Consequently, results across images should not be
interpreted as estimates over equally many independent
signers.

The primary partitions must remain fixed throughout
model development and experimental comparisons.

## 10. Artifact fingerprints

```text
0b0a4973a645e6564dbcd23bb6a888531675f9f1a846431f7b68adf00a68f359  data/processed/manifests/cleaned_manifest.csv
a622618ad0ab35b5ccd22b3bdd07d6feb486291b0a6776e9f7c191925204731d  data/processed/duplicates/arsl_near_duplicate_candidates.csv
093e4c4ff65443ac188e697b3026a69f5e1642cc02b55fc5bb52cd626ab4f0ea  data/processed/manifests/partitioned_manifest.csv
```
