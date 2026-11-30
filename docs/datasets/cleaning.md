# Dataset quality, duplicate detection and cleaning

## 1. Original dataset inventory

| Dataset | Images | Classes |
|---------|-------:|--------:|
| LSM     | 279716 | 21 |
| ArSL    | 54049  | 32 |
| ASL     | 65774  | 24 |
| LSE     | 66942  | 23 |
| Total   | 466481 | 100 |

All 466,481 images were successfully decoded.
No corrupted or unreadable images were detected.

## 2. Image quality audit

Every image was inspected to obtain:

- Original width and height.
- Color mode.
- File size.
- Decoding validity.
- File SHA-256 fingerprint.
- Decoded RGB pixel SHA-256 fingerprint.
- 64-bit perceptual difference hash (dHash).

All original metadata was preserved.

## 3. Exact duplicate detection

Exact duplicate detection was performed globally across
all four datasets using decoded RGB pixel fingerprints.

| Dataset | Duplicate groups | Redundant pixel copies |
|---------|-----------------:|-----------------------:|
| LSM     | 2   | 5 |
| ArSL    | 459 | 5672 |
| ASL     | 0   | 0 |
| LSE     | 0   | 0 |
| Total   | 461 | 5677 |

The analysis identified:

- 6,138 images belonging to exact duplicate groups.
- 43 conflicting-label groups containing 86 images.
- No cross-dataset exact duplicates.
- No known cross-signer exact duplicates.
- No cross-official-partition exact duplicates.

Consistent-label duplicate groups retain the
lexicographically first relative path.

All members of conflicting-label exact duplicate
groups are excluded.

## 4. Near-duplicate screening

Candidate retrieval uses a 64-bit dHash and a
multi-index Hamming-radius search.

The maximum Hamming distance is four.

Quantitative verification uses grayscale images
resized to 64x64 and computes:

- Structural Similarity Index (SSIM).
- Tenth percentile of local SSIM (SSIM p10).
- Normalized Mean Absolute Error (MAE).

### Strong screening criteria

- Hamming distance <= 4.
- SSIM >= 0.90.
- SSIM p10 >= 0.70.
- MAE <= 0.025.

### Broader review criteria

- Hamming distance <= 4.
- SSIM >= 0.85.
- MAE <= 0.030.

Candidates satisfying the strong criteria are classified
as strong rather than broader review candidates.

The thresholds were calibrated through exploratory
visual and quantitative analysis of ArSL image pairs.

They are screening criteria, not independently
validated duplicate-classification thresholds.

## 5. ArSL near-duplicate analysis

The exhaustive ArSL search examined 543,488
perceptual candidate pairs.

- Strong candidate edges: 94,568.
- Broader review edges: 44,727.
- Strong multi-image components: 5,721.
- Images in multi-image components: 36,312.
- Singleton groups: 12,022.
- Total partitioning units: 17,743.
- Largest component: 54 images.
- Mixed-label components: 13.
- Images in mixed-label components: 170.

Strong connected components are used as
leakage-prevention groups.

Broader review edges are not used as splitting
constraints because of increased similarity chaining
and mixed-label grouping.

Mixed-label components retain their original labels
and are explicitly flagged in the cleaned manifest.

Near-duplicate grouping does not remove images.

## 6. Global near-duplicate analysis

The remaining screening covered:

- LSM cross-signer comparisons.
- ASL cross-signer comparisons.
- LSE cross-official-partition comparisons.
- All six cross-dataset combinations.

A total of 1,838,254 perceptual candidate pairs
were examined.

| Scope | Candidates | Strong | Review |
|-------|-----------:|-------:|-------:|
| Cross-dataset | 61035 | 0 | 0 |
| ASL cross-signer | 474 | 0 | 0 |
| LSE cross-partition | 2099 | 0 | 6 |
| LSM cross-signer | 1774646 | 8203 | 108262 |

No cross-dataset candidates satisfied the specified
quantitative screening criteria.

This does not guarantee the absence of all
cross-dataset leakage.

## 7. Dataset-specific cleaning decisions

### LSM

- Exclude five redundant exact copies.
- Preserve known signer separation.
- Preserve the original official test inventory.
- Retain perceptual candidates because visual review
  demonstrated misleading similarity between distinct
  signers and hand configurations.
- Use signer identifiers as partitioning groups.

### ArSL

- Exclude 5,629 redundant exact copies.
- Exclude 86 images with conflicting exact labels.
- Retain 48,334 images.
- Preserve all 32 classes.
- Use strong similarity components as partitioning groups.
- Retain and flag all 170 images in mixed-label components.

### ASL

- Retain all 65,774 RGB images.
- Preserve all 24 static fingerspelling classes.
- Use known signer identifiers as partitioning groups.

### LSE

- Preserve the official evaluation inventory.
- Precautionarily exclude development images whose
  filename-derived recording hints overlap with evaluation.
- Exclude 1,874 training images.
- Exclude 548 validation images.
- Preserve all 23 classes in every official partition.
- Apply no additional perceptual-match-based exclusions.

Final official partition sizes:

| Partition | Images |
|-----------|-------:|
| Train | 56093 |
| Validation | 6106 |
| Evaluation | 2321 |

Recording hints are not verified recording identities.

## 8. Final experimental inventory

| Dataset | Original | Excluded | Retained |
|---------|---------:|---------:|---------:|
| LSM     | 279716 | 5    | 279711 |
| ArSL    | 54049  | 5715 | 48334 |
| ASL     | 65774  | 0    | 65774 |
| LSE     | 66942  | 2422 | 64520 |
| Total   | 466481 | 8142 | 458339 |

Overall retention: approximately 98.25%.

### Exclusion reasons

- Redundant exact copies: 5,634.
- Conflicting exact labels: 86.
- LSE evaluation-overlapping recording hints: 2,422.
- Invalid images: 0.
- Near-duplicate exclusions: 0.

### Partitioning groups

| Dataset | Groups | Largest group |
|---------|-------:|--------------:|
| LSM     | 20     | 15975 |
| ArSL    | 17743  | 54 |
| ASL     | 5      | 13898 |
| LSE     | 2284   | 3977 |

These groups are partitioning constraints, not
necessarily independent recordings or signers.

## 9. Generated artifacts

- data/processed/manifests/raw_manifest.csv
- data/processed/manifests/audited_manifest.csv
- data/processed/manifests/cleaned_manifest.csv
- data/processed/manifests/excluded_manifest.csv

The cleaned manifest contains group_id and
arsl_mixed_label fields.

The excluded manifest records an explicit
exclusion_reason for each excluded image.

No original dataset files were modified or deleted.

## 10. Implementation validation

- All 157 automated tests passed.
- Final inventory integration checks passed.
- All 100 language-specific classes preserved.
- All 27,619 LSM official test images preserved.
- All 2,321 LSE official evaluation images preserved.
- Complete official partition class coverage preserved.
- All 94,568 strong ArSL similarity edges preserved.
- No repeated exact pixel hashes in the cleaned inventory.
- Every original image accounted for.

## 11. Methodological limitations

- Perceptual screening cannot guarantee absence of leakage.
- Uniform backgrounds can inflate structural similarity.
- Grayscale conversion can conceal color differences.
- The Hamming radius may miss related observations.
- Similarity grouping does not establish recording identity.
- Signer identities are unavailable for ArSL and LSE.
- LSE recording hints are not verified recording identities.
- Acquisition conditions may differ between partitions.
- Exploratory candidate reviews do not provide independent
  estimates of duplicate-detection precision or recall.

These limitations must be acknowledged when interpreting
cross-dataset transfer-learning and generalization results.

## 12. Reproducibility

Byte-for-byte reproducibility of the cleaned and excluded
manifests was verified by regenerating them from unchanged
inputs and comparing their SHA-256 fingerprints.

### Artifact fingerprints

```text
f62d5320bf5c02a3f310e1ba4eabfb2551cfa8f0b0a8c4e27149f3b47780503c  data/processed/manifests/audited_manifest.csv
a622618ad0ab35b5ccd22b3bdd07d6feb486291b0a6776e9f7c191925204731d  data/processed/duplicates/arsl_near_duplicate_candidates.csv
0b0a4973a645e6564dbcd23bb6a888531675f9f1a846431f7b68adf00a68f359  data/processed/manifests/cleaned_manifest.csv
08b29172fa5611ff45e8baa5e651edbb1948be6f44674bf06d490477581e4360  data/processed/manifests/excluded_manifest.csv
```
