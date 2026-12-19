> **Historical documentation:** This document records the initial planning or dataset inspection stage. Some proposed steps and status checklists predate the final experiments. See the main README and experiment notebooks for the submission workflow.

# Mexican Sign Language Dataset (LSM)

## 1. Dataset Information

- Name: Mexican Sign Language Alphabet (static signs only)
- Author: Ricardo Morfin
- Publication year: 2023
- Source: https://zenodo.org/records/10067509
- DOI: 10.5281/zenodo.10067509
- License: CC BY 4.0
- Modality: Static RGB images
- Number of classes: 21
- Number of signers: 20
- Total images: 279716
- Sampled original resolution: 360 x 360

## 2. Acquisition

Archive:
    data/raw/lsm/MSL-ABC.7z

Extracted dataset:
    data/raw/lsm/MSL-ABC/

Download command:

    wget -c "https://zenodo.org/records/10067509/files/MSL-ABC.7z?download=1" -O data/raw/lsm/MSL-ABC.7z

MD5 checksum:
    d263efa295467f90a8a8ae93bb643f26

Checksum verification: PASSED

Extraction command:

    7z x data/raw/lsm/MSL-ABC.7z -odata/raw/lsm/

## 3. Dataset Structure

    MSL-ABC/
    ├── lsm-abc-A/
    │   ├── train/
    │   └── test/
    ├── lsm-abc-B/
    │   ├── train/
    │   └── test/
    └── lsm-abc-C/
        ├── train/
        └── test/

Each partition contains class-specific directories.

## 4. Classes

A, B, C, D, E, F, G, H, I, L, M, N, O, P, R, S, T, U, V, W, Y

The dataset contains 21 static sign classes.

## 5. Verified Dataset Statistics

| Group | Train | Test | Total |
|-------|------:|-----:|------:|
| A | 83264 | 9439 | 92703 |
| B | 84019 | 8841 | 92860 |
| C | 84814 | 9339 | 94153 |
| Total | 252097 | 27619 | 279716 |

All three groups contain the same 21 classes.

The class distributions are relatively balanced.

## 6. Signer Metadata

Training signers:

S1, S2, S3, S4, S5, S6, S7, S8, S9, S10,
S11, S12, S13, S14, S15, S16, S17, S19

Official test signers:

S18, S20

Number of unidentified signer filenames: 0

Train/test signer overlap: 0

Example filename:

    S16-N-1-32.jpg

The filename prefix identifies the signer. The remaining
numerical identifiers require further verification.

## 7. Image Quality Inspection

A reproducible random sample of 300 training images was inspected,
with 100 images from each variation group and random seed 42.

Results:

| Group | Inspected | Resolution | Color | Unreadable |
|-------|----------:|------------|-------|-----------:|
| A | 100 | 360x360 | RGB | 0 |
| B | 100 | 360x360 | RGB | 0 |
| C | 100 | 360x360 | RGB | 0 |

A visual grid of 21 training images was also generated.

Observations:

- Controlled green-screen background.
- Good hand visibility in inspected examples.
- Observable differences in hand orientation and positioning.
- Variation in hand appearance and illumination.
- Consistent square image dimensions in the inspected sample.
- Significant viewpoint variability within several classes.

These findings are based on preliminary sampling. A full
corruption and duplicate audit remains pending.

## 8. Proposed Splitting Strategy

Preserve the official test partition.

Divide the 18 original training signers into:

- Training: 15 signers.
- Validation: 3 signers.
- Testing: 2 official test signers.

Signer assignments must remain consistent across groups A, B and C.

Exact validation signer selection will be determined during
implementation of the reproducible dataset splitting pipeline.

Low-resource subsets should maximize signer and recording
diversity where possible.

## 9. Proposed Preprocessing

- Resize images to 128 x 128.
- Preserve RGB channels.
- Apply consistent ImageNet normalization.
- Avoid horizontal flipping by default.
- Avoid large rotations.
- Consider conservative photometric augmentation.
- Preserve original backgrounds for the main experiments.

Raw images must remain unchanged.

## 10. Relevance to Research

Strengths:

- Large number of labeled images.
- Multiple identifiable signers.
- Signer-independent official test partition.
- Multiple levels of gesture variation.
- Suitable for source pretraining and low-resource adaptation.
- Relatively balanced class distributions.

Limitations:

- Highly controlled green-screen background.
- Potential dataset-specific color bias.
- Only two independent test signers.
- Potential redundancy between images from the same recording.
- Static fingerspelling does not represent complete sign language.

Research hypothesis:

The dataset's size and hand-pose variability may support
positive cross-language transfer, while its controlled
background may introduce domain-specific biases that reduce
transferability to other collection environments.

This hypothesis remains to be experimentally evaluated.

## 11. Status

- [x] Dataset downloaded.
- [x] Archive checksum verified.
- [x] Dataset extracted.
- [x] Image counts verified.
- [x] Class labels identified.
- [x] Signer identifiers identified.
- [x] Official partition signer overlap checked.
- [x] Preliminary image quality inspected.
- [x] Representative images visually inspected.
- [ ] Complete corruption and duplicate audit.
- [ ] Generate reproducible dataset manifests.
- [ ] Generate training and validation partitions.
- [ ] Generate low-resource subsets.
- [ ] Implement dataset loader.
