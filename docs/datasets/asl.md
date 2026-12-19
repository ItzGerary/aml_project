> **Historical documentation:** This document records the initial planning or dataset inspection stage. Some proposed steps and status checklists predate the final experiments. See the main README and experiment notebooks for the submission workflow.

# American Sign Language Dataset (ASL)

## 1. Dataset Information

- Name: ASL Fingerspelling Dataset A
- Authors: Nicolas Pugeault and Richard Bowden
- Publication year: 2011
- Source: https://empslocal.ex.ac.uk/people/staff/np331/index.php?section=FingerSpellingDataset
- Acquisition device: Microsoft Kinect
- Original modalities: RGB and depth
- Selected modality: RGB only
- Number of classes: 24
- Number of signers: 5
- Total RGB images: 65774
- License: Explicit licensing terms not yet verified

Reference:

Pugeault, N., and Bowden, R. (2011).
Spelling It Out: Real-Time ASL Fingerspelling Recognition.
IEEE Workshop on Consumer Depth Cameras for Computer Vision,
held jointly with ICCV 2011.

The letters J and Z are excluded because they involve motion.

## 2. Acquisition

Archive:

    data/raw/asl/fingerspelling5.tar.bz2

Extracted RGB dataset:

    data/raw/asl/dataset5/

Download command:

    wget -c "https://www.cvssp.org/FingerSpellingKinect2011/fingerspelling5.tar.bz2" -O data/raw/asl/fingerspelling5.tar.bz2

Archive contents:

- Total PNG files: 131668
- Directory entries: 126
- RGB images: 65774
- Depth images: 65894

Only RGB images were extracted.

Extraction command:

    tar -xjf data/raw/asl/fingerspelling5.tar.bz2 -C data/raw/asl/ --wildcards 'dataset5/*/*/color_*.png'

The original archive is retained for reproducibility.

## 3. Dataset Structure

    dataset5/
    ├── A/
    │   ├── a/
    │   ├── b/
    │   └── ...
    ├── B/
    ├── C/
    ├── D/
    └── E/

The first directory identifies the signer.
The second directory identifies the class.

Example filename:

    dataset5/A/a/color_0_0472.png

The numerical filename components require further
verification before being interpreted as recording identifiers.

## 4. Classes

a, b, c, d, e, f, g, h, i, k, l, m,
n, o, p, q, r, s, t, u, v, w, x, y

All five signers contain all 24 classes.

## 5. Verified Signer Distribution

| Signer | Images | Classes |
|--------|-------:|--------:|
| A | 12547 | 24 |
| B | 13898 | 24 |
| C | 13393 | 24 |
| D | 13154 | 24 |
| E | 12782 | 24 |
| Total | 65774 | 24 |

## 6. Verified Class Distribution

| Class | Images |
|-------|-------:|
| a | 2676 |
| b | 2728 |
| c | 2916 |
| d | 2680 |
| e | 2681 |
| f | 2615 |
| g | 2679 |
| h | 2696 |
| i | 2631 |
| k | 2939 |
| l | 2754 |
| m | 2710 |
| n | 2694 |
| o | 2656 |
| p | 2803 |
| q | 2672 |
| r | 2940 |
| s | 2784 |
| t | 2624 |
| u | 2653 |
| v | 2738 |
| w | 3108 |
| x | 2731 |
| y | 2666 |
| Total | 65774 |

Class imbalance ratio: 1.19

## 7. Archive Consistency

- Expected RGB files: 65774
- Extracted RGB files: 65774
- Missing RGB files: 0
- Unexpected RGB files: 0

Archive consistency verification: PASSED

## 8. Image Quality Inspection

A reproducible random sample of 500 RGB images was inspected,
with 100 images per signer and random seed 42.

| Property | Result |
|----------|--------|
| Images inspected | 500 |
| Unique resolutions | 473 |
| RGB images | 500 |
| Unreadable images | 0 |

A visual grid containing seven classes across all five
signers was generated.

Observations:

- Highly variable image resolutions and aspect ratios.
- Indoor backgrounds with visible objects and furniture.
- Portions of faces and clothing visible in some images.
- Differences in hand appearance, scale and orientation.
- Observable image artifacts and blur.
- All sampled images successfully decoded.

A complete corruption and duplicate audit remains pending.

## 9. Proposed Splitting Strategy

Use signer-independent partitions:

- Training: 3 signers.
- Validation: 1 signer.
- Testing: 1 signer.

All images from a particular signer must remain in the
same partition.

Exact signer assignments will be determined during
implementation of the reproducible splitting pipeline.

Selected experiments may be repeated with alternative
held-out signers to assess sensitivity to the partition.

## 10. Proposed Preprocessing

- Preserve RGB channels.
- Preserve original image aspect ratios.
- Resize the longest image side to 128 pixels.
- Pad images to 128 x 128.
- Apply consistent ImageNet normalization.
- Avoid horizontal flipping by default.
- Avoid large rotations.
- Consider conservative photometric augmentation.
- Preserve original backgrounds.

Aspect-ratio-preserving resizing is important because
distorting hand geometry could affect recognition and
cross-dataset transferability.

The padding strategy must remain consistent across methods.

Raw images must remain unchanged.

## 11. Relevance to Research

Strengths:

- Balanced class and signer distributions.
- Complete class coverage across all signers.
- Explicit signer identifiers.
- Suitable for signer-independent evaluation.
- More visually complex backgrounds than LSM.
- Useful for studying cross-domain visual representations.

Limitations:

- Only five independent signers.
- Evaluation may depend strongly on the held-out signer.
- Potential redundancy between consecutive captures.
- Variable image dimensions and quality.
- Potential background and signer-specific shortcuts.
- Explicit licensing terms remain unverified.
- Static fingerspelling does not represent complete sign language.

Research hypothesis:

The more complex backgrounds and variable hand framing
may encourage robust visual feature learning. However,
the limited number of signers and potential collection
biases may restrict transferability.

These hypotheses remain to be experimentally evaluated.

## 12. Status

- [x] Dataset downloaded.
- [x] Archive inspected.
- [x] RGB images extracted.
- [x] RGB image counts verified.
- [x] Class labels identified.
- [x] Signer identifiers identified.
- [x] Class coverage checked for every signer.
- [x] Preliminary image quality inspected.
- [x] Representative images visually inspected.
- [ ] Confirm explicit licensing terms.
- [ ] Complete corruption and duplicate audit.
- [ ] Generate reproducible dataset manifests.
- [ ] Generate signer-independent partitions.
- [ ] Generate low-resource subsets.
- [ ] Implement dataset loader.

## 13. Local Archive Checksum (SHA-256)

48ca2e3ed2319c1fdd965d6abebe9f79b4c625010194fc2ba51be40cdda33609  data/raw/asl/fingerspelling5.tar.bz2
