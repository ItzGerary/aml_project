> **Historical documentation:** This document records the initial planning or dataset inspection stage. Some proposed steps and status checklists predate the final experiments. See the main README and experiment notebooks for the submission workflow.

# Spanish Sign Language Dataset (LSE)

## 1. Dataset Information

- Name: Spanish Sign Language (LSE) Fingerspelling Dataset
- Authors: Ignacio Marroquin, Elisa Cabana and Rosa E. Lillo
- Publication year: 2026
- Source: https://zenodo.org/records/21351703
- DOI: 10.5281/zenodo.21351703
- License: CC BY 4.0
- Associated repository: https://github.com/ecabestadistica/LSE-App
- Selected modality: Original RGB images
- Selected resolution variant: 192
- Number of classes: 23
- Original image count: 66942
- Number of signers: Unknown

## 2. Acquisition and Archive Integrity

Original archive:

    data/raw/lse/192.zip

Extracted dataset:

    data/raw/lse/192/Original/

Download command:

    wget -c "https://zenodo.org/records/21351703/files/192.zip?download=1" -O data/raw/lse/192.zip

Official MD5 checksum:

    851de347230f9b70686a3c10fc0c0d64

MD5 verification: PASSED

The archive contains 184176 files, including 184146
image-extension entries across multiple representations.

Only original photographic images were extracted.
Landmark-derived representations were excluded.

Initial extraction with unzip failed due to an overlapping
ZIP component warning.

Archive integrity was subsequently verified using:

    7z t data/raw/lse/192.zip

Result: Everything is Ok (exit code 0).

Successful extraction command:

    7z x data/raw/lse/192.zip '192/Original/*' '-xr!.DS_Store' '-xr!._*' -odata/raw/lse/ -aoa

Extraction verification:

- Expected original images: 66942
- Extracted original images: 66942
- Missing images: 0
- Unexpected images: 0
- Incorrect file sizes: 0

Extraction verification: PASSED

ZIP bomb detection was not disabled.
The exact cause of the original warning remains unknown.

## 3. Dataset Structure

    192/Original/
    ├── Train/
    │   ├── A/
    │   ├── B/
    │   └── ...
    ├── Validation/
    └── Evaluation/

Class labels must be obtained from directory names.

Example filename:

    Train/A/A10.MOV-img-104.jpg

The filename appears to contain a recording identifier
and a frame index.

Recording identifiers are not necessarily signer identifiers.

## 4. Static Classes

A, B, C, CH, D, E, F, G, H, I, K, L,
M, N, O, P, Q, R, S, T, U, W, X

All 23 classes are retained for static fingerspelling
classification, consistent with the associated recognition
system.

CH is treated as an independent class.

## 5. Verified Partition and Class Distribution

| Class | Train | Validation | Evaluation | Total |
|-------|------:|-----------:|-----------:|------:|
| A | 1955 | 248 | 86 | 2289 |
| B | 1827 | 280 | 90 | 2197 |
| C | 2950 | 167 | 48 | 3165 |
| CH | 1425 | 230 | 97 | 1752 |
| D | 3230 | 172 | 110 | 3512 |
| E | 2089 | 236 | 100 | 2425 |
| F | 2070 | 361 | 112 | 2543 |
| G | 2000 | 248 | 102 | 2350 |
| H | 1813 | 254 | 95 | 2162 |
| I | 3669 | 321 | 120 | 4110 |
| K | 2306 | 315 | 144 | 2765 |
| L | 3361 | 249 | 115 | 3725 |
| M | 1581 | 272 | 56 | 1909 |
| N | 1899 | 325 | 87 | 2311 |
| O | 1877 | 309 | 130 | 2316 |
| P | 2184 | 370 | 86 | 2640 |
| Q | 2241 | 351 | 98 | 2690 |
| R | 5884 | 490 | 88 | 6462 |
| S | 2388 | 323 | 122 | 2833 |
| T | 2297 | 328 | 97 | 2722 |
| U | 3977 | 253 | 113 | 4343 |
| W | 2521 | 280 | 97 | 2898 |
| X | 2423 | 272 | 128 | 2823 |
| Total | 57967 | 6654 | 2321 | 66942 |

Class imbalance ratio: 3.69

All 23 classes are represented in every official partition.

## 6. Image Quality Inspection

A reproducible random sample of 230 training images
was inspected, with 10 images per class and seed 42.

| Property | Result |
|----------|--------|
| Inspected images | 230 |
| 192x192 images | 229 |
| 4288x2408 images | 1 |
| RGB images | 230 |
| Unreadable images | 0 |

Visual observations:

- Diverse indoor and outdoor backgrounds.
- Substantial variation in lighting and contrast.
- Differences in hand positioning, scale and orientation.
- Some blurred or partially cropped hands.
- Background objects and portions of people may be visible.
- Not every image in the 192 archive has 192x192 dimensions.

A complete image quality audit remains pending.

## 7. Recording Metadata

| Partition | Parsed recording IDs | Unidentified images |
|-----------|---------------------:|--------------------:|
| Train | 195 | 938 |
| Validation | 52 | 1060 |
| Evaluation | 69 | 0 |

The recording IDs were obtained by combining the class
directory with the filename prefix preceding "-img-".

A total of 1998 images do not follow this convention.

Examples:

    DSC00934.JPG
    DSC00935.JPG

These filenames may correspond to individual photographs
or another acquisition process. Their origin and grouping
remain unverified.

No explicit signer identifiers have been established.

## 8. Targeted Leakage Investigation

Recording identifier overlap:

| Comparison | Shared IDs |
|------------|-----------:|
| Train / Validation | 0 |
| Train / Evaluation | 23 |
| Validation / Evaluation | 7 |

The overlapping groups were investigated using:

- SHA-256 file-content hashes.
- SHA-256 decoded RGB pixel hashes, including dimensions.
- 64-bit difference hashes (dHash).
- Frame identifier overlap.

| Diagnostic | Train/Evaluation | Validation/Evaluation |
|------------|-----------------:|----------------------:|
| Development images in shared groups | 1874 | 548 |
| Evaluation images in shared groups | 708 | 199 |
| Shared frame identifiers | 647 | 179 |
| Exact file matches | 0 | 0 |
| Exact decoded pixel matches | 0 | 0 |
| dHash distance <= 4 matches | 0 | 0 |

The absence of matches supports the possibility that
recording filenames were reused across collections.

However, this does not prove recording independence,
signer independence or the absence of data leakage.

The dHash threshold is an exploratory screening heuristic,
not a validated duplicate detection threshold.

The investigation only compared groups with matching
recording identifiers. Train/Validation had no such groups
and therefore no image fingerprints were compared between
those partitions in this diagnostic.

A complete cross-partition duplicate audit remains pending.

## 9. Proposed Evaluation Protocol

Preserve the complete official Evaluation partition.

As a conservative provisional policy, exclude development
images whose apparent recording identifiers also occur in
the Evaluation partition.

Expected counts before the complete duplicate audit:

| Partition | Original | Excluded | Retained |
|-----------|---------:|---------:|---------:|
| Train | 57967 | 1874 | 56093 |
| Validation | 6654 | 548 | 6106 |
| Evaluation | 2321 | 0 | 2321 |
| Total | 66942 | 2422 | 64520 |

This policy remains provisional until class coverage and
the complete duplicate audit have been checked.

Exclusions will be implemented through dataset manifests.
Raw images must not be deleted or modified.

Do not claim signer-independent evaluation.

## 10. Recording Redundancy

Largest parsed training recording groups:

| Class | Recording | Frames |
|-------|-----------|-------:|
| U | v1.mp4 | 3977 |
| I | i1.mp4 | 3669 |
| R | r1.mp4 | 3592 |
| L | l1.mp4 | 3361 |
| D | d1.mp4 | 3230 |
| C | c1.mp4 | 2450 |
| R | r4.mp4 | 2292 |

Classes U, I, L and D each originate from a single
parsed training recording identifier.

Image count must not be interpreted as the number of
independent observations.

Low-resource subsets should prioritize distinct recordings
where possible and temporally separated frame indices when
only one recording is available.

## 11. Proposed Preprocessing

- Preserve RGB channels.
- Preserve image aspect ratios.
- Resize the longest side to 128 pixels.
- Pad images to 128 x 128.
- Apply consistent ImageNet normalization.
- Preserve original backgrounds.
- Avoid horizontal flipping and large rotations.
- Consider conservative photometric augmentation.

## 12. Relevance to Research

Strengths:

- Diverse acquisition environments.
- Challenging illumination and background variation.
- 23 static sign classes.
- Official evaluation partition with complete class coverage.
- Partially recoverable recording metadata.
- Suitable for studying cross-domain visual robustness.

Limitations:

- Unknown signer identities.
- Ambiguous recording identifiers across partitions.
- High redundancy within some recording groups.
- Unequal class distributions.
- Variable hand framing and image quality.
- Incomplete recording metadata.
- Static fingerspelling does not represent complete sign language.

Research hypothesis:

Diverse acquisition conditions may encourage transferable
visual representations, while temporal redundancy may
reduce the effective diversity of the training dataset.

This hypothesis remains to be experimentally evaluated.

## 13. Status

- [x] Dataset downloaded.
- [x] Official MD5 checksum verified.
- [x] Archive integrity verified with 7-Zip.
- [x] Original images extracted.
- [x] Extraction completeness and file sizes verified.
- [x] Class labels identified.
- [x] Official partitions inspected.
- [x] Preliminary image quality inspected.
- [x] Representative images visually inspected.
- [x] Recording identifiers investigated.
- [x] Targeted leakage diagnostic completed.
- [ ] Complete corruption and duplicate audit.
- [ ] Finalize evaluation protocol.
- [ ] Generate reproducible dataset manifests.
- [ ] Verify class coverage after exclusions.
- [ ] Generate low-resource subsets.
- [ ] Implement dataset loader.
