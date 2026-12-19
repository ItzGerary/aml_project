> **Historical documentation:** This document records the initial planning or dataset inspection stage. Some proposed steps and status checklists predate the final experiments. See the main README and experiment notebooks for the submission workflow.

# Arabic Sign Language Dataset (ArSL)

## 1. Dataset Information

- Name: Arabic Alphabets Sign Language Dataset (ArASL2018)
- Authors: Ghazanfar Latif et al.
- Dataset publication year: 2018
- Source: https://data.mendeley.com/datasets/y7pckrw6z2/1
- DOI: 10.17632/y7pckrw6z2.1
- License: CC BY 4.0
- Modality: Static grayscale images
- Number of classes: 32
- Reported participants: Approximately 40
- Total images: 54049

Research publication:
https://pmc.ncbi.nlm.nih.gov/articles/PMC6661066/

## 2. Acquisition

Downloaded files:

    data/raw/arsl/ArASL_Database_54K_Final.zip
    data/raw/arsl/ArSL_Data_Labels.csv
    data/raw/arsl/Signs_32_New.png

Archive integrity verification: PASSED

    unzip -tq data/raw/arsl/ArASL_Database_54K_Final.zip

Extraction command:

    unzip -q data/raw/arsl/ArASL_Database_54K_Final.zip -d data/raw/arsl/

## 3. Dataset Structure

    ArASL_Database_54K_Final/
    ├── ain/
    ├── al/
    ├── aleff/
    ├── bb/
    ├── ...
    └── zay/

Images are organized into class-specific directories.
Both uppercase and lowercase JPEG extensions are present.

No predefined train, validation or test partitions were found.

## 4. Verified Class Distribution

| Class | Images |
|-------|-------:|
| ain | 2114 |
| al | 1343 |
| aleff | 1672 |
| bb | 1791 |
| dal | 1634 |
| dha | 1723 |
| dhad | 1670 |
| fa | 1955 |
| gaaf | 1705 |
| ghain | 1977 |
| ha | 1592 |
| haa | 1526 |
| jeem | 1552 |
| kaaf | 1774 |
| khaa | 1607 |
| la | 1746 |
| laam | 1832 |
| meem | 1765 |
| nun | 1819 |
| ra | 1659 |
| saad | 1895 |
| seen | 1638 |
| sheen | 1507 |
| ta | 1816 |
| taa | 1838 |
| thaa | 1766 |
| thal | 1582 |
| toot | 1791 |
| waw | 1371 |
| ya | 1722 |
| yaa | 1293 |
| zay | 1374 |
| Total | 54049 |

Class distribution statistics:

- Minimum images per class: 1293
- Maximum images per class: 2114
- Mean images per class: 1689.03
- Imbalance ratio: 1.63

The dataset has a relatively balanced class distribution.

## 5. Metadata and Label Verification

CSV columns:

    #, File_Name, Class

Verified results:

- CSV rows: 54049
- Missing CSV values: 0
- CSV entries missing on disk: 0
- Disk entries missing in CSV: 0
- Duplicate CSV image/class entries: 0

The CSV labels agree with the directory-based labels.

Example filename:

    AIN (1000).JPG

No explicit signer identifiers were found in the inspected
filenames or CSV metadata.

The absence of duplicate CSV entries does not establish
the absence of duplicate image content.

## 6. Image Quality Inspection

A reproducible random sample of 320 images was inspected,
with 10 images per class and random seed 42.

| Property | Result |
|----------|--------|
| Inspected images | 320 |
| 64x64 images | 315 |
| 256x256 images | 5 |
| Grayscale images (PIL mode L) | 320 |
| Unreadable images | 0 |

A visual grid containing one image per class was generated.

Observations:

- Predominantly low-resolution grayscale images.
- Variable hand scale and positioning.
- Both light and dark backgrounds.
- Observable illumination and contrast differences.
- Fine-grained visual similarities between some classes.
- Lower spatial detail than the LSM dataset.

A complete corruption and duplicate audit remains pending.

## 7. Proposed Splitting Strategy

No explicit signer identifiers have been identified.

Before generating partitions:

- Investigate exact duplicate images.
- Investigate near-duplicate images.
- Examine consecutive image identifiers and visual similarity.
- Investigate whether reliable recording groups can be recovered.
- Keep duplicate groups within the same partition.

If signer or recording information cannot be reliably recovered,
use stratified, duplicate-aware train/validation/test partitions.

Do not claim signer-independent evaluation without verified
signer identities.

Exact split proportions and grouping criteria will be defined
during implementation of the common dataset pipeline.

## 8. Proposed Preprocessing

- Resize images to 128 x 128.
- Convert grayscale images to three channels.
- Apply consistent ImageNet normalization.
- Avoid horizontal flipping by default.
- Avoid large rotations.
- Consider conservative photometric augmentation.
- Preserve original backgrounds.

Upsampling does not recover missing spatial information.
Replicating grayscale channels does not recover color information.

Raw images must remain unchanged.

## 9. Relevance to Research

Strengths:

- Large number of labeled images.
- 32 distinct sign classes.
- Relatively balanced class distribution.
- Complete consistency between CSV and directory labels.
- Different image modality and resolution from LSM.
- Suitable for investigating cross-domain transfer.

Limitations:

- No explicit signer identifiers identified.
- No predefined evaluation partitions found.
- Predominantly low-resolution images.
- Potential exact and near-duplicate image content.
- Possible collection-specific background and lighting biases.
- Static fingerspelling does not represent complete sign language.

Research hypothesis:

Grayscale hand images may encourage the encoder to rely on
geometric and intensity-based representations rather than
color information. However, limited spatial resolution may
reduce the richness of transferable visual features.

These hypotheses remain to be experimentally evaluated.

## 10. Status

- [x] Dataset downloaded.
- [x] ZIP archive integrity verified.
- [x] Dataset extracted.
- [x] Image counts verified.
- [x] Class labels identified.
- [x] CSV and directory label consistency verified.
- [x] Preliminary signer metadata inspected.
- [x] Preliminary image quality inspected.
- [x] Representative images visually inspected.
- [ ] Complete corruption and duplicate audit.
- [ ] Investigate recording group information.
- [ ] Generate reproducible dataset manifests.
- [ ] Generate training, validation and test partitions.
- [ ] Generate low-resource subsets.
- [ ] Implement dataset loader.
