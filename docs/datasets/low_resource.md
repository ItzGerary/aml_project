# Low-resource experimental sampling

## 1. Research motivation

The low-resource experiments investigate whether
knowledge transferred from another sign-language dataset
improves recognition when labeled target training data
is scarce.

Full-data experiments remain part of the research
protocol. Low-resource sampling does not permanently
remove images from the training inventory.

## 2. Input inventory

The sampling procedure uses the frozen experimental
partitions containing 458,339 images.

Only the 338,397 training images are eligible
for low-resource sampling.

Validation and test inventories remain unchanged.

Parent partition SHA-256:

093e4c4ff65443ac188e697b3026a69f5e1642cc02b55fc5bb52cd626ab4f0ea

## 3. Experimental budgets

| Dataset | Classes | Full train | 5-shot | 20-shot |
|---------|--------:|-----------:|-------:|--------:|
| LSM     | 21      | 209034     | 105    | 420     |
| ArSL    | 32      | 33941      | 160    | 640     |
| ASL     | 24      | 39329      | 120    | 480     |
| LSE     | 23      | 56093      | 115    | 460     |
| Total   | 100     | 338397     | 500    | 2000    |

Sampling seeds: 42, 123, 2026.

The experiment inventory contains 24 individual
low-resource subsets.

## 4. Nested sampling

For each dataset, class and sampling seed, an ordered
selection of 20 distinct training images is generated.

The first five observations define the five-shot subset.

The complete ranked selection defines the twenty-shot
subset.

The same target subsets must be reused across competing
learning methods.

Independent deterministic random-number generators
are derived from each dataset, class and sampling seed.

## 5. Diversity-aware sampling

The algorithm prioritizes distinct sampling units
using randomized round-robin selection.

### LSM

Primary sampling unit: known signer.

Within each signer, observations are interleaved
across available collections.

All classes except N have 15 available training signers.
Class N has 14 available training signers.

### ArSL

Primary sampling unit: strong similarity component.

Distinct components are prioritized before any
component is sampled again.

Original labels and mixed-label components are
retained according to the established cleaning policy.

### ASL

Primary sampling unit: known signer.

All three available training signers are represented
in every class at both budgets.

### LSE

Primary sampling unit: filename-derived recording hint.

Unidentified photographs constitute one separate
sampling pool per class.

Within recording-hint groups, frames are ordered by
frame index, divided into bins, and sampled across
those bins.

This procedure aims to reduce temporal redundancy
but does not guarantee independent observations.

## 6. Achieved sampling diversity

All three sampling seeds achieved the following
mean number of distinct sampling units per class:

| Dataset | 5-shot | 20-shot |
|---------|-------:|--------:|
| LSM     | 5.00   | 14.95   |
| ArSL    | 5.00   | 20.00   |
| ASL     | 3.00   | 3.00    |
| LSE     | 4.04   | 7.87    |

Every subset achieves the maximum available
sampling-unit diversity permitted by its budget.

Sampling units differ between datasets and cannot
be interpreted as equivalent independent signers.

## 7. Generated artifacts

Individual subset naming convention:

data/splits/low_resource_<dataset>_<shots>shot_seed<seed>.csv

Canonical ranked manifest:

data/splits/low_resource_ranked.csv

Canonical manifest columns:

- dataset
- label
- sample_id
- sampling_seed
- sample_rank

The canonical manifest contains 6,000 records.

The 24 individual subset manifests contain 7,500
records in total, including intentional overlap
between nested budgets and potentially between seeds.

No raw images are copied or modified.

## 8. Validation

- All 179 automated tests passed.
- All 24 individual subsets generated.
- All 25 generated CSV files validated.
- Exact class-specific sample budgets satisfied.
- All nested subset constraints satisfied.
- No repeated sample IDs within any subset.
- No validation or test images selected.
- Maximum achievable sampling-unit diversity verified.
- Byte-for-byte reproducibility verified.

Artifact fingerprints are stored in:

docs/datasets/low_resource.sha256

## 9. Methodological limitations

This protocol represents low-resource supervised
training rather than a strict few-shot setting
with no additional labeled development data.

The full labeled validation sets remain available
for model selection.

Diversity-aware sampling is deliberately different
from uniform random image sampling.

ArSL similarity components and LSE recording hints
are not verified signer identities.

LSE classes with limited recording-hint coverage
may contain temporally related observations despite
diversity-aware sampling.

Pairing sampling and model-training seeds means
variability across experimental runs reflects both
sample-selection and optimization randomness.

All competing methods must use identical target
subsets for the corresponding dataset, budget
and sampling seed.
