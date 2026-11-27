# Research Specification

## 1. Research Question

What makes one sign-language dataset useful for transferring
knowledge to another, and how can we exploit this to build more
generalizable sign-recognition models?

## 2. Motivation

Different sign languages contain distinct linguistic systems and
label spaces. Nevertheless, their visual recognition tasks may
require overlapping knowledge about hand geometry, finger
positioning, orientation and articulation.

We investigate whether this shared visual knowledge can improve
recognition performance, particularly in low-resource settings.

## 3. Research Hypotheses

### H1 - Positive Cross-Language Transfer

Pretraining on another sign-language dataset improves target
recognition performance compared with target-only training,
particularly when labeled target data is scarce.

### H2 - Dataset Similarity and Transferability

Greater visual similarity between source and target datasets
is associated with greater knowledge-transfer gains.

### H3 - Multitask Learning

Joint training with a shared encoder and separate classification
heads improves average recognition performance compared with
independent training under comparable label budgets.

### H4 - Similarity-Guided Learning

Selecting or weighting auxiliary tasks according to their
estimated transferability improves target performance compared
with uniform auxiliary task weighting.

### H5 - Domain Adaptation

Feature-space alignment improves target recognition and robustness
to visual domain shifts while preserving task-discriminative
information.

### H6 - Continual Learning (Optional)

Knowledge-preservation mechanisms reduce catastrophic forgetting
when learning new sign-language tasks sequentially.

## 4. Experimental Scope

The main task is static image-based fingerspelling recognition.

The initial plan is to use three to five sign-language datasets,
with four as the preferred target.

The definitive dataset selection will depend on availability,
licensing, image quality, metadata and computational requirements.

Different languages will retain separate classification heads.

Continuous sign-language translation and temporal gesture
recognition are outside the initial project scope.

## 5. Experimental Methodology

### E1 - Independent Training

Train independent ResNet-18 models for each dataset.

Compare:
- Random initialization.
- ImageNet initialization.
- Full-data reference models.

Evaluate under different target-label budgets.

### E2 - Cross-Language Transfer

Train source-language encoders and adapt them to other languages
by replacing their classification heads and fine-tuning.

Construct a directional transfer matrix and measure positive
and negative transfer.

### E3 - Dataset Similarity

Investigate relationships between datasets using:

- Frozen encoder embeddings.
- Maximum Mean Discrepancy (MMD).
- Task-vector cosine similarity.
- PCA or UMAP visualizations.
- Directional transferability estimation, if feasible.

Compare similarity measurements against observed transfer gains.

### E4 - Multitask Learning

Train a shared encoder using multiple sign-language datasets
and independent classification heads.

Compare:
- Independent training.
- Single-source transfer.
- Uniform multitask learning.
- Similarity-guided auxiliary task weighting.

### E5 - Domain Adaptation

Investigate feature-space alignment using Deep CORAL.

Compare otherwise identical multitask training configurations
with and without domain alignment.

Evaluate classification performance and representation robustness.

Domain-adversarial training is an optional alternative.

### E6 - Continual Learning (Optional)

Sequentially introduce new sign-language tasks while retaining
previous classification heads.

Compare naive sequential fine-tuning with knowledge-preservation
methods such as experience replay or Learning without Forgetting.

## 6. Evaluation Metrics

Primary metric:
- Macro F1-score.

Secondary metrics:
- Classification accuracy.
- Per-class precision and recall.
- Confusion matrices.
- Training and inference time.
- Trainable parameter count.

Transfer analysis:
- Absolute transfer gain relative to target-only baselines.
- Spearman rank correlation between similarity and transfer gain.

Domain adaptation:
- Feature distribution discrepancy.
- Domain-classifier accuracy.
- Robustness to controlled visual perturbations.

Continual learning:
- Average task accuracy.
- Forgetting.
- Backward transfer.

## 7. Experimental Controls

- Fixed train, validation and test partitions.
- Signer-independent splitting when metadata permits.
- Duplicate and near-duplicate leakage prevention.
- Identical target-label subsets across comparable methods.
- Common model architecture and preprocessing.
- Consistent initialization for task-vector comparisons.
- Recorded training budgets and source dataset sizes.
- Validation-based model selection.
- Multiple random seeds for critical experiments.
- No use of test data for model or hyperparameter selection.

## 8. Initial Training Configuration

- Backbone: ResNet-18.
- Input resolution: 128 x 128.
- Resize images while preserving aspect ratio, then pad to the target resolution.
- Input channels: 3.
- Embedding dimension: 512.
- Optimizer: AdamW.
- Initial batch size: 64 or 128.
- Initial scratch learning rate: 0.001.
- Initial fine-tuning learning rate: 0.0001.
- Initial weight decay: 0.0001.
- Low-resource budgets: 5 and 20 examples per class.
- Random seeds: 42, 123 and 2026.

These are provisional settings and may be adjusted following
pilot experiments using validation data.

## 9. Limitations

Dataset collection conditions may be confounded with language
differences when only one dataset represents each language.

Dataset similarity does not necessarily imply linguistic
similarity or causal relationships.

Marginal feature alignment may remove useful information when
source and target tasks have different label spaces.

Correlations across a small number of datasets will be treated
as exploratory findings.

Static fingerspelling recognition does not represent the full
complexity of natural sign languages.

## 10. Expected Contributions

1. A systematic analysis of positive and negative cross-language
   knowledge transfer.

2. An investigation of whether visual and task-space similarity
   can predict transferability.

3. An evaluation of similarity-guided learning and domain
   adaptation for improving transferable hand representations.
