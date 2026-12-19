> **Historical documentation:** This document records the initial planning or dataset inspection stage. Some proposed steps and status checklists predate the final experiments. See the main README and experiment notebooks for the submission workflow.

# Project Roadmap - 16 Days

## Phase 1 - Infrastructure and Baselines

### Day 1 - Project Setup

- [x] Verify VM hardware and software.
- [x] Initialize local Git repository.
- [x] Create project structure.
- [x] Configure .gitignore.
- [x] Configure Python and CUDA environment.
- [x] Finalize project documentation.
- [x] Connect repository to GitHub.
- [X] Select and download datasets.
- [X] Inspect and document dataset characteristics.

### Day 2 - Dataset Pipeline

- [ ] Implement unified dataset interface.
- [ ] Implement dataset-specific loaders.
- [ ] Implement preprocessing and transformations.
- [ ] Create independent label mappings.
- [ ] Detect duplicates and corrupted images.
- [ ] Generate reproducible train/validation/test splits.
- [ ] Generate low-resource training subsets.
- [ ] Produce dataset statistics and visualizations.

### Day 3 - Training Infrastructure

- [ ] Implement ResNet-18 encoder.
- [ ] Implement classification heads.
- [ ] Implement common training and validation loops.
- [ ] Implement evaluation metrics.
- [ ] Implement checkpoint management.
- [ ] Implement YAML-based configurations.
- [ ] Implement reproducibility utilities.
- [ ] Run pilot experiments and benchmark GPU performance.

### Day 4 - Independent Baselines

- [ ] Train full-data source models.
- [ ] Train low-resource models from scratch.
- [ ] Train ImageNet-initialized low-resource models.
- [ ] Save source encoder checkpoints.
- [ ] Generate baseline comparison tables and learning curves.

## Phase 2 - Understanding Transfer

### Day 5
- [ ] Implement cross-language fine-tuning.
- [ ] Run initial ASL-to-target transfers.

### Day 6
- [ ] Run remaining directional transfer experiments.
- [ ] Extract frozen encoder embeddings.

### Day 7
- [ ] Complete transfer gain matrix.
- [ ] Compute dataset similarity metrics.
- [ ] Compute task-vector similarities.

### Day 8
- [ ] Analyze similarity and transfer gain correlations.
- [ ] Generate embedding visualizations.
- [ ] Investigate positive and negative transfer.

## Phase 3 - Improving Transfer

### Day 9
- [ ] Implement multitask model and balanced task sampling.

### Day 10
- [ ] Train uniform multitask models.
- [ ] Compare against independent baselines.

### Day 11
- [ ] Implement similarity-guided task weighting.
- [ ] Compare uniform and similarity-guided learning.

### Day 12
- [ ] Implement Deep CORAL feature alignment.
- [ ] Train domain-adapted models.

### Day 13
- [ ] Evaluate domain adaptation and robustness.
- [ ] Repeat critical experiments.

## Phase 4 - Final Evaluation

### Day 14
- [ ] Complete repeated experiments.
- [ ] Investigate continual learning if time permits.

### Day 15
- [ ] Consolidate experimental results.
- [ ] Generate final figures and tables.
- [ ] Write the report.

### Day 16
- [ ] Verify reproducibility.
- [ ] Clean and document code.
- [ ] Finalize report and presentation.
- [ ] Rehearse presentation.

## Scope Reduction Strategy

If computational or time constraints arise:

1. Remove optional continual learning experiments.
2. Remove optional transferability metrics and DANN.
3. Reduce additional label budgets.
4. Reduce the number of datasets from four to three.

Preserve independent baselines, cross-language transfer,
dataset similarity analysis, multitask learning and domain
adaptation as the core project components.
