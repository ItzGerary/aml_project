# ASL twenty-shot pilot experiment

## Objective

Validate the complete supervised training infrastructure
before conducting systematic baseline and transfer experiments.

## Experimental configuration

- Dataset: ASL
- Architecture: ResNet-18
- Initialization: ImageNet IMAGENET1K_V1
- Training budget: 20 images per class
- Training images: 480
- Classes: 24
- Training signers: C, D, E
- Validation signer: B
- Validation images: 13898
- Reserved test signer: A
- Training seed: 42
- Sampling seed: 42
- Epochs: 5
- Batch size: 32
- Optimizer: AdamW
- Encoder learning rate: 0.0001
- Classifier learning rate: 0.001
- Scheduler: cosine annealing
- Model selection: validation macro-F1
- Optimizer updates: 75

## Learning history

| Epoch | Train loss | Train F1 | Val loss | Val accuracy | Val F1 |
|------:|-----------:|---------:|---------:|-------------:|-------:|
| 1 | 2.7357 | 0.2600 | 2.4665 | 0.2764 | 0.2388 |
| 2 | 0.8088 | 0.9106 | 1.9317 | 0.4259 | 0.4066 |
| 3 | 0.2633 | 0.9917 | 1.8369 | 0.4496 | 0.4396 |
| 4 | 0.1287 | 1.0000 | 1.8151 | 0.4574 | 0.4501 |
| 5 | 0.0949 | 1.0000 | 1.8038 | 0.4602 | 0.4539 |

## Selected checkpoint

- Best epoch: 5
- Validation loss: 1.8038307098471564
- Validation accuracy: 0.46021010217297453
- Validation macro-precision: 0.5098039089529283
- Validation macro-recall: 0.4569484012872545
- Validation macro-F1: 0.45390106847286454
- Runtime: 51.876 seconds
- Stop reason: maximum epochs

Checkpoint restoration reproduced validation metrics.

## Interpretation

Training performance saturates rapidly, while validation
performance improves more gradually.

The final training-validation macro-F1 gap is approximately
54.61 percentage points.

This demonstrates a substantial generalization challenge
under limited labeled training data and signer separation.

Validation performance continues improving throughout the
pilot, so a clear onset of validation deterioration is
not established.

## Provenance

Git commit:
490640f1bceee804c17a9a3497a84276a85e93c7

Working tree at execution: clean.

Run directory:
outputs/runs/asl_imagenet_20shot_seed42_sampling42_20261201T120251Z_8159094816ad

## Limitations

This is an infrastructure pilot, not a final baseline.

Only one sampling and training seed was evaluated.
Only one validation signer was evaluated.
No scratch-trained comparison was conducted.
No cross-language transfer was performed.

The test partition was not evaluated.
