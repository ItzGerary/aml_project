# Shared ResNet-18 architecture

## Architecture

- Standard torchvision ResNet-18.
- Input shape: (B, 3, 128, 128).
- Original ImageNet classification head removed.
- Feature dimension: 512.
- Language-specific linear classification head.
- Raw logits returned for cross-entropy loss.

## Initialization

- Scratch: randomly initialized encoder and classifier.
- ImageNet: IMAGENET1K_V1 pretrained encoder,
  with a newly initialized classifier.

Pretrained weight file: resnet18-f37072fd.pth.

## Supported operations

- Full encoder fine-tuning.
- Frozen encoder training.
- Deterministic feature extraction in evaluation mode.
- Classification head replacement.
- Encoder weight transfer between languages.
- Parameter counting.

Frozen encoders retain fixed parameters and BatchNorm
running statistics.

Optimizers must be reconstructed after classifier
replacement or changes to the trainable parameter set.

## Parameter counts

| Dataset | Encoder | Classifier | Total |
|---------|--------:|-----------:|------:|
| LSM     | 11176512 | 10773 | 11187285 |
| ArSL    | 11176512 | 16416 | 11192928 |
| ASL     | 11176512 | 12312 | 11188824 |
| LSE     | 11176512 | 11799 | 11188311 |

## Validation

- All 15 model-specific tests passed.
- All 231 cumulative automated tests passed.
- Actual ImageNet weights successfully downloaded.
- Real-image GPU forward and backward passes passed.
- Optimizer parameter update verified.
- Encoder freezing verified.
- BatchNorm buffer preservation verified.
- Classifier replacement and device preservation verified.

No experimental model checkpoints were saved.
No validation or test images were used in GPU diagnostics.

## Pretrained weight fingerprint

```text
f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec  resnet18-f37072fd.pth
```
