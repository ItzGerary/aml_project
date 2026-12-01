# Shared image preprocessing

## Input representation

All four datasets use a common image representation:

- Three RGB channels.
- Spatial resolution: 128 x 128.
- Tensor dtype: torch.float32.
- Tensor layout: channels, height, width.

## Preprocessing pipeline

1. Convert the original image to RGB.
2. Resize the longest side to 128 pixels using bilinear
   interpolation while preserving the aspect ratio.
3. Apply photometric augmentation during training only.
4. Center-pad the image to 128 x 128.
5. Convert the image to a tensor.
6. Apply ImageNet channel-wise normalization.

Padding RGB values: (124, 116, 104).

ImageNet mean: (0.485, 0.456, 0.406).
ImageNet standard deviation: (0.229, 0.224, 0.225).

## Training augmentation

- Random brightness variation: +/- 10%.
- Random contrast variation: +/- 10%.
- No horizontal or vertical flipping.
- No random rotation.
- No random cropping.

Augmentation is applied before padding.

Training augmentation can be disabled for deterministic
feature extraction.

Validation and test transformations are deterministic.

The same normalization is used for scratch-trained
and pretrained models.

## Validation

- All 11 transformation-specific tests passed.
- All 190 cumulative automated tests passed.
- Eight real training images were visually inspected.
- All four datasets were represented.
- Both typical and elongated images were inspected.
- No additional cropping or visible geometric distortion
  was introduced by preprocessing.

## Methodological limitations

Resizing to 128 pixels can remove fine hand details.

Upscaling low-resolution ArSL images cannot recover
information absent from the original observations.

Padding may introduce dataset-specific aspect-ratio cues.

Original image defects, including blur, occlusion and
cropping, are not corrected by this preprocessing.

The selected transformations are controlled experimental
conditions rather than empirically optimized settings.

Original dataset images remain unchanged.
