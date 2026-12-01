"""Shared image transformations for sign-language recognition."""

from PIL import Image, ImageOps

from torchvision import transforms as T


IMAGE_SIZE = 128

IMAGENET_MEAN = (0.485, 0.456, 0.406)

IMAGENET_STD = (0.229, 0.224, 0.225)

PADDING_RGB = tuple(
    round(value * 255)
    for value in IMAGENET_MEAN
)

VALID_SPLITS = (
    "train",
    "validation",
    "test",
)


def convert_rgb(image):
    """Convert input images to three-channel RGB."""

    return image.convert("RGB")


class ResizeLongestSide:
    """Resize the longest side while preserving aspect ratio."""

    def __init__(self, size=IMAGE_SIZE):

        if (
            isinstance(size, bool)
            or not isinstance(size, int)
            or size <= 0
        ):
            raise ValueError("Invalid image size.")

        self.size = size

    def __call__(self, image):

        width, height = image.size

        scale = self.size / max(width, height)

        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))

        return image.resize(
            (new_width, new_height),
            resample=Image.Resampling.BILINEAR,
        )


class PadToSquare:
    """Center-pad an RGB image to a fixed square resolution."""

    def __init__(
        self,
        size=IMAGE_SIZE,
        fill=PADDING_RGB,
    ):

        if (
            isinstance(size, bool)
            or not isinstance(size, int)
            or size <= 0
        ):
            raise ValueError("Invalid image size.")

        self.size = size
        self.fill = fill

    def __call__(self, image):

        width, height = image.size

        if width > self.size or height > self.size:
            raise ValueError(
                "Image exceeds target padding dimensions."
            )

        horizontal = self.size - width
        vertical = self.size - height

        left = horizontal // 2
        right = horizontal - left

        top = vertical // 2
        bottom = vertical - top

        return ImageOps.expand(
            image,
            border=(left, top, right, bottom),
            fill=self.fill,
        )


def build_transforms(
    split,
    image_size=IMAGE_SIZE,
    augment=True,
):
    """Build training or deterministic evaluation transforms."""

    if split not in VALID_SPLITS:
        raise ValueError(
            f"Unknown experimental split: {split}"
        )

    operations = [
        convert_rgb,
        ResizeLongestSide(image_size),
    ]

    # Photometric augmentation is restricted to training.
    # Applying it before padding keeps padding values fixed.
    if split == "train" and augment:

        operations.append(
            T.ColorJitter(
                brightness=0.10,
                contrast=0.10,
            )
        )

    operations.extend([
        PadToSquare(image_size),
        T.ToTensor(),
        T.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])

    return T.Compose(operations)
