"""Shared ResNet-18 encoder for sign-language recognition."""

from torch import nn

from torchvision.models import (
    resnet18,
    ResNet18_Weights,
)


FEATURE_DIM = 512

VALID_INITIALIZATIONS = (
    "scratch",
    "imagenet",
)


def validate_num_classes(num_classes):

    if (
        type(num_classes) is not int
        or num_classes < 2
    ):
        raise ValueError("Invalid number of classes.")


class SignLanguageModel(nn.Module):
    """ResNet-18 with a reusable encoder and replaceable head."""

    def __init__(
        self,
        num_classes,
        initialization="scratch",
    ):

        super().__init__()

        validate_num_classes(num_classes)

        if initialization not in VALID_INITIALIZATIONS:
            raise ValueError("Unknown initialization.")

        self.initialization = initialization

        if initialization == "imagenet":

            weights = ResNet18_Weights.IMAGENET1K_V1

        else:

            weights = None

        self.encoder = resnet18(weights=weights)

        self.feature_dim = self.encoder.fc.in_features

        if self.feature_dim != FEATURE_DIM:
            raise RuntimeError(
                "Unexpected encoder feature dimension."
            )

        # Remove the original ImageNet classifier.
        self.encoder.fc = nn.Identity()

        # Create a new language-specific classifier.
        self.classifier = nn.Linear(
            self.feature_dim,
            num_classes,
        )

        self._encoder_frozen = False

    @property
    def num_classes(self):

        return self.classifier.out_features

    @property
    def encoder_frozen(self):

        return self._encoder_frozen

    def encode(self, images):
        """Return 512-dimensional image embeddings."""

        return self.encoder(images)

    def forward(self, images):
        """Return language-specific classification logits."""

        features = self.encode(images)

        return self.classifier(features)

    def replace_classifier(self, num_classes):
        """Replace the classifier without modifying the encoder."""

        validate_num_classes(num_classes)

        previous = self.classifier.weight

        self.classifier = nn.Linear(
            self.feature_dim,
            num_classes,
        ).to(
            device=previous.device,
            dtype=previous.dtype,
        )

        self.classifier.train(self.training)

    def freeze_encoder(self):
        """Freeze parameters and BatchNorm running statistics."""

        self.encoder.requires_grad_(False)

        self.encoder.eval()

        self._encoder_frozen = True

    def unfreeze_encoder(self):
        """Restore encoder parameter optimization."""

        self.encoder.requires_grad_(True)

        self._encoder_frozen = False

        self.encoder.train(self.training)

    def train(self, mode=True):
        """Keep a frozen encoder in evaluation mode."""

        super().train(mode)

        if self._encoder_frozen:
            self.encoder.eval()

        return self


def build_model(
    num_classes,
    initialization="scratch",
):
    """Construct the common classification model."""

    return SignLanguageModel(
        num_classes=num_classes,
        initialization=initialization,
    )


def count_parameters(model):
    """Return parameter counts for model diagnostics."""

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }
