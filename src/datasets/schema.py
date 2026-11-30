"""Shared metadata schema for all sign-language datasets."""

from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import PurePosixPath
from typing import Optional


SCHEMA_VERSION = 1

VALID_DATASETS = frozenset({
    "lsm",
    "arsl",
    "asl",
    "lse",
})

VALID_OFFICIAL_SPLITS = frozenset({
    "train",
    "validation",
    "test",
    "evaluation",
})

VALID_IMAGE_EXTENSIONS = frozenset({
    ".jpg",
    ".jpeg",
    ".png",
})

RAW_MANIFEST_COLUMNS = (
    "sample_id",
    "dataset",
    "relative_path",
    "label",
    "signer_id",
    "recording_id",
    "recording_hint",
    "frame_index",
    "official_split",
    "collection_id",
)


@dataclass(frozen=True, slots=True)
class ImageRecord:
    """Metadata describing one original dataset image.

    Paths are relative to data/raw/.

    Unknown metadata must remain None. Apparent recording
    identifiers must not be interpreted as verified identities.
    """

    dataset: str
    relative_path: str
    label: str

    signer_id: Optional[str] = None
    recording_id: Optional[str] = None
    recording_hint: Optional[str] = None
    frame_index: Optional[int] = None
    official_split: Optional[str] = None
    collection_id: Optional[str] = None

    def __post_init__(self) -> None:

        if self.dataset not in VALID_DATASETS:
            raise ValueError(
                f"Unknown dataset: {self.dataset}"
            )

        if not self.label or not self.label.strip():
            raise ValueError("Class label cannot be empty.")

        if self.label != self.label.strip():
            raise ValueError(
                "Class label cannot contain surrounding whitespace."
            )

        path = PurePosixPath(self.relative_path)

        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in self.relative_path
            or len(path.parts) < 2
            or path.as_posix() != self.relative_path
        ):
            raise ValueError(
                f"Invalid relative image path: {self.relative_path}"
            )

        if path.parts[0] != self.dataset:
            raise ValueError(
                "Image path must begin with the dataset identifier."
            )

        if path.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
            raise ValueError(
                f"Unsupported image extension: {path.suffix}"
            )

        if (
            self.official_split is not None
            and self.official_split not in VALID_OFFICIAL_SPLITS
        ):
            raise ValueError(
                f"Invalid official split: {self.official_split}"
            )

        if self.frame_index is not None:
            if (
                type(self.frame_index) is not int
                or self.frame_index < 0
            ):
                raise ValueError(
                    "Frame index must be a non-negative integer."
                )

        for field_name in (
            "signer_id",
            "recording_id",
            "recording_hint",
            "collection_id",
        ):
            value = getattr(self, field_name)

            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"{field_name} must be a non-empty string "
                        "or None."
                    )

    @property
    def sample_id(self) -> str:
        """Stable identifier derived from the relative image path."""

        return sha256(
            self.relative_path.encode("utf-8")
        ).hexdigest()

    def to_dict(self) -> dict:
        """Convert the record to a manifest-compatible dictionary."""

        values = asdict(self)
        values["sample_id"] = self.sample_id

        return {
            column: values[column]
            for column in RAW_MANIFEST_COLUMNS
        }
