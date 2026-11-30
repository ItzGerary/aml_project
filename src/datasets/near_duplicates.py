"""Exact Hamming-radius search for 64-bit perceptual hashes."""

from collections import defaultdict


BLOCK_WIDTHS = (13, 13, 13, 13, 12)
MAX_RADIUS = 4


def split_hash(value: int) -> tuple[int, ...]:
    """Divide a 64-bit integer into five disjoint blocks."""

    if not isinstance(value, int) or not 0 <= value < 2**64:
        raise ValueError("Expected an unsigned 64-bit integer.")

    blocks = []

    for width in BLOCK_WIDTHS:
        blocks.append(value & ((1 << width) - 1))
        value >>= width

    return tuple(blocks)


class HammingIndex:
    """Multi-index search with exact Hamming-distance verification."""

    def __init__(self, hashes):

        self.hashes = tuple(hashes)

        self.buckets = [
            defaultdict(list)
            for _ in BLOCK_WIDTHS
        ]

        for index, value in enumerate(self.hashes):

            for block_id, block in enumerate(
                split_hash(value)
            ):
                self.buckets[block_id][block].append(index)

    def search(
        self,
        query: int,
        radius: int = 4,
    ) -> list[tuple[int, int]]:
        """Return matching indices and exact Hamming distances."""

        if not 0 <= radius <= MAX_RADIUS:
            raise ValueError("Radius must be between 0 and 4.")

        candidates = set()

        for block_id, block in enumerate(
            split_hash(query)
        ):

            candidates.update(
                self.buckets[block_id].get(block, ())
            )

        matches = []

        for index in candidates:

            distance = (
                query ^ self.hashes[index]
            ).bit_count()

            if distance <= radius:
                matches.append((index, distance))

        return sorted(matches)

    def bucket_sizes(self) -> list[int]:
        """Return bucket sizes for performance diagnostics."""

        return [
            len(indices)
            for table in self.buckets
            for indices in table.values()
        ]
