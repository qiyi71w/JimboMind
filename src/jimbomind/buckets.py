"""Seed buckets v1: which seeds training may use and which are reserved for panels and held-out batches.

A seed belongs to the reserved bucket when the first byte of the SHA-256 of its UTF-8 bytes is below 0x10 (about 1/16
of all seeds); every other seed belongs to the training bucket. The rule is fixed: a change is a new bucket version.
"""
import hashlib

BUCKET_VERSION = "buckets-v1"
RESERVED_BELOW = 0x10
RESERVED = "reserved"
TRAIN = "train"


def first_byte(seed: str) -> int:
    """The first byte of SHA-256(seed as UTF-8)."""
    return hashlib.sha256(seed.encode("utf-8")).digest()[0]


def is_reserved(seed: str) -> bool:
    return first_byte(seed) < RESERVED_BELOW


def bucket(seed: str) -> str:
    """RESERVED or TRAIN."""
    return RESERVED if is_reserved(seed) else TRAIN
