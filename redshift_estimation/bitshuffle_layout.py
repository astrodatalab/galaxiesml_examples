"""On-disk geometry of one losslessly packed five-band float32 image."""

from math import prod
import struct


IMAGE_SHAPES = ((5, 64, 64), (5, 127, 127))
BLOCK_ELEMENTS = 2048
BLOCK_BYTES = BLOCK_ELEMENTS * 4


def chunk_header(shape):
    return struct.pack(">QI", prod(shape) * 4, BLOCK_BYTES)


def chunk_size_bounds(shape):
    """Framing bytes and worst-case packet bytes, including the unshuffled tail."""
    elements = prod(shape)
    full, remainder = divmod(elements, BLOCK_ELEMENTS)
    tail = remainder % 8
    partial_bytes = (remainder - tail) * 4
    framing = 12 + 4 * (full + bool(partial_bytes)) + 4 * tail
    # LZ4_compressBound(n) = n + n//255 + 16 for each compressed block.
    maximum = framing + full * (BLOCK_BYTES + BLOCK_BYTES // 255 + 16)
    if partial_bytes:
        maximum += partial_bytes + partial_bytes // 255 + 16
    return framing, maximum
