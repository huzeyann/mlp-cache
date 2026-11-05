import numpy as np
import torch

from mlp_cache.table import AddressIndex, dequantize, pack_addresses, predictor_bytes, quantize, row_bytes


def reference_quantize(matrix):
    """The row-by-row encoding that produced the published tables."""
    payload = bytearray()
    for row in np.asarray(matrix, dtype=np.float32):
        blocks = row.reshape(32, 128)
        scale = np.maximum(np.max(np.abs(blocks), axis=1) / 127.0, np.finfo(np.float16).tiny).astype(np.float16)
        codes = np.clip(np.rint(blocks / scale.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
        payload.extend(codes.tobytes(order="C"))
        payload.extend(scale.tobytes(order="C"))
    return bytes(payload)


def test_quantize_matches_published_encoding():
    matrix = np.random.default_rng(0).normal(size=(5, 4096)).astype(np.float32) * 0.3
    assert quantize(matrix) == reference_quantize(matrix)


def test_quantize_round_trip_error_is_bounded():
    matrix = np.random.default_rng(1).normal(size=(3, 4096)).astype(np.float32)
    decoded = dequantize(np.frombuffer(quantize(matrix), dtype=np.uint8))
    blocks = np.abs(matrix).reshape(3, 32, 128).max(axis=2) / 127.0
    assert decoded.shape == matrix.shape
    assert (np.abs(decoded - matrix).reshape(3, 32, 128).max(axis=2) <= blocks * 1.01).all()


def test_sizes_match_the_paper():
    assert row_bytes() == 4160
    assert predictor_bytes(4) == 20_800


def brute_force(prefixes, address):
    for index, (hi, lo, depth) in enumerate(prefixes):
        value = (int(hi) << 64) | int(lo)
        if (address >> (128 - depth)) == (value >> (128 - depth)):
            return index
    return -1


def test_address_index_matches_brute_force():
    rng = np.random.default_rng(2)
    full = [int.from_bytes(rng.bytes(16), "big") for _ in range(200)]
    prefixes = []
    for value in full:
        depth = int(rng.integers(24, 129))
        masked = value >> (128 - depth) << (128 - depth)
        prefixes.append((masked >> 64, masked & ((1 << 64) - 1), depth))
    prefixes.sort()
    # Keep only non-overlapping regions.
    kept = []
    for item in prefixes:
        value = (item[0] << 64) | item[1]
        if not kept or brute_force(kept, value) < 0:
            kept.append(item)
    hi = np.array([item[0] for item in kept], dtype=np.uint64)
    lo = np.array([item[1] for item in kept], dtype=np.uint64)
    depth = np.array([item[2] for item in kept])
    index = AddressIndex(hi, lo, depth)
    queries = full + [int.from_bytes(rng.bytes(16), "big") for _ in range(200)]
    to_signed = lambda word: word - (1 << 64) if word >= (1 << 63) else word
    query_hi = torch.tensor([to_signed(value >> 64) for value in queries], dtype=torch.int64)
    query_lo = torch.tensor([to_signed(value & ((1 << 64) - 1)) for value in queries], dtype=torch.int64)
    found = index.lookup(query_hi, query_lo).tolist()
    assert found == [brute_force(kept, value) for value in queries]


def test_pack_addresses_puts_modality_first():
    scores = torch.full((1, 127), -1.0)
    scores[0, 0] = 1.0
    scores[0, 126] = 1.0
    hi, lo = pack_addresses(scores, torch.tensor([1]))
    assert int(hi) & ((1 << 64) - 1) == (1 << 63) | (1 << 62)
    assert int(lo) & ((1 << 64) - 1) == 1
