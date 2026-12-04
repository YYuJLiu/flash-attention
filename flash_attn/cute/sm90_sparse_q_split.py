"""Experimental split-Q planning and FP32 gradient reduction for SM90 KV128."""

import torch
import triton
import triton.language as tl


@triton.jit
def _plan(
    partial_counts, full_counts, schedule, destinations,
    N: tl.constexpr, HEADS: tl.constexpr, TILES: tl.constexpr, CAP: tl.constexpr,
    PARTIAL_STRIDES: tl.constexpr, FULL_STRIDES: tl.constexpr,
    HAS_FULL: tl.constexpr, WRITE_EMPTY: tl.constexpr, RANK_WIDTH: tl.constexpr, JOB_WIDTH: tl.constexpr,
):
    rank = tl.arange(0, RANK_WIDTH)
    batch, head, kv = rank // (HEADS * N), rank // N % HEADS, rank % N
    count = tl.load(
        partial_counts + batch * PARTIAL_STRIDES[0] + head * PARTIAL_STRIDES[1] + kv * PARTIAL_STRIDES[2],
        rank < TILES, 0,
    )
    if HAS_FULL:
        count += tl.load(
            full_counts + batch * FULL_STRIDES[0] + head * FULL_STRIDES[1] + kv * FULL_STRIDES[2],
            rank < TILES, 0,
        )
    effective = tl.minimum(CAP, tl.sum((count >= 2).to(tl.int32), axis=0))
    ranked = tl.sort(count * RANK_WIDTH + (RANK_WIDTH - 1 - rank), descending=True)
    tile = RANK_WIDTH - 1 - ranked % RANK_WIDTH
    if WRITE_EMPTY:
        tl.store(destinations + rank, tl.where(rank < effective, tile, -1), rank < CAP)

    job = tl.arange(0, JOB_WIDTH)
    original = job < TILES
    source = tl.minimum(tl.where(original, job, job - TILES), RANK_WIDTH - 1)
    entry = tl.gather(ranked, source, 0)
    size = entry // RANK_WIDTH
    mid = size // 2
    work = tl.where(original, tl.where(source < effective, mid, size), size - mid)
    work = tl.where(original | ((job < TILES + CAP) & (source < effective)), work, -1)
    ordered = tl.sort(work * JOB_WIDTH + (JOB_WIDTH - 1 - job), descending=True)
    job = JOB_WIDTH - 1 - ordered % JOB_WIDTH
    original = job < TILES
    source = tl.minimum(tl.where(original, job, job - TILES), RANK_WIDTH - 1)
    entry = tl.gather(ranked, source, 0)
    size = entry // RANK_WIDTH
    tile = RANK_WIDTH - 1 - entry % RANK_WIDTH
    mid = size // 2
    begin = tl.where(original, 0, mid)
    end = tl.where(original & (source < effective), mid, size)
    slot = tl.where(source < effective, 2 * source + (~original).to(tl.int32), -1)
    valid = original | ((job < TILES + CAP) & (source < effective))
    if not WRITE_EMPTY:
        valid = valid & (size > 0)
    row = tl.arange(0, JOB_WIDTH)
    in_schedule = row < TILES + CAP
    tl.store(schedule + row * 6, tl.where(valid, tile % N, -1), in_schedule)
    tl.store(schedule + row * 6 + 1, tile // N % HEADS, in_schedule)
    tl.store(schedule + row * 6 + 2, tile // (HEADS * N), in_schedule)
    tl.store(schedule + row * 6 + 3, begin, in_schedule)
    tl.store(schedule + row * 6 + 4, end, in_schedule)
    tl.store(schedule + row * 6 + 5, slot, in_schedule)


@triton.jit
def _merge(
    destinations, pk, pv, dk, dv,
    N: tl.constexpr, S: tl.constexpr,
    DK_ROW: tl.constexpr, DK_HEAD: tl.constexpr, DV_ROW: tl.constexpr, DV_HEAD: tl.constexpr,
    CHUNK: tl.constexpr,
):
    slot = tl.program_id(0)
    tile = tl.load(destinations + slot)
    if tile >= 0:
        n, h = tile % N, tile // N
        chunk = tl.program_id(1)
        offsets = chunk * CHUNK + tl.arange(0, CHUNK)
        if chunk < 128 * 192 // CHUNK:
            p0 = pk + slot * 2 * 128 * 192 + offsets
            total = tl.load(p0) + tl.load(p0 + 128 * 192)
            row, dim = n * 128 + offsets // 192, offsets % 192
            tl.store(dk + row * DK_ROW + h * DK_HEAD + dim, total, row < S)
        else:
            offsets -= 128 * 192
            p0 = pv + slot * 2 * 128 * 128 + offsets
            total = tl.load(p0) + tl.load(p0 + 128 * 128)
            row, dim = n * 128 + offsets // 128, offsets % 128
            tl.store(dv + row * DV_ROW + h * DV_HEAD + dim, total, row < S)


def prepare_split_q(partial_counts, full_counts, budget, *, workspace=True):
    batch_size, heads, nblocks = partial_counts.shape
    tiles = batch_size * heads * nblocks
    capacity = min(budget, tiles)
    device = partial_counts.device
    schedule = torch.empty((tiles + capacity, 6), device=device, dtype=torch.int32)
    destinations = torch.empty((capacity if workspace else 0,), device=device, dtype=torch.int32)
    full_strides = full_counts.stride() if full_counts is not None else (0, 0, 0)
    _plan[(1,)](
        partial_counts, full_counts if full_counts is not None else partial_counts,
        schedule, destinations, nblocks, heads, tiles, capacity,
        partial_counts.stride(), full_strides, full_counts is not None, workspace,
        triton.next_power_of_2(tiles), triton.next_power_of_2(tiles + capacity),
    )
    if not workspace:
        return (schedule,), None
    partial_dk = torch.empty((2 * capacity, 128, 192), device=device, dtype=torch.float32)
    partial_dv = torch.empty((2 * capacity, 128, 128), device=device, dtype=torch.float32)
    return (schedule, partial_dk, partial_dv), destinations


def finalize_split_q(destinations, partial_dk, partial_dv, dk, dv):
    chunk = 512
    nblocks = triton.cdiv(dk.shape[1], 128)
    _merge[(destinations.numel(), 128 * (192 + 128) // chunk)](
        destinations, partial_dk, partial_dv, dk, dv, nblocks, dk.shape[1],
        dk.stride(1), dk.stride(2), dv.stride(1), dv.stride(2), chunk,
    )
