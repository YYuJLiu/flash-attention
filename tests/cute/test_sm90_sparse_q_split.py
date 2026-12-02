"""Regression for the opt-in split-Q path through the public autograd wrapper."""

import math
from unittest.mock import patch

import cutlass.cute as cute
import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask

from flash_attn.cute import sm90_sparse_q_split as split_q
from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
from flash_attn.cute.interface import flash_attn_func

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="SM90-only split-Q regression",
)


@cute.jit
def _mixed_mask(b, h, q, k, seqlen_info, aux):
    kv = k // 128
    return (kv < 3 - q // 128) & ((kv != 1) | (k % 128 <= q % 128))


@cute.jit
def _singleton_mask(b, h, q, k, seqlen_info, aux):
    return q // 128 == k // 128


def _mixed_reference(b, h, q, k):
    kv = k // 128
    return (kv < 3 - q // 128) & ((kv != 1) | (k % 128 <= q % 128))


def _singleton_reference(b, h, q, k):
    return q // 128 == k // 128


@pytest.mark.parametrize("singleton", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_autograd_split_q_with_empty_and_singleton_lists(monkeypatch, singleton, dtype):
    torch.manual_seed(2757)
    q = torch.randn((1, 383, 1, 192), device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn((1, 511, 1, 192), device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn((1, 511, 1, 128), device="cuda", dtype=dtype, requires_grad=True)
    dout = torch.randn((1, 383, 1, 128), device="cuda", dtype=dtype)
    cute_mask, token_mask = (
        (_singleton_mask, _singleton_reference) if singleton else (_mixed_mask, _mixed_reference)
    )
    block = create_block_mask(token_mask, 1, 1, 383, 511, device="cuda", BLOCK_SIZE=128)
    forward = BlockSparseTensorsTorch(
        block.kv_num_blocks, block.kv_indices, block.full_kv_num_blocks, block.full_kv_indices,
        block_size=(128, 128),
    )
    backward = BlockSparseTensorsTorch(
        block.q_num_blocks, block.q_indices, block.full_q_num_blocks, block.full_q_indices,
        block_size=(128, 128),
    )

    def gradients():
        out, _ = flash_attn_func(
            q, k, v, mask_mod=cute_mask, block_sparse_tensors=forward,
            block_sparse_tensors_bwd=backward,
        )
        return torch.autograd.grad(out, (q, k, v), dout)

    monkeypatch.delenv("FLASH_ATTENTION_SM90_SPARSE_Q_SPLIT_BUDGET", raising=False)
    baseline = gradients()
    monkeypatch.setenv("FLASH_ATTENTION_SM90_SPARSE_Q_SPLIT_BUDGET", "3")
    with patch.object(split_q, "finalize_split_q", wraps=split_q.finalize_split_q) as merge:
        actual = gradients()
    assert merge.call_count == 1
    assert merge.call_args.args[0].tolist() == ([-1, -1, -1] if singleton else [0, 1, -1])

    pos_q = torch.arange(383, device="cuda")[:, None]
    pos_k = torch.arange(511, device="cuda")[None, :]
    keep = token_mask(None, None, pos_q, pos_k)
    qf, kf, vf = [x[0, :, 0].float().detach().requires_grad_() for x in (q, k, v)]
    scores = (qf @ kf.T / math.sqrt(192)).masked_fill(~keep, float("-inf"))
    ref = torch.autograd.grad(scores.softmax(dim=-1) @ vf, (qf, kf, vf), dout[0, :, 0].float())
    for got, base, expected in zip(actual, baseline, ref):
        for grad in (got, base):
            rel_l2 = (grad[0, :, 0].float() - expected).norm() / expected.norm()
            assert rel_l2 < 0.005
    assert actual[1][:, 384:].count_nonzero().item() == 0
    assert actual[2][:, 384:].count_nonzero().item() == 0


def test_split_q_planner_without_full_lists():
    partial_counts = torch.tensor([[[3, 2, 1, 0]]], dtype=torch.int32, device="cuda")
    (schedule, _, _), destinations = split_q.prepare_split_q(partial_counts, None, budget=3)
    assert destinations.tolist() == [0, 1, -1]
    seen = {}
    for n, _, _, begin, end, slot in schedule.tolist():
        if n >= 0:
            seen.setdefault(n, []).append((begin, end, slot))
    assert sorted(seen[0]) == [(0, 1, 0), (1, 3, 1)]
    assert sorted(seen[1]) == [(0, 1, 2), (1, 2, 3)]
    assert seen[2] == [(0, 1, -1)]
    assert seen[3] == [(0, 0, -1)]
