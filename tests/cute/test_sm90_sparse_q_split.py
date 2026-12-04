"""Regression for the opt-in split-Q path through the public autograd wrapper."""

import math
from unittest.mock import patch

import cutlass
import cutlass.cute as cute
import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask

from flash_attn.cute import sm90_sparse_q_split as split_q
from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch, Sm90BlockSparseBwdPlan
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


@cute.jit
def _gqa_mask(b, h, q, k, seqlen_info, aux):
    return (k // 128 + b + h) % 4 < 3 - q // 128


def _gqa_reference(b, h, q, k):
    return (k // 128 + b + h) % 4 < 3 - q // 128


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gqa_split_q_uses_existing_fp32_accumulation(monkeypatch, dtype):
    torch.manual_seed(2757)
    batch, sq, sk, heads, kv_heads, dim = 2, 383, 511, 4, 2, 128
    options = dict(device="cuda", dtype=dtype, requires_grad=True)
    q = torch.randn(batch, sq, heads, dim, **options)
    k = torch.randn(batch, sk, kv_heads, dim, **options)
    v = torch.randn_like(k, requires_grad=True)
    dout = torch.randn_like(q)
    mask = create_block_mask(_gqa_reference, batch, heads, sq, sk, device="cuda", BLOCK_SIZE=128)
    forward = BlockSparseTensorsTorch(
        mask.kv_num_blocks, mask.kv_indices, mask.full_kv_num_blocks,
        mask.full_kv_indices, block_size=(128, 128),
    )
    backward = BlockSparseTensorsTorch(
        mask.q_num_blocks, mask.q_indices, mask.full_q_num_blocks,
        mask.full_q_indices, block_size=(128, 128),
    )

    def gradients():
        out, _ = flash_attn_func(
            q, k, v, mask_mod=_gqa_mask, block_sparse_tensors=forward,
            block_sparse_tensors_bwd=backward, pack_gqa=False,
        )
        return torch.autograd.grad(out, (q, k, v), dout)

    monkeypatch.delenv("FLASH_ATTENTION_SM90_SPARSE_Q_SPLIT_BUDGET", raising=False)
    baseline = gradients()
    monkeypatch.setenv("FLASH_ATTENTION_SM90_SPARSE_Q_SPLIT_BUDGET", "16")
    with (
        patch.object(split_q, "prepare_split_q", wraps=split_q.prepare_split_q) as prepare,
        patch.object(split_q, "finalize_split_q") as merge,
    ):
        split = gradients()
    prepare.assert_called_once()
    assert prepare.call_args.kwargs["workspace"] is False
    merge.assert_not_called()

    b = torch.arange(batch, device=q.device)[:, None, None, None]
    h = torch.arange(heads, device=q.device)[None, :, None, None]
    qi = torch.arange(sq, device=q.device)[None, None, :, None]
    ki = torch.arange(sk, device=q.device)[None, None, None, :]
    keep = _gqa_reference(b, h, qi, ki)
    qf, kf, vf = [x.detach().float().transpose(1, 2).requires_grad_() for x in (q, k, v)]
    ratio = heads // kv_heads
    scores = qf @ kf.repeat_interleave(ratio, dim=1).transpose(-2, -1) / math.sqrt(dim)
    out = scores.masked_fill(~keep, -torch.inf).softmax(dim=-1) @ vf.repeat_interleave(ratio, dim=1)
    ref = torch.autograd.grad(out, (qf, kf, vf), dout.transpose(1, 2).float())
    for base, got, expected in zip(baseline, split, ref):
        expected = expected.transpose(1, 2)
        for grad in (base, got):
            rel_l2 = (grad.float() - expected).norm() / expected.norm()
            assert rel_l2 < 0.005


@pytest.mark.parametrize("kv_heads", [8, 4], ids=["mha", "gqa"])
@pytest.mark.parametrize(
    "pattern, expected_route", [("concentrated", "split"), ("causal", "sort"), ("regular", "original")]
)
def test_autograd_uses_prepared_sparse_q_route(monkeypatch, kv_heads, pattern, expected_route):
    if torch.cuda.get_device_properties(0).multi_processor_count != 132:
        pytest.skip("Route expectations are calibrated for H100 with 132 SMs")
    torch.manual_seed(2757)
    seq, heads = 4096, 8
    dim = 192 if kv_heads == heads else 128
    options = dict(device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(1, seq, heads, dim, **options)
    k = torch.randn(1, seq, kv_heads, dim, **options)
    v = torch.randn(1, seq, kv_heads, 128, **options)
    dout = torch.randn(1, seq, heads, 128, device=q.device, dtype=q.dtype)

    @cute.jit
    def mask_mod(b, h, q, k, seqlen_info, aux):
        if cutlass.const_expr(pattern == "causal"):
            return k <= q
        elif cutlass.const_expr(pattern == "regular"):
            return (k // 128 - q // 128 + 32) % 32 < 8
        else:
            return k // 128 < 8

    def mask_ref(b, h, q, k):
        if pattern == "causal":
            return k <= q
        if pattern == "regular":
            return (k // 128 - q // 128 + 32) % 32 < 8
        return k // 128 < 8

    mask = create_block_mask(mask_ref, 1, 1, seq, seq, device=q.device, BLOCK_SIZE=128)
    forward = BlockSparseTensorsTorch(
        mask.kv_num_blocks, mask.kv_indices, mask.full_kv_num_blocks,
        mask.full_kv_indices, block_size=(128, 128),
    )
    backward = BlockSparseTensorsTorch(
        mask.q_num_blocks, mask.q_indices, mask.full_q_num_blocks,
        mask.full_q_indices, block_size=(128, 128),
    )

    def gradients(metadata):
        out, _ = flash_attn_func(
            q, k, v, mask_mod=mask_mod, block_sparse_tensors=forward,
            block_sparse_tensors_bwd=metadata, pack_gqa=False,
        )
        return torch.autograd.grad(out, (q, k, v), dout)

    monkeypatch.delenv("FLASH_ATTENTION_SM90_SPARSE_Q_SPLIT_BUDGET", raising=False)
    baseline = gradients(backward)
    plan = Sm90BlockSparseBwdPlan(backward, batch_size=1, num_heads=heads, num_heads_kv=kv_heads)
    assert plan.split_q_budget == (64 if expected_route == "split" else 0)
    needs_merge = expected_route == "split" and kv_heads == heads
    with (
        patch.object(split_q, "prepare_split_q_schedule") as prepare,
        patch.object(split_q, "allocate_split_q_workspace", wraps=split_q.allocate_split_q_workspace) as launch,
        patch.object(split_q, "finalize_split_q", wraps=split_q.finalize_split_q) as merge,
    ):
        actual = gradients(plan)
        repeated = gradients(plan)
    prepare.assert_not_called()
    assert launch.call_count == (0 if expected_route == "original" else 2)
    assert merge.call_count == (2 if needs_merge else 0)
    if needs_merge:
        first, second = [call.args for call in merge.call_args_list]
        assert first[0] is second[0]
        assert first[1].data_ptr() != second[1].data_ptr()
        assert first[2].data_ptr() != second[2].data_ptr()
    for result in (actual, repeated):
        for grad, expected in zip(result, baseline):
            rel_l2 = (grad.float() - expected.float()).norm() / expected.float().norm()
            assert rel_l2 < 0.005
