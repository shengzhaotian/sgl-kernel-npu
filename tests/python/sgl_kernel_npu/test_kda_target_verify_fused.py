"""Unit test for the fused KDA target-verify kernel.

Validates that ``kda_target_verify_npu(gates_are_preactivated=False)``
produces identical results to the legacy 3-step pipeline:

  1. ``fused_kda_gate_npu``  -> preactivated_a
  2. ``b.float().sigmoid()`` -> preactivated_b
  3. ``kda_target_verify_npu(gates_are_preactivated=True)``

The 3-step pipeline is the golden reference; the fused kernel must match
it for both the softplus gate path (``lower_bound=None``) and the bounded
gate path (``lower_bound`` set).
"""

import time
from typing import Optional

import pytest
# import sgl_kernel_npu  # noqa: F401  registers npu ops
import torch
import torch_npu  # noqa: F401  makes torch.ops.npu available
from sgl_kernel_npu.fla.kda_gate import fused_kda_gate_npu
from sgl_kernel_npu.fla.kda_target_verify import kda_target_verify_npu

device = "npu"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _abs_err(ref, tri):
    return (ref.float() - tri.float()).flatten().abs().max().item()


def _assert_close(name, ref, tri, atol=2e-3, rtol=2e-3):
    err = _abs_err(ref, tri)
    close = torch.allclose(ref.float(), tri.float(), atol=atol, rtol=rtol)
    msg = f"[{name}] abs_err={err:.6e}  allclose(atol={atol}, rtol={rtol})={close}"
    print(msg)
    assert close, msg


def _run_preactivated(
    q, k, v, raw_a, raw_b, A_log, dt_bias,
    initial_state, init_indices, snap_buffer, snap_indices,
    S, lower_bound,
):
    """Legacy 3-step pipeline: gate kernel + sigmoid + verify(preactivated=True)."""
    pre_a = fused_kda_gate_npu(
        raw_a.flatten(-2),
        A_log,
        raw_a.shape[-1],
        gate_bias=dt_bias,
        lower_bound=lower_bound,
    )
    pre_b = raw_b.float().sigmoid()
    return kda_target_verify_npu(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q, k=k, v=v,
        a=pre_a.unsqueeze(0),
        b=pre_b.unsqueeze(0),
        initial_state_source=initial_state,
        initial_state_indices=init_indices,
        intermediate_states_buffer=snap_buffer,
        intermediate_state_indices=snap_indices,
        cache_steps=S,
        gates_are_preactivated=True,
    )


def _run_fused(
    q, k, v, raw_a, raw_b, A_log, dt_bias,
    initial_state, init_indices, snap_buffer, snap_indices,
    S, lower_bound,
):
    """Fused kernel: raw gates passed directly, activation inside the loop."""
    return kda_target_verify_npu(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q, k=k, v=v,
        a=raw_a,
        b=raw_b,
        initial_state_source=initial_state,
        initial_state_indices=init_indices,
        intermediate_states_buffer=snap_buffer,
        intermediate_state_indices=snap_indices,
        cache_steps=S,
        gates_are_preactivated=False,
        lower_bound=lower_bound,
    )


# ---------------------------------------------------------------------------
# Parametrised correctness test
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("B", "S", "H_Q", "H_K", "H_V", "K", "V"),
    [
        # pytest.param(1, 2, 8, 8, 16, 128, 128, id="B1-S2"),
        # pytest.param(4, 2, 8, 8, 16, 128, 128, id="B4-S2"),
        # pytest.param(4, 4, 8, 8, 16, 128, 128, id="B4-S4"),
        # pytest.param(16, 2, 8, 8, 16, 128, 128, id="B16-S2"),
        # pytest.param(16, 8, 8, 8, 16, 128, 128, id="B16-S8"),
        # pytest.param(4, 2, 16, 16, 32, 128, 128, id="B4-S2-H32"),
        # pytest.param(8, 4, 8, 8, 16, 64, 64, id="B8-S4-D64"),
        pytest.param(8, 4, 12, 12, 12, 128, 128, id="B2-S1"),
    ],
)
@pytest.mark.parametrize("lower_bound", [-0.5])
def test_fused_vs_preactivated(B, S, H_Q, H_K, H_V, K, V, lower_bound):
    """Fused kernel (gates_are_preactivated=False) must match the 3-step pipeline."""
    torch.manual_seed(42)
    tokens = B * S
    pool = max(B * 2, 8)

    q = torch.randn(1, tokens, H_Q, K, dtype=torch.bfloat16, device=device)
    k = torch.randn(1, tokens, H_K, K, dtype=torch.bfloat16, device=device)
    v = torch.randn(1, tokens, H_V, V, dtype=torch.bfloat16, device=device)
    raw_a = torch.randn(tokens, H_K, K, dtype=torch.bfloat16, device=device)
    raw_b = torch.randn(tokens, H_V, dtype=torch.bfloat16, device=device)
    A_log = torch.randn(H_K, dtype=torch.float32, device=device) * 0.5
    dt_bias = torch.randn(H_K, K, dtype=torch.float32, device=device) * 0.1

    initial_state = torch.randn(pool, H_V, V, K, dtype=torch.bfloat16, device=device) * 0.1
    init_indices = torch.arange(B, dtype=torch.int32, device=device)
    snap_indices = torch.arange(B, dtype=torch.int32, device=device)

    snap_pre = torch.zeros(pool, S, H_V, V, K, dtype=torch.bfloat16, device=device)
    snap_fused = torch.zeros(pool, S, H_V, V, K, dtype=torch.bfloat16, device=device)

    out_pre = _run_preactivated(
        q, k, v, raw_a, raw_b, A_log, dt_bias,
        initial_state, init_indices, snap_pre, snap_indices,
        S, lower_bound,
    )
    out_fused = _run_fused(
        q, k, v, raw_a, raw_b, A_log, dt_bias,
        initial_state, init_indices, snap_fused, snap_indices,
        S, lower_bound,
    )

    lb_str = f"lb={lower_bound}" if lower_bound is not None else "lb=None"
    print(f"\n{'='*60}")
    print(f"Case B={B} S={S} H_Q={H_Q} H_K={H_K} H_V={H_V} K={K} V={V} {lb_str}")
    print(f"{'='*60}")

    _assert_close(f"out  fused-vs-pre {lb_str}", out_pre, out_fused)
    _assert_close(f"snap fused-vs-pre {lb_str}", snap_pre, snap_fused)

    import torch_npu
    print(f"\n======================== prof begin ====================")
    experimental_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1, l2_cache=False
    )

    with torch_npu.profiler.profile(
            activities=[  # torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU],
            with_stack=False,  # 采集torch 算子的函数调用栈的开关，该参数选填，默认关闭
            record_shapes=False,  # 采集torch 算子的input shape和input type的开关，该参数选填，默认关闭
            profile_memory=False,  # 采集memory相关数据的开关，该参数选填，默认关闭
            schedule=torch_npu.profiler.schedule(wait=1,
                                                 warmup=1,
                                                 active=30,
                                                 repeat=1,
                                                 skip_first=1),
            # warmup默认为0，老版本torch_npu包该参数为必填项
            experimental_config=experimental_config,  # 该参数选填，默认为Level0
            # 产生的profling文件的位置
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler("./prof_dir")
    ) as prof:
        # prof.start()
        for i in range(5):
            out_pre = _run_preactivated(
                q, k, v, raw_a, raw_b, A_log, dt_bias,
                initial_state, init_indices, snap_pre, snap_indices,
                S, lower_bound,
            )
            out_fused = _run_fused(
                q, k, v, raw_a, raw_b, A_log, dt_bias,
                initial_state, init_indices, snap_fused, snap_indices,
                S, lower_bound,
            )
            torch.npu.synchronize()  # 确保 kernel 真正执行完
            prof.step()
    print(f"======================== prof end ====================")


    del q, k, v, raw_a, raw_b, initial_state, snap_pre, snap_fused
    torch.npu.empty_cache()


# # ---------------------------------------------------------------------------
# # Performance micro-benchmark
# # ---------------------------------------------------------------------------
# @pytest.mark.parametrize(
#     ("B", "S", "H_V", "D"),
#     [
#         (64, 2, 16, 128),
#         (64, 8, 16, 128),
#     ],
# )
# def test_benchmark_fused_vs_preactivated(B, S, H_V, D):
#     """Print wall-clock for fused vs 3-step to quantify the speedup."""
#     H_Q = H_K = H_V // 2
#     K_dim = V_dim = D
#     tokens = B * S
#     pool = B * 2
#     iters = 20

#     q = torch.randn(1, tokens, H_Q, K_dim, dtype=torch.bfloat16, device=device)
#     k = torch.randn(1, tokens, H_K, K_dim, dtype=torch.bfloat16, device=device)
#     v = torch.randn(1, tokens, H_V, V_dim, dtype=torch.bfloat16, device=device)
#     raw_a = torch.randn(tokens, H_K, K_dim, dtype=torch.bfloat16, device=device)
#     raw_b = torch.randn(tokens, H_V, dtype=torch.bfloat16, device=device)
#     A_log = torch.randn(H_K, dtype=torch.float32, device=device) * 0.5
#     dt_bias = torch.randn(H_K, K_dim, dtype=torch.float32, device=device) * 0.1
#     initial_state = torch.randn(pool, H_V, V_dim, K_dim, dtype=torch.bfloat16, device=device) * 0.1
#     init_indices = torch.arange(B, dtype=torch.int32, device=device)
#     snap_indices = torch.arange(B, dtype=torch.int32, device=device)

#     def run_preactivated():
#         snap = torch.zeros(pool, S, H_V, V_dim, K_dim, dtype=torch.bfloat16, device=device)
#         return _run_preactivated(
#             q, k, v, raw_a, raw_b, A_log, dt_bias,
#             initial_state, init_indices, snap, snap_indices,
#             S, None,
#         )

#     def run_fused():
#         snap = torch.zeros(pool, S, H_V, V_dim, K_dim, dtype=torch.bfloat16, device=device)
#         return _run_fused(
#             q, k, v, raw_a, raw_b, A_log, dt_bias,
#             initial_state, init_indices, snap, snap_indices,
#             S, None,
#         )

#     o1 = run_preactivated()
#     o2 = run_fused()
#     _assert_close("bench", o1, o2)

#     for fn, label in [(run_preactivated, "3-step"), (run_fused, "fused")]:
#         torch.npu.synchronize()
#         t0 = time.time()
#         for _ in range(iters):
#             fn()
#         torch.npu.synchronize()
#         dt = (time.time() - t0) / iters * 1000
#         print(f"  [{label}] B={B} S={S} H_V={H_V} D={D}: {dt:.3f} ms/iter")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
