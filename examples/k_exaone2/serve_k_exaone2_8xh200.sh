#!/bin/bash
# K-EXAONE-2.0-750B-A37B-FP8 optimized serving recipe for 8x H200 (single node).
#
# Measured on this branch (steady-state, 384 prompts, concurrency 64, vs
# `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'` defaults):
#   10k-in/1k-out: 1297 -> 1403 tok/s (+8.1%)
#   5k-in/2k-out:  2099 -> 2200 tok/s (+4.8%)
#
# Every non-default below is load-bearing:
# - num_speculative_tokens=2: MTP sweet spot (accept len 1.5 -> 1.9; k=3 regresses).
# - max-num-batched-tokens 12288: fits a 10k prompt in one prefill chunk
#   (16384 adds nothing, measured).
# - moe_backend=deep_gemm + VLLM_USE_DEEP_GEMM_E8M0=0: prefill chunks
#   (>=4096 tokens) use DeepGemm grouped GEMM (~2x vs Triton at this shape);
#   decode batches keep the tuned Triton configs. E8M0=0 is required so both
#   kernels share fp32-scale weights; without it decode also runs DeepGemm
#   and regresses.
#
# Requirements:
# - The tuned MoE config auto-applies on H200 only
#   (fused_moe/configs/E=256,N=256,device_name=NVIDIA_H200,...json).
#   On other GPUs, re-tune first:
#     python benchmarks/kernels/benchmark_moe.py \
#       --model $MODEL --tp-size 8 --dtype fp8_w8a8 --tune \
#       --batch-size 128 192 256 320 1024 2048 4096 8192
# - Host: python3.12-dev + ninja on PATH (Triton/FlashInfer JIT), flashinfer
#   with sampling module, NVSwitch multicast (for symm-mem multimem allreduce).
#
# Benchmarking note: use >= 384 prompts; 128-prompt runs are 40-50%
# ramp/drain and dilute steady-state gains ~2x. Interleave A/B runs
# (machine throughput drifts after large page-cache changes).

MODEL=${MODEL:-LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8}

VLLM_USE_DEEP_GEMM_E8M0=0 exec vllm serve "$MODEL" \
  --tensor-parallel-size 8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --max-num-batched-tokens 12288 \
  --kernel-config '{"moe_backend":"deep_gemm"}' \
  "$@"
