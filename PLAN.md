# Inference Benchmark Project — Claude Code Context

## Goal
Benchmark Gemma 4 27B (26B A4B MoE) across three inference frameworks on a single RTX 5090 (32GB VRAM).
Produce a detailed technical report comparing performance, memory usage, and behaviour across frameworks.

## Hardware
- GPU: RTX 5090 (32GB VRAM)
- Model: `google/gemma-4-27b-it`
- Precisions to test: BF16 (if fits), INT8, INT4

## Frameworks
1. vLLM — baseline, install first
2. SGLang — second
3. TensorRT-LLM — last (most complex, driver-sensitive)