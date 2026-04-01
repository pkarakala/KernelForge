# KernelForge

## Project Overview

KernelForge is a minimalist prototype of a GPU-style kernel compiler inspired by Triton and modern ML compiler design. It takes a simple tensor computation graph, lowers it to a kernel IR, applies lightweight optimizations, generates CUDA-style kernel code, and executes with a NumPy-based runtime simulation.

This project is intended as a concise engineering reference for building ML systems compiler pipelines, not a high-performance runtime.

## Architecture

Pipeline:

Tensor Expression  → Kernel IR  → Optimization Passes (fusion + tiling)  → CUDA-style Codegen  → Runtime Execution  → Benchmark

ASCII Diagram:

```
[x, w, b] (expr)
   |
   v
KernelIR (MATMUL -> ADD -> RELU)
   |
   v
Fusion pass (FUSED_LINEAR_RELU)
   |
   v
Tiling pass (tile_m=32, tile_n=32)
   |
   v
Codegen (CUDA-style kernel source)
   |
   v
Executor (NumPy simulation)
   |
   v
Benchmark (naive vs generated)
```

## Example Output

Generated CUDA-style kernel code sample:

```c
__global__ void fused_linear_relu(float* b, float* y, float* x, float* w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // fused linear + relu per-element placeholder
    y[i] = max(0.0f, x[i] * w[i] + b[i]);
}
```

Benchmark output sample:

- reference: ~2e-06
- generated: ~2e-06
- speedup: ~1.01

## Repository Structure

- `ir/`
  - Core intermediate representation (IR) types (`KernelOp`, `KernelIR`).
- `passes/`
  - Optimization passes (fusion and tiling).
- `codegen/`
  - CUDA-style code generation module.
- `runtime/`
  - Execution simulation and timing benchmark utilities.
- `examples/`
  - Pre-built example program (`fused_linear_relu`).
- `tests/`
  - Unit tests for IR, pass behavior, codegen and executor.

## Running the Project

```bash
pip install -r requirements.txt
PYTHONPATH=. python main.py
PYTHONPATH=. pytest -q
```

## Future Work

Possible future enhancements:

- Shared memory tiling and cache-aware scheduling
- Warp-level scheduling and cooperative groups
- Vectorization and instruction-level optimization
- Full CUDA compilation with `nvcc` (code + runtime integration)
- Autotuning for tile sizes and launch parameters

