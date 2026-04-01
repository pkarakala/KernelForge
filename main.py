from examples.fused_linear_relu import build_program, run_example
from passes.fusion_pass import fuse_linear_relu
from passes.tiling_pass import apply_tiling
from codegen.cuda_codegen import generate_cuda_kernel
from runtime.executor import execute_kernel
from runtime.benchmark import benchmark
from utils.pretty_print import print_ir


def reference_fn(tensors):
    x, w, b = tensors['x'], tensors['w'], tensors['b']
    return np.maximum(0, x @ w + b)


def main():
    ir = build_program()
    print_ir(ir)

    ir_opt = fuse_linear_relu(ir)
    ir_opt = apply_tiling(ir_opt)

    print('\nOptimized IR:')
    print_ir(ir_opt)

    kernel_code = generate_cuda_kernel(ir_opt, kernel_name='fused_linear_relu')
    print('\nGenerated CUDA-style kernel code:')
    print(kernel_code)

    ir, tensors = run_example()
    out = execute_kernel(ir_opt, tensors)
    print('\nExecution result:')
    print(out)

    def ref_fn(tensors):
        return np.maximum(0, tensors['x'] @ tensors['w'] + tensors['b'])

    bench = benchmark(ir_opt, tensors, ref_fn, repeats=20)
    print('\nBenchmark:')
    print(bench)


if __name__ == '__main__':
    import numpy as np
    main()
