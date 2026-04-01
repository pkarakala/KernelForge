import numpy as np
from ir.kernel_ir import KernelIR, KernelOp
from passes.fusion_pass import fuse_linear_relu
from codegen.cuda_codegen import generate_cuda_kernel
from runtime.executor import execute_kernel


def test_kernel_ir_creation():
    op = KernelOp('matmul', 'MATMUL', ['x', 'w'], ['r'], (1,), {})
    ir = KernelIR(ops=[op], inputs=['x', 'w'], outputs=['r'])
    assert ir.ops[0].op_type == 'MATMUL'


def test_fusion_pass():
    ops = [
        KernelOp('matmul', 'MATMUL', ['x', 'w'], ['r1'], (1,), {}),
        KernelOp('add', 'ADD', ['r1', 'b'], ['r2'], (1,), {}),
        KernelOp('relu', 'RELU', ['r2'], ['y'], (1,), {}),
    ]
    ir = KernelIR(ops=ops, inputs=['x', 'w', 'b'], outputs=['y'])
    fused = fuse_linear_relu(ir)
    assert len(fused.ops) == 1
    assert fused.ops[0].op_type == 'FUSED_LINEAR_RELU'


def test_codegen_outputs_kernel():
    ops = [KernelOp('fused', 'FUSED_LINEAR_RELU', ['x', 'w', 'b'], ['y'], (1,), {})]
    ir = KernelIR(ops=ops, inputs=['x', 'w', 'b'], outputs=['y'])
    code = generate_cuda_kernel(ir, kernel_name='kernel_test')
    assert '__global__ void kernel_test' in code


def test_executor_simulation():
    ops = [
        KernelOp('fused', 'FUSED_LINEAR_RELU', ['x', 'w', 'b'], ['y'], (1,), {}),
    ]
    ir = KernelIR(ops=ops, inputs=['x', 'w', 'b'], outputs=['y'])
    tensors = {'x': np.array([[1.0, 1.0]]), 'w': np.array([[2.0], [3.0]]), 'b': np.array([1.0])}
    out = execute_kernel(ir, tensors)
    np.testing.assert_allclose(out['y'], np.array([[6.0]]))
