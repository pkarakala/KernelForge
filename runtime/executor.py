"""NumPy-based runtime executor for KernelForge IR simulation."""

import numpy as np
from ir.kernel_ir import KernelIR


def execute_kernel(kernel_ir: KernelIR, tensors: dict):
    """Execute KernelIR on CPU using NumPy operations."""
    values = tensors.copy()

    for op in kernel_ir.ops:
        if op.op_type == 'MATMUL':
            a = values[op.inputs[0]]
            b = values[op.inputs[1]]
            values[op.outputs[0]] = np.dot(a, b)
        elif op.op_type == 'ADD':
            a = values[op.inputs[0]]
            b = values[op.inputs[1]]
            values[op.outputs[0]] = a + b
        elif op.op_type == 'RELU':
            a = values[op.inputs[0]]
            values[op.outputs[0]] = np.maximum(0, a)
        elif op.op_type == 'FUSED_LINEAR_RELU':
            x = values[op.inputs[0]]
            w = values[op.inputs[1]]
            b = values[op.inputs[2]]
            values[op.outputs[0]] = np.maximum(0, x @ w + b)
        else:
            raise ValueError(f'Unknown op type: {op.op_type}')

    return values
