import numpy as np
from ir.kernel_ir import KernelIR, KernelOp


def build_program():
    ops = [
        KernelOp(name='matmul1', op_type='MATMUL', inputs=['x', 'w'], outputs=['r1'], shape=(1,), attributes={}),
        KernelOp(name='add1', op_type='ADD', inputs=['r1', 'b'], outputs=['r2'], shape=(1,), attributes={}),
        KernelOp(name='relu1', op_type='RELU', inputs=['r2'], outputs=['y'], shape=(1,), attributes={}),
    ]
    return KernelIR(ops=ops, inputs=['x', 'w', 'b'], outputs=['y'])


def run_example():
    ir = build_program()
    tensors = {
        'x': np.array([[1.0, -1.0]]),
        'w': np.array([[1.0], [1.0]]),
        'b': np.array([0.5]),
    }
    return ir, tensors
