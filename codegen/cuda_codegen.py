"""CUDA-style code generation for KernelForge IR."""

from ir.kernel_ir import KernelIR


def generate_cuda_kernel(kernel_ir: KernelIR, kernel_name='kernel') -> str:
    """Generate a simple CUDA-style kernel string from KernelIR."""
    arg_names = list({x for op in kernel_ir.ops for x in op.inputs + op.outputs})
    args = ', '.join([f'float* {name}' for name in arg_names])
    body_lines = []

    for op in kernel_ir.ops:
        if op.op_type == 'MATMUL':
            body_lines.append('    // MATMUL placeholder')
            body_lines.append(f'    // {op.outputs[0]} = matmul({op.inputs[0]}, {op.inputs[1]})')
        elif op.op_type == 'ADD':
            body_lines.append('    // ADD placeholder')
            body_lines.append(f'    // {op.outputs[0]} = add({op.inputs[0]}, {op.inputs[1]})')
        elif op.op_type == 'RELU':
            body_lines.append('    // RELU placeholder')
            body_lines.append(f'    // {op.outputs[0]} = relu({op.inputs[0]})')
        elif op.op_type == 'FUSED_LINEAR_RELU':
            x, w, b = op.inputs
            y = op.outputs[0]
            body_lines.append('    int i = blockIdx.x * blockDim.x + threadIdx.x;')
            body_lines.append('    // fused linear + relu per-element placeholder')
            body_lines.append(f'    {y}[i] = max(0.0f, {x}[i] * {w}[i] + {b}[i]);')
        else:
            body_lines.append(f'    // Unsupported op: {op.op_type}')

    body = '\n'.join(body_lines)
    return f"""__global__ void {kernel_name}({args}) {{\n{body}\n}}"""
