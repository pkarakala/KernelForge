"""Optimization pass that fuses common kernels in KernelIR."""

from ir.kernel_ir import KernelIR, KernelOp


def fuse_linear_relu(kernel_ir: KernelIR) -> KernelIR:
    """Fuse MATMUL -> ADD -> RELU sequences into FUSED_LINEAR_RELU."""
    ops = list(kernel_ir.ops)
    i = 0
    fused_ops = []
    fused_any = False

    while i < len(ops):
        if i + 2 < len(ops):
            a, b, c = ops[i], ops[i + 1], ops[i + 2]
            if a.op_type == 'MATMUL' and b.op_type == 'ADD' and c.op_type == 'RELU':
                fused = KernelOp(
                    name='fused_linear_relu',
                    op_type='FUSED_LINEAR_RELU',
                    inputs=[a.inputs[0], a.inputs[1], b.inputs[1]],
                    outputs=c.outputs,
                    shape=c.shape,
                    attributes={**a.attributes, **b.attributes, **c.attributes}
                )
                fused_ops.append(fused)
                i += 3
                fused_any = True
                continue

        fused_ops.append(ops[i])
        i += 1

    if fused_any:
        return KernelIR(ops=fused_ops, inputs=kernel_ir.inputs, outputs=kernel_ir.outputs)
    return kernel_ir
