from ir.kernel_ir import KernelIR


def print_ir(ir: KernelIR):
    print('KernelIR:')
    for op in ir.ops:
        print(f'  {op.name}: {op.op_type} inputs={op.inputs} outputs={op.outputs} attrs={op.attributes}')
