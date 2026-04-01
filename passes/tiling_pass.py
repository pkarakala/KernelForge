"""Simple tiling pass that annotates KernelIR operations with tile sizes."""

from ir.kernel_ir import KernelIR


def apply_tiling(kernel_ir: KernelIR, tile_m=32, tile_n=32):
    """Attach tile sizes to each operation to simulate scheduling hints."""
    for op in kernel_ir.ops:
        op.attributes['tile_m'] = tile_m
        op.attributes['tile_n'] = tile_n
    return kernel_ir
