import time
from runtime.executor import execute_kernel


def benchmark(ir, tensors, reference_fn, repeats=10):
    start = time.perf_counter()
    ref = None
    for _ in range(repeats):
        ref = reference_fn(tensors)
    t_ref = (time.perf_counter() - start) / repeats

    start = time.perf_counter()
    out = None
    for _ in range(repeats):
        state = execute_kernel(ir, tensors)
        out = state[ir.outputs[0]]
    t_gen = (time.perf_counter() - start) / repeats

    speedup = t_ref / t_gen if t_gen > 0 else float('inf')
    return {
        'reference': t_ref,
        'generated': t_gen,
        'speedup': speedup,
        'output': out,
        'reference_output': ref,
    }
