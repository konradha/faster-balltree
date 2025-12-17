import torch
import time


def benchmark(fn, data, batch_idx, n_warmup=10, n_runs=50, device=None):
    if device is None:
        device = data.device

    for _ in range(n_warmup):
        fn(data, batch_idx)

    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    for _ in range(n_runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        idx, mask = fn(data, batch_idx)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    return {
        "mean_ms": sum(times) / len(times) * 1000,
        "std_ms": (sum((t - sum(times) / len(times)) ** 2 for t in times) / len(times))
        ** 0.5
        * 1000,
        "min_ms": min(times) * 1000,
        "max_ms": max(times) * 1000,
        "idx": idx,
        "mask": mask,
    }
