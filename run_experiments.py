import torch
from tqdm import tqdm
import os

from .fast import build_balltree_fast
from .faster import build_balltree_faster
from .reference import build_balltree_ref
from .lbvh import build_balltree_lbvh
from .lbvh_faster import build_balltree_ultra
from .correctness import check_correct
from .bench import benchmark
from .plot import (
    plot_scaling,
    plot_batches,
    plot_dimensions,
    plot_comparison,
    plot_balltree_comparison,
)


IMPLEMENTATIONS = {
    "cpu / cython": {
        "fn": build_balltree_ref,
        "device": "cpu",
        "is_reference": True,
    },
    "gpu / triton": {
        "fn": build_balltree_fast,
        "device": "cuda",
        "is_reference": False,
    },
    "gpu / triton++": {
        "fn": build_balltree_faster,
        "device": "cuda",
        "is_reference": False,
    },
    # "gpu / lbvh": {
    #     "fn": build_balltree_lbvh,
    #     "device": "cuda",
    #     "is_reference": True,
    # },
    # "gpu / lbvh, faster": {
    #     "fn": build_balltree_ultra,
    #     "device": "cuda",
    #     "is_reference": False,
    # },
}


def run_scaling_benchmark(impls, sizes, dim, device, n_warmup=10, n_runs=50):
    results = []
    ref_impl = next((k for k, v in impls.items() if v.get("is_reference")), None)

    configs = [(n, name) for n in sizes for name in impls.keys()]

    for n, impl_name in tqdm(configs, desc="scaling", leave=False):
        impl = impls[impl_name]
        torch.manual_seed(1 + n + dim)

        data_gpu = torch.randn(n, dim, dtype=torch.float64, device=device)
        batch_idx_gpu = torch.zeros(n, dtype=torch.long, device=device)
        data_cpu = data_gpu.cpu()
        batch_idx_cpu = batch_idx_gpu.cpu()

        if impl["device"] == "cpu":
            res = benchmark(
                impl["fn"],
                data_cpu,
                batch_idx_cpu,
                n_warmup=n_warmup,
                n_runs=n_runs,
                device=torch.device("cpu"),
            )
        else:
            res = benchmark(
                impl["fn"],
                data_gpu,
                batch_idx_gpu,
                n_warmup=n_warmup,
                n_runs=n_runs,
                device=device,
            )

        results.append({"n": n, "impl": impl_name, "dim": dim, "n_batch": 1, **res})

        ref_time = next(
            (r["mean_ms"] for r in results if r["n"] == n and r["impl"] == ref_impl),
            None,
        )
        speedup = ref_time / res["mean_ms"] if ref_time else 1.0

        if not impl.get("is_reference"):
            idx_ref, mask_ref = build_balltree_ref(data_cpu, batch_idx_cpu)
            ok, stats = check_correct(
                data_cpu,
                batch_idx_cpu,
                res["idx"].cpu(),
                res["mask"].cpu(),
                idx_ref,
                mask_ref,
            )
            status = "✓" if ok else "✗"
        else:
            idx_ref, mask_ref = res["idx"], res["mask"]
            ok, stats = check_correct(
                data_cpu, batch_idx_cpu, idx_ref, mask_ref, idx_ref, mask_ref
            )
            status = "✓" if ok else "✗"

        print(
            f"{n:>8} {impl_name:>16} {res['mean_ms']:>10.2f}ms {speedup:>9.2f}x {status:>8} {stats:>28}"
        )

    return results


def run_batch_benchmark(impls, n, batch_counts, dim, device, n_warmup=10, n_runs=50):
    results = []
    ref_impl = next((k for k, v in impls.items() if v.get("is_reference")), None)

    configs = [(b, name) for b in batch_counts for name in impls.keys()]

    for n_batch, impl_name in tqdm(configs, desc="batches", leave=False):
        impl = impls[impl_name]
        torch.manual_seed(1 + n_batch + dim)

        data_gpu = torch.randn(n, dim, dtype=torch.float64, device=device)
        batch_idx_gpu = (
            torch.arange(n_batch, device=device)
            .repeat_interleave(n // n_batch)[:n]
            .long()
        )
        data_cpu = data_gpu.cpu()
        batch_idx_cpu = batch_idx_gpu.cpu()

        if impl["device"] == "cpu":
            res = benchmark(
                impl["fn"],
                data_cpu,
                batch_idx_cpu,
                n_warmup=n_warmup,
                n_runs=n_runs,
                device=torch.device("cpu"),
            )
        else:
            res = benchmark(
                impl["fn"],
                data_gpu,
                batch_idx_gpu,
                n_warmup=n_warmup,
                n_runs=n_runs,
                device=device,
            )

        results.append(
            {"n": n, "impl": impl_name, "dim": dim, "n_batch": n_batch, **res}
        )

        ref_time = next(
            (
                r["mean_ms"]
                for r in results
                if r["n_batch"] == n_batch and r["impl"] == ref_impl
            ),
            None,
        )
        speedup = ref_time / res["mean_ms"] if ref_time else 1.0

        if not impl.get("is_reference"):
            idx_ref, mask_ref = build_balltree_ref(data_cpu, batch_idx_cpu)
            ok, stats = check_correct(
                data_cpu,
                batch_idx_cpu,
                res["idx"].cpu(),
                res["mask"].cpu(),
                idx_ref,
                mask_ref,
            )
            status = "✓" if ok else "✗"
        else:
            idx_ref, mask_ref = res["idx"], res["mask"]
            ok, stats = check_correct(
                data_cpu, batch_idx_cpu, idx_ref, mask_ref, idx_ref, mask_ref
            )
            status = "✓" if ok else "✗"

        print(
            f"{n_batch:>8} {impl_name:>16} {res['mean_ms']:>10.2f}ms {speedup:>9.2f}x {status:>8} {stats:>28}"
        )

    return results


def run_dim_benchmark(impls, n, dims, device, n_warmup=10, n_runs=50):
    results = []
    ref_impl = next((k for k, v in impls.items() if v.get("is_reference")), None)

    configs = [(d, name) for d in dims for name in impls.keys()]

    for dim, impl_name in tqdm(configs, desc="dims", leave=False):
        impl = impls[impl_name]
        torch.manual_seed(1 + n + dim)

        data_gpu = torch.randn(n, dim, dtype=torch.float64, device=device)
        batch_idx_gpu = torch.zeros(n, dtype=torch.long, device=device)
        data_cpu = data_gpu.cpu()
        batch_idx_cpu = batch_idx_gpu.cpu()

        if impl["device"] == "cpu":
            res = benchmark(
                impl["fn"],
                data_cpu,
                batch_idx_cpu,
                n_warmup=n_warmup,
                n_runs=n_runs,
                device=torch.device("cpu"),
            )
        else:
            res = benchmark(
                impl["fn"],
                data_gpu,
                batch_idx_gpu,
                n_warmup=n_warmup,
                n_runs=n_runs,
                device=device,
            )

        results.append({"n": n, "impl": impl_name, "dim": dim, "n_batch": 1, **res})

        ref_time = next(
            (
                r["mean_ms"]
                for r in results
                if r["dim"] == dim and r["impl"] == ref_impl
            ),
            None,
        )
        speedup = ref_time / res["mean_ms"] if ref_time else 1.0

        if not impl.get("is_reference"):
            idx_ref, mask_ref = build_balltree_ref(data_cpu, batch_idx_cpu)
            ok, stats = check_correct(
                data_cpu,
                batch_idx_cpu,
                res["idx"].cpu(),
                res["mask"].cpu(),
                idx_ref,
                mask_ref,
            )
            status = "✓" if ok else "✗"
        else:
            idx_ref, mask_ref = res["idx"], res["mask"]
            ok, stats = check_correct(
                data_cpu, batch_idx_cpu, idx_ref, mask_ref, idx_ref, mask_ref
            )
            status = "✓" if ok else "✗"

        print(
            f"{dim:>8} {impl_name:>16} {res['mean_ms']:>10.2f}ms {speedup:>9.2f}x {status:>8} {stats:>28}"
        )

    return results


def run_experiments(output_dir="results", impls=None):
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}\n")

    if device.type != "cuda":
        print("warning: cuda not available\n")

    if impls is None:
        impls = IMPLEMENTATIONS

    ref_impl = next((k for k in impls.keys() if impls[k].get("is_reference")), None)

    sizes = [256, 1024, 4096, 16384, 65536]
    dims = [2, 3, 4]
    batch_counts = [1, 8, 64]

    print("=" * 100)
    print("scaling benchmark (single batch, dim=3)")
    print("=" * 100)
    print(
        f"{'n':>8} {'impl':>16} {'time':>12} {'speedup':>10} {'status':>8} {'quality':>28}"
    )
    print("-" * 100)

    scaling_results = run_scaling_benchmark(impls, sizes, dim=3, device=device)

    print("\n" + "=" * 100)
    print("batch benchmark (n=16384, dim=3)")
    print("=" * 100)
    print(
        f"{'batches':>8} {'impl':>16} {'time':>12} {'speedup':>10} {'status':>8} {'quality':>28}"
    )
    print("-" * 100)

    batch_results = run_batch_benchmark(
        impls, n=16384, batch_counts=batch_counts, dim=3, device=device
    )

    print("\n" + "=" * 100)
    print("dimension benchmark (n=16384, single batch)")
    print("=" * 100)
    print(
        f"{'dim':>8} {'impl':>16} {'time':>12} {'speedup':>10} {'status':>8} {'quality':>28}"
    )
    print("-" * 100)

    dim_results = run_dim_benchmark(impls, n=16384, dims=dims, device=device)

    print("\n" + "=" * 100)
    print("generating plots")
    print("=" * 100)

    plot_scaling(scaling_results, f"{output_dir}/scaling.png", reference_impl=ref_impl)
    print(f"  {output_dir}/scaling.png")

    plot_batches(batch_results, f"{output_dir}/batches.png", reference_impl=ref_impl)
    print(f"  {output_dir}/batches.png")

    plot_dimensions(
        dim_results, f"{output_dir}/dimensions.png", reference_impl=ref_impl
    )
    print(f"  {output_dir}/dimensions.png")

    plot_comparison(
        scaling_results, f"{output_dir}/comparison.png", reference_impl="cpu / cython"
    )

    vis_data = torch.randn(256, 2, dtype=torch.float64, device=device)
    vis_batch = torch.zeros(256, dtype=torch.long, device=device)
    vis_results = {
        name: impl["fn"](
            vis_data if impl["device"] == "cuda" else vis_data.cpu(),
            vis_batch if impl["device"] == "cuda" else vis_batch.cpu(),
        )
        for name, impl in impls.items()
    }
    plot_balltree_comparison(vis_data, vis_results, f"{output_dir}/balltree_vis.png")

    print("\ndone.")

    return scaling_results, batch_results, dim_results


if __name__ == "__main__":
    run_experiments()
