import matplotlib.pyplot as plt
import numpy as np
import torch

COLORS = [
    "#d62728",
    "#2ca02c",
    "#1f77b4",
    "#ff7f0e",
    "#9467bd",
    "#8c564b",
    "#e377c2",
]

MARKERS = ["s", "^", "o", "D", "v", "<", ">"]


def setup_style():
    plt.rcParams.update(
        {
            "figure.facecolor": "#e8e8e8",
            "axes.facecolor": "#d4d4d4",
            "axes.edgecolor": "#666666",
            "axes.labelcolor": "#333333",
            "axes.grid": True,
            "grid.color": "#ffffff",
            "grid.linewidth": 0.8,
            "grid.alpha": 0.9,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "text.color": "#333333",
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "legend.framealpha": 0.9,
            "legend.edgecolor": "#999999",
        }
    )


def get_style(impl, impls):
    idx = list(impls).index(impl) if impl in impls else 0
    return COLORS[idx % len(COLORS)], MARKERS[idx % len(MARKERS)]


def plot_scaling(results, output_path, reference_impl=None):
    setup_style()

    impls = sorted(set(r["impl"] for r in results))
    if reference_impl is None:
        reference_impl = impls[0]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.patch.set_facecolor("#e8e8e8")

    ax = axes[0]
    for impl in impls:
        color, marker = get_style(impl, impls)
        ns = [r["n"] for r in results if r["impl"] == impl]
        ts = [r["mean_ms"] for r in results if r["impl"] == impl]
        if ns:
            ax.plot(
                ns, ts, f"{marker}-", color=color, label=impl, linewidth=2, markersize=6
            )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("n points")
    ax.set_ylabel("time (ms)")
    ax.set_title("build time vs size")
    ax.legend(loc="upper left")

    ax = axes[1]
    ref_times = {r["n"]: r["mean_ms"] for r in results if r["impl"] == reference_impl}
    for impl in impls:
        if impl == reference_impl:
            continue
        color, marker = get_style(impl, impls)
        data = [
            (r["n"], ref_times[r["n"]] / r["mean_ms"])
            for r in results
            if r["impl"] == impl and r["n"] in ref_times
        ]
        if data:
            ns, speedups = zip(*data)
            ax.plot(
                ns,
                speedups,
                f"{marker}-",
                color=color,
                label=impl,
                linewidth=2,
                markersize=6,
            )
    ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("n points")
    ax.set_ylabel(f"speedup vs {reference_impl}")
    ax.set_title("speedup")
    ax.legend(loc="upper left")

    ax = axes[2]
    for impl in impls:
        color, marker = get_style(impl, impls)
        ns = np.array([r["n"] for r in results if r["impl"] == impl])
        ts = np.array([r["mean_ms"] for r in results if r["impl"] == impl])
        if len(ns) > 1:
            throughput = ns / ts * 1000
            ax.plot(
                ns,
                throughput,
                f"{marker}-",
                color=color,
                label=impl,
                linewidth=2,
                markersize=6,
            )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("n points")
    ax.set_ylabel("points / second")
    ax.set_title("throughput")
    ax.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor="#e8e8e8", bbox_inches="tight")
    plt.close()


def plot_batches(results, output_path, reference_impl=None):
    setup_style()

    impls = sorted(set(r["impl"] for r in results))
    if reference_impl is None:
        reference_impl = impls[0]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.patch.set_facecolor("#e8e8e8")

    batch_counts = sorted(set(r["n_batch"] for r in results))
    x = np.arange(len(batch_counts))
    width = 0.8 / len(impls)

    ax = axes[0]
    for i, impl in enumerate(impls):
        color, _ = get_style(impl, impls)
        times = [
            next(
                (
                    r["mean_ms"]
                    for r in results
                    if r["impl"] == impl and r["n_batch"] == b
                ),
                0,
            )
            for b in batch_counts
        ]
        ax.bar(
            x + i * width,
            times,
            width,
            label=impl,
            color=color,
            edgecolor="#333333",
            linewidth=0.5,
        )
    ax.set_xticks(x + width * (len(impls) - 1) / 2)
    ax.set_xticklabels(batch_counts)
    ax.set_xlabel("batch count")
    ax.set_ylabel("time (ms)")
    ax.set_title("build time vs batch count")
    ax.legend()

    ax = axes[1]
    ref_times = {
        r["n_batch"]: r["mean_ms"] for r in results if r["impl"] == reference_impl
    }
    non_ref_impls = [impl for impl in impls if impl != reference_impl]
    width = 0.8 / max(len(non_ref_impls), 1)
    for i, impl in enumerate(non_ref_impls):
        color, _ = get_style(impl, impls)
        speedups = [
            ref_times.get(b, 1)
            / next(
                (
                    r["mean_ms"]
                    for r in results
                    if r["impl"] == impl and r["n_batch"] == b
                ),
                1,
            )
            for b in batch_counts
        ]
        ax.bar(
            x + i * width,
            speedups,
            width,
            label=impl,
            color=color,
            edgecolor="#333333",
            linewidth=0.5,
        )
    ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xticks(x + width * (len(non_ref_impls) - 1) / 2)
    ax.set_xticklabels(batch_counts)
    ax.set_xlabel("batch count")
    ax.set_ylabel(f"speedup vs {reference_impl}")
    ax.set_title("speedup vs batch count")
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor="#e8e8e8", bbox_inches="tight")
    plt.close()


def plot_dimensions(results, output_path, reference_impl=None):
    setup_style()

    impls = sorted(set(r["impl"] for r in results))
    if reference_impl is None:
        reference_impl = impls[0]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.patch.set_facecolor("#e8e8e8")

    dims = sorted(set(r["dim"] for r in results))
    x = np.arange(len(dims))
    width = 0.8 / len(impls)

    ax = axes[0]
    for i, impl in enumerate(impls):
        color, _ = get_style(impl, impls)
        times = [
            next(
                (r["mean_ms"] for r in results if r["impl"] == impl and r["dim"] == d),
                0,
            )
            for d in dims
        ]
        ax.bar(
            x + i * width,
            times,
            width,
            label=impl,
            color=color,
            edgecolor="#333333",
            linewidth=0.5,
        )
    ax.set_xticks(x + width * (len(impls) - 1) / 2)
    ax.set_xticklabels([f"{d}D" for d in dims])
    ax.set_xlabel("dimension")
    ax.set_ylabel("time (ms)")
    ax.set_title("build time vs dimension")
    ax.legend()

    ax = axes[1]
    ref_times = {r["dim"]: r["mean_ms"] for r in results if r["impl"] == reference_impl}
    non_ref_impls = [impl for impl in impls if impl != reference_impl]
    width = 0.8 / max(len(non_ref_impls), 1)
    for i, impl in enumerate(non_ref_impls):
        color, _ = get_style(impl, impls)
        speedups = [
            ref_times.get(d, 1)
            / next(
                (r["mean_ms"] for r in results if r["impl"] == impl and r["dim"] == d),
                1,
            )
            for d in dims
        ]
        ax.bar(
            x + i * width,
            speedups,
            width,
            label=impl,
            color=color,
            edgecolor="#333333",
            linewidth=0.5,
        )
    ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xticks(x + width * (len(non_ref_impls) - 1) / 2)
    ax.set_xticklabels([f"{d}D" for d in dims])
    ax.set_xlabel("dimension")
    ax.set_ylabel(f"speedup vs {reference_impl}")
    ax.set_title("speedup vs dimension")
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor="#e8e8e8", bbox_inches="tight")
    plt.close()


def plot_comparison(results, output_path, reference_impl=None):
    setup_style()

    impls = sorted(set(r["impl"] for r in results))
    n_impls = len(impls)
    if reference_impl is None:
        reference_impl = impls[0]

    fig, axes = plt.subplots(1, n_impls + 1, figsize=(4 * (n_impls + 1), 4))
    fig.patch.set_facecolor("#e8e8e8")

    for col, impl in enumerate(impls):
        color, marker = get_style(impl, impls)
        ax = axes[col]
        ns = [r["n"] for r in results if r["impl"] == impl]
        ts = [r["mean_ms"] for r in results if r["impl"] == impl]
        if ns:
            ax.plot(ns, ts, f"{marker}-", color=color, linewidth=2, markersize=6)
            ax.fill_between(ns, ts, alpha=0.3, color=color)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("n points")
        ax.set_ylabel("time (ms)")
        ax.set_title(impl)

    ax = axes[-1]
    ref_times = {r["n"]: r["mean_ms"] for r in results if r["impl"] == reference_impl}
    sizes = sorted(ref_times.keys())
    x = np.arange(len(sizes))
    width = 0.8 / (n_impls - 1) if n_impls > 1 else 0.8
    i = 0
    for impl in impls:
        if impl == reference_impl:
            continue
        color, _ = get_style(impl, impls)
        speedups = [
            ref_times[n]
            / next(
                (r["mean_ms"] for r in results if r["impl"] == impl and r["n"] == n), 1
            )
            for n in sizes
        ]
        ax.bar(
            x + i * width,
            speedups,
            width,
            label=impl,
            color=color,
            edgecolor="#333333",
            linewidth=0.5,
        )
        i += 1
    ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xticks(x + width * (n_impls - 2) / 2)
    ax.set_xticklabels([str(n) for n in sizes], rotation=45, ha="right")
    ax.set_xlabel("n points")
    ax.set_ylabel("speedup")
    ax.set_title(f"vs {reference_impl}")
    ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor="#e8e8e8", bbox_inches="tight")
    plt.close()


def plot_balltree_comparison(data, results_dict, output_path, batch_idx=None):
    setup_style()

    if batch_idx is None:
        batch_idx = torch.zeros(data.shape[0], dtype=torch.long)

    dim = data.shape[1]
    if dim > 3:
        data = data[:, :2]
        dim = 2

    impl_names = list(results_dict.keys())
    n_impls = len(impl_names)

    fig, axes = plt.subplots(1, n_impls, figsize=(5 * n_impls, 5))
    fig.patch.set_facecolor("#e8e8e8")

    if n_impls == 1:
        axes = [axes]

    data_np = data.cpu().numpy() if hasattr(data, "cpu") else data.numpy()

    for col, impl_name in enumerate(impl_names):
        idx, mask = results_dict[impl_name]
        idx = idx.cpu() if hasattr(idx, "cpu") else idx
        mask = mask.cpu() if hasattr(mask, "cpu") else mask

        ax = axes[col]

        n_leaves = mask.shape[0] // 2
        for i in range(n_leaves):
            i0, i1 = idx[i * 2].item(), idx[i * 2 + 1].item()
            m0, m1 = mask[i * 2].item(), mask[i * 2 + 1].item()

            if m0 and m1 and i0 != i1:
                p0 = data_np[i0]
                p1 = data_np[i1]
                ax.plot(
                    [p0[0], p1[0]],
                    [p0[1], p1[1]],
                    "o-",
                    color="#d62728",
                    markersize=15,
                    linewidth=1.5,
                    alpha=0.7,
                    zorder=2,
                )

        ax.set_title(impl_name)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor="#e8e8e8", bbox_inches="tight")
    plt.close()
