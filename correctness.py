import torch
from .faster import build_balltree_faster as build_balltree_fast
from balltree import build_balltree
import pytest


def check_correct(data, batch_idx, idx1, mask1, idx2, mask2):
    n = data.shape[0]
    v1, v2 = idx1[mask1], idx2[mask2]

    size_ok = idx1.shape[0] == idx2.shape[0]
    count_ok = mask1.sum().item() == mask2.sum().item()
    range_ok = (v1 >= 0).all().item() and (v1 < n).all().item()
    coverage_ok = v1.unique().shape[0] == n

    if not (size_ok and count_ok and range_ok and coverage_ok):
        return False, "structural mismatch"

    idx_match = (idx1 == idx2).all().item()
    mask_match = (mask1 == mask2).all().item()

    # if idx_match and mask_match:
    #     return True, "exact match"

    n_leaves = mask1.shape[0] // 2
    leaf_match = 0
    leaf_total = 0
    diam1, diam2 = [], []

    pairs1 = {
        frozenset({idx1[i * 2].item(), idx1[i * 2 + 1].item()})
        for i in range(n_leaves)
        if mask1[i * 2] and mask1[i * 2 + 1]
    }
    pairs2 = {
        frozenset({idx2[i * 2].item(), idx2[i * 2 + 1].item()})
        for i in range(n_leaves)
        if mask2[i * 2] and mask2[i * 2 + 1]
    }
    if pairs1 == pairs2:
        return True, "exact match"

    for i in range(n_leaves):
        i0, i1 = idx1[i * 2], idx1[i * 2 + 1]
        m0, m1 = mask1[i * 2], mask1[i * 2 + 1]
        j0, j1 = idx2[i * 2], idx2[i * 2 + 1]
        n0, n1 = mask2[i * 2], mask2[i * 2 + 1]

        if m0 and m1 and n0 and n1:
            leaf_total += 1
            set1 = {i0.item(), i1.item()}
            set2 = {j0.item(), j1.item()}
            if set1 == set2:
                leaf_match += 1
            diam1.append((data[i0] - data[i1]).norm().item())
            diam2.append((data[j0] - data[j1]).norm().item())
        elif m0 and n0:
            leaf_total += 1
            if i0.item() == j0.item():
                leaf_match += 1

    if not diam1 or not diam2:
        return True, "no pairs"

    mean_diam1 = sum(diam1) / len(diam1)
    mean_diam2 = sum(diam2) / len(diam2)
    max_diam1 = max(diam1)
    max_diam2 = max(diam2)

    diam_ratio = mean_diam1 / mean_diam2 if mean_diam2 > 0 else float("inf")
    max_ratio = max_diam1 / max_diam2 if max_diam2 > 0 else float("inf")

    leaf_pct = 100 * leaf_match / leaf_total if leaf_total > 0 else 0

    quality_ok = diam_ratio < 1.5 and max_ratio < 2.0

    stats = f"d={diam_ratio:.2f}x m={max_ratio:.2f}x leaf={leaf_pct:.0f}%"

    return quality_ok, stats

def test_identity_sorted_axis():
    n = 64
    data = torch.zeros(n, 2, device="cuda", dtype=torch.float64)
    data[:, 0] = torch.linspace(0, 1, n, device="cuda", dtype=torch.float64)
    data[:, 1] = 0.0
    batch_idx = torch.zeros(n, device="cuda", dtype=torch.long)

    idx_ref, mask_ref = build_balltree(data, batch_idx)
    idx_fast, mask_fast = build_balltree_fast(data, batch_idx)

    ok, _ = check_correct(data, batch_idx, idx_ref, mask_ref, idx_fast, mask_fast)
    assert ok


def test_reference_comparison_random():
    torch.manual_seed(42)
    n = 256
    data = torch.rand(n, 3, device="cuda", dtype=torch.float64)
    batch_idx = torch.zeros(n, device="cuda", dtype=torch.long)

    idx_ref, mask_ref = build_balltree(data, batch_idx)
    idx_fast, mask_fast = build_balltree_fast(data, batch_idx)

    ok, _ = check_correct(data, batch_idx, idx_ref, mask_ref, idx_fast, mask_fast)
    assert ok 


def test_reconstruction():
    torch.manual_seed(123)
    n = 128
    data = torch.rand(n, 2, device="cuda", dtype=torch.float64)
    batch_idx = torch.zeros(n, device="cuda", dtype=torch.long)

    idx_fast, mask_fast = build_balltree_fast(data, batch_idx)

    recovered = idx_fast[mask_fast].unique()
    all_present = recovered.shape[0] == n
    in_range = (recovered >= 0).all() and (recovered < n).all()

    assert all_present and in_range
    


def test_batch_isolation():
    torch.manual_seed(7)
    n_per_batch = 64
    n_batches = 4
    n = n_per_batch * n_batches

    data = torch.rand(n, 2, device="cuda", dtype=torch.float64)
    batch_idx = torch.repeat_interleave(
        torch.arange(n_batches, device="cuda", dtype=torch.long), n_per_batch
    )

    idx_fast, mask_fast = build_balltree_fast(data, batch_idx)

    counts = torch.bincount(batch_idx)
    ends = counts.cumsum(0)
    starts = torch.cat([torch.zeros(1, device="cuda", dtype=torch.long), ends[:-1]])

    tree_sizes = (1 << (counts.float().log2().ceil() - 1).clamp(min=0).long()) * 2
    tree_offsets = torch.cat(
        [torch.zeros(1, device="cuda", dtype=torch.long), tree_sizes.cumsum(0)[:-1]]
    )

    for b in range(n_batches):
        t_start = tree_offsets[b].item()
        t_end = (tree_offsets[b] + tree_sizes[b]).item()
        batch_indices = idx_fast[t_start:t_end][mask_fast[t_start:t_end]]

        batch_start = starts[b].item()
        batch_end = ends[b].item()

        assert (batch_indices >= batch_start).all() and (
            batch_indices < batch_end
        ).all()


def test_single_point_per_batch():
    n_batches = 8
    data = torch.rand(n_batches, 2, device="cuda", dtype=torch.float64)
    batch_idx = torch.arange(n_batches, device="cuda", dtype=torch.long)

    idx_fast, mask_fast = build_balltree_fast(data, batch_idx)

    recovered = idx_fast[mask_fast].unique()
    assert recovered.shape[0] == n_batches
    


def test_power_of_two_counts():
    torch.manual_seed(99)
    sizes = [8, 16, 32, 64]
    data_list = [torch.rand(s, 2, device="cuda", dtype=torch.float64) for s in sizes]
    data = torch.cat(data_list, dim=0)
    batch_idx = torch.cat(
        [torch.full((s,), i, device="cuda", dtype=torch.long) for i, s in enumerate(sizes)]
    )

    idx_ref, mask_ref = build_balltree(data, batch_idx)
    idx_fast, mask_fast = build_balltree_fast(data, batch_idx)

    ok, _ = check_correct(data, batch_idx, idx_ref, mask_ref, idx_fast, mask_fast)
    assert ok


def test_non_power_of_two_counts():
    torch.manual_seed(101)
    sizes = [7, 13, 25, 50]
    data_list = [torch.rand(s, 2, device="cuda", dtype=torch.float64) for s in sizes]
    data = torch.cat(data_list, dim=0)
    batch_idx = torch.cat(
        [torch.full((s,), i, device="cuda", dtype=torch.long) for i, s in enumerate(sizes)]
    )

    idx_ref, mask_ref = build_balltree(data, batch_idx)
    idx_fast, mask_fast = build_balltree_fast(data, batch_idx)

    ok, _ = check_correct(data, batch_idx, idx_ref, mask_ref, idx_fast, mask_fast)
    assert ok 

def test_empty_batch():
    data = torch.empty(0, 2, device="cuda", dtype=torch.float64)
    batch_idx = torch.empty(0, device="cuda", dtype=torch.long)

    idx_fast, mask_fast = build_balltree_fast(data, batch_idx)

    assert idx_fast.shape[0] == 0 and mask_fast.shape[0] == 0


@pytest.mark.parametrize(
    "n_points,n_batches,dim,dtype,distribution",
    [
        (10000, 1, 2, torch.float64, "uniform"),
        (10000, 1, 3, torch.float64, "uniform"),
        (50000, 1, 2, torch.float64, "uniform"),
        (50000, 1, 3, torch.float64, "uniform"),
        (10000, 10, 2, torch.float64, "uniform"),
        (10000, 10, 3, torch.float64, "uniform"),
        (50000, 100, 2, torch.float64, "uniform"),
        (10000, 1, 2, torch.float32, "uniform"),
        (10000, 10, 3, torch.float32, "uniform"),
        (50000, 1, 2, torch.float32, "uniform"),
        (10000, 1, 2, torch.float64, "clustered"),
        (10000, 1, 3, torch.float64, "clustered"),
        (10000, 10, 2, torch.float64, "clustered"),
        (10000, 1, 2, torch.float64, "gaussian"),
        (10000, 1, 3, torch.float64, "gaussian"),
        (50000, 10, 3, torch.float64, "gaussian"),
        (10000, 5, 2, torch.float64, "uniform"),
        (20000, 20, 3, torch.float64, "uniform"),
        (10000, 50, 2, torch.float64, "uniform"),
        (10000, 1, 8, torch.float64, "uniform"),
        (10000, 10, 8, torch.float64, "gaussian"),
    ],
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="need dev")
def test_stress_large_scale(n_points, n_batches, dim, dtype, distribution):
    torch.manual_seed(1 + n_points + n_batches + dim)
    device = 'cuda'
    if n_batches == 1:
        batch_idx = torch.zeros(n_points, device=device, dtype=torch.long)
    elif n_batches == 5 and n_points == 10000:
        sizes = [100, 400, 1500, 3000, 5000]
        batch_idx = torch.cat(
            [torch.full((s,), i, device=device, dtype=torch.long) for i, s in enumerate(sizes)]
        )
        n_points = sum(sizes)
    elif n_batches == 50:
        sizes = [50 + (i * 37) % 400 for i in range(n_batches)]
        total = sum(sizes)
        sizes = [int(s * n_points / total) for s in sizes]
        sizes[-1] = n_points - sum(sizes[:-1])
        batch_idx = torch.cat(
            [torch.full((s,), i, device=device, dtype=torch.long) for i, s in enumerate(sizes)]
        )
    else:
        base_size = n_points // n_batches
        sizes = [base_size] * n_batches
        sizes[-1] += n_points - sum(sizes)
        batch_idx = torch.cat(
            [torch.full((s,), i, device=device, dtype=torch.long) for i, s in enumerate(sizes)]
        )

    actual_n = batch_idx.shape[0]

    if distribution == "uniform":
        data = torch.rand(actual_n, dim, device=device, dtype=dtype)
    elif distribution == "gaussian":
        data = torch.randn(actual_n, dim, device=device, dtype=dtype)
    elif distribution == "clustered":
        n_clusters = 10
        centers = torch.rand(n_clusters, dim, device=device, dtype=dtype) * 10
        cluster_ids = torch.randint(0, n_clusters, (actual_n,), device=device)
        data = centers[cluster_ids] + torch.randn(actual_n, dim, device=device, dtype=dtype) * 0.1
    else:
        raise ValueError(f"Unknown distribution: {distribution}")

    idx_ref, mask_ref = build_balltree(data, batch_idx)
    idx_fast, mask_fast = build_balltree_fast(data, batch_idx)

    ok, _ = check_correct(data, batch_idx, idx_ref, mask_ref, idx_fast, mask_fast)
    assert ok, f"n={actual_n} batches={n_batches} dim={dim} dtype={dtype} dist={distribution}"
