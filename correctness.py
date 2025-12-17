import torch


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
