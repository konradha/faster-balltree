import torch
import triton
import triton.language as tl


@triton.jit
def _fused_bounds_split_proj_kernel(
    data_ptr,
    indices_ptr,
    proj_ptr,
    seg_starts_ptr,
    seg_ends_ptr,
    seg_batch_ptr,
    batch_starts_ptr,
    n_segs,
    dim: tl.constexpr,
    BLOCK: tl.constexpr,
):
    seg_id = tl.program_id(0)
    if seg_id >= n_segs:
        return

    start = tl.load(seg_starts_ptr + seg_id)
    end = tl.load(seg_ends_ptr + seg_id)
    n = end - start

    if n <= 0:
        return

    batch_id = tl.load(seg_batch_ptr + seg_id)
    data_offset = tl.load(batch_starts_ptr + batch_id)

    if n == 1:
        local_idx = tl.load(indices_ptr + start)
        val = tl.load(data_ptr + (data_offset + local_idx) * dim)
        tl.store(proj_ptr + start, val)
        return

    first_idx = tl.load(indices_ptr + start)
    best_spread = tl.load(data_ptr + (data_offset + first_idx) * dim).to(tl.float64)
    best_spread = best_spread - best_spread
    best_dim = 0

    for d in range(dim):
        min_v = best_spread + 1e308
        max_v = best_spread - 1e308

        for block_start in range(0, n, BLOCK):
            offs = block_start + tl.arange(0, BLOCK)
            mask = offs < n
            local_idx = tl.load(indices_ptr + start + offs, mask=mask, other=0)
            vals = tl.load(
                data_ptr + (data_offset + local_idx) * dim + d, mask=mask, other=0.0
            ).to(tl.float64)
            min_v = tl.minimum(min_v, tl.min(tl.where(mask, vals, 1e308)))
            max_v = tl.maximum(max_v, tl.max(tl.where(mask, vals, -1e308)))

        spread = max_v - min_v
        if spread > best_spread:
            best_spread = spread
            best_dim = d

    for block_start in range(0, n, BLOCK):
        offs = block_start + tl.arange(0, BLOCK)
        mask = offs < n
        local_idx = tl.load(indices_ptr + start + offs, mask=mask, other=0)
        vals = tl.load(
            data_ptr + (data_offset + local_idx) * dim + best_dim, mask=mask, other=0.0
        )
        tl.store(proj_ptr + start + offs, vals, mask=mask)


@triton.jit
def _write_leaves_kernel(
    indices_ptr,
    batch_starts_ptr,
    tree_offsets_ptr,
    seg_starts_ptr,
    seg_ends_ptr,
    seg_batch_ptr,
    leaf_ids_ptr,
    out_idx_ptr,
    out_mask_ptr,
    n_segs,
):
    seg_id = tl.program_id(0)
    if seg_id >= n_segs:
        return

    start = tl.load(seg_starts_ptr + seg_id)
    end = tl.load(seg_ends_ptr + seg_id)
    n = end - start
    batch = tl.load(seg_batch_ptr + seg_id)
    leaf_id = tl.load(leaf_ids_ptr + seg_id)

    data_offset = tl.load(batch_starts_ptr + batch)
    tree_offset = tl.load(tree_offsets_ptr + batch)
    out_pos = tree_offset + leaf_id * 2

    if n == 0:
        tl.store(out_idx_ptr + out_pos, 0)
        tl.store(out_idx_ptr + out_pos + 1, 0)
        tl.store(out_mask_ptr + out_pos, False)
        tl.store(out_mask_ptr + out_pos + 1, False)
    elif n == 1:
        local_idx = tl.load(indices_ptr + start)
        gidx = data_offset + local_idx
        tl.store(out_idx_ptr + out_pos, gidx)
        tl.store(out_idx_ptr + out_pos + 1, gidx)
        tl.store(out_mask_ptr + out_pos, True)
        tl.store(out_mask_ptr + out_pos + 1, False)
    else:
        li0 = tl.load(indices_ptr + start)
        li1 = tl.load(indices_ptr + start + 1)
        tl.store(out_idx_ptr + out_pos, data_offset + li0)
        tl.store(out_idx_ptr + out_pos + 1, data_offset + li1)
        tl.store(out_mask_ptr + out_pos, True)
        tl.store(out_mask_ptr + out_pos + 1, True)


def _get_batch_info(batch_idx, device):
    n = batch_idx.shape[0]
    if n == 0:
        empty = torch.tensor([], device=device, dtype=torch.int64)
        return empty, empty, empty, empty, empty, empty, 0

    batch_ids, inverse = torch.unique(batch_idx, sorted=True, return_inverse=True)
    n_batches = batch_ids.shape[0]
    counts = torch.bincount(inverse, minlength=n_batches)

    ends = counts.cumsum(0)
    starts = torch.cat([torch.zeros(1, device=device, dtype=torch.int64), ends[:-1]])

    max_levels = (counts.float().log2().ceil() - 1).clamp(min=0).long()
    n_leaves = (1 << max_levels).long()
    tree_sizes = n_leaves * 2

    tree_offsets = torch.cat(
        [torch.zeros(1, device=device, dtype=torch.int64), tree_sizes.cumsum(0)[:-1]]
    )
    total_tree_size = tree_sizes.sum().item()

    return starts, ends, counts, max_levels, tree_offsets, tree_sizes, total_tree_size


def _partition_fast(proj, indices, seg_starts, seg_ends, seg_batch, active):
    device = proj.device
    n = proj.shape[0]
    n_segs = seg_starts.shape[0]

    if n == 0 or n_segs == 0:
        empty = torch.tensor([], device=device, dtype=torch.int64)
        return empty, empty, empty

    active_bool = active.bool()
    seg_lengths = seg_ends - seg_starts

    point_seg = (
        torch.searchsorted(seg_starts, torch.arange(n, device=device), right=True) - 1
    )
    point_seg = point_seg.clamp(0, n_segs - 1)

    max_proj = proj.abs().max() + 1
    sort_key = point_seg.double() * max_proj * 2 + proj.double()
    sorted_order = sort_key.argsort()

    indices.copy_(indices[sorted_order])

    left_counts = seg_lengths // 2
    left_counts = torch.where(active_bool & (seg_lengths > 1), left_counts, seg_lengths)
    left_counts = torch.clamp(left_counts, min=1)
    left_counts = torch.where(seg_lengths <= 1, seg_lengths, left_counts)

    mids = seg_starts + left_counts

    should_split = active_bool & (seg_lengths > 1)

    new_starts = torch.empty(n_segs * 2, device=device, dtype=torch.int64)
    new_ends = torch.empty(n_segs * 2, device=device, dtype=torch.int64)
    new_batch = torch.empty(n_segs * 2, device=device, dtype=torch.int64)

    new_starts[0::2] = seg_starts
    new_ends[0::2] = torch.where(should_split, mids, seg_ends)
    new_starts[1::2] = torch.where(should_split, mids, seg_ends)
    new_ends[1::2] = seg_ends
    new_batch[0::2] = seg_batch
    new_batch[1::2] = seg_batch

    valid = (new_ends - new_starts) > 0
    return new_starts[valid], new_ends[valid], new_batch[valid]


def build_balltree_ultra(data, batch_idx):
    device = data.device
    n, dim = data.shape
    dtype = data.dtype

    if n == 0:
        return torch.tensor([], device=device, dtype=torch.int64), torch.tensor(
            [], device=device, dtype=torch.bool
        )

    starts, ends, counts, max_levels, tree_offsets, tree_sizes, total_tree_size = (
        _get_batch_info(batch_idx, device)
    )
    n_batches = starts.shape[0]

    if n_batches == 0:
        return torch.tensor([], device=device, dtype=torch.int64), torch.tensor(
            [], device=device, dtype=torch.bool
        )

    global_max_level = max_levels.max().item()

    if dim <= 3:
        mins, maxs = torch.aminmax(data, dim=0)
        ranges = (maxs - mins).clamp(min=1e-10)

        if dim == 2:
            scale = 65535.0 / ranges
            xi = ((data[:, 0] - mins[0]) * scale[0]).to(torch.int64) & 0xFFFF
            yi = ((data[:, 1] - mins[1]) * scale[1]).to(torch.int64) & 0xFFFF

            xi = (xi | (xi << 8)) & 0x00FF00FF
            xi = (xi | (xi << 4)) & 0x0F0F0F0F
            xi = (xi | (xi << 2)) & 0x33333333
            xi = (xi | (xi << 1)) & 0x55555555

            yi = (yi | (yi << 8)) & 0x00FF00FF
            yi = (yi | (yi << 4)) & 0x0F0F0F0F
            yi = (yi | (yi << 2)) & 0x33333333
            yi = (yi | (yi << 1)) & 0x55555555

            codes = (batch_idx.long() << 32) | (xi | (yi << 1))
        else:
            scale = 1023.0 / ranges
            xi = ((data[:, 0] - mins[0]) * scale[0]).to(torch.int64) & 0x3FF
            yi = ((data[:, 1] - mins[1]) * scale[1]).to(torch.int64) & 0x3FF
            zi = ((data[:, 2] - mins[2]) * scale[2]).to(torch.int64) & 0x3FF

            xi = (xi | (xi << 16)) & 0x030000FF
            xi = (xi | (xi << 8)) & 0x0300F00F
            xi = (xi | (xi << 4)) & 0x030C30C3
            xi = (xi | (xi << 2)) & 0x09249249

            yi = (yi | (yi << 16)) & 0x030000FF
            yi = (yi | (yi << 8)) & 0x0300F00F
            yi = (yi | (yi << 4)) & 0x030C30C3
            yi = (yi | (yi << 2)) & 0x09249249

            zi = (zi | (zi << 16)) & 0x030000FF
            zi = (zi | (zi << 8)) & 0x0300F00F
            zi = (zi | (zi << 4)) & 0x030C30C3
            zi = (zi | (zi << 2)) & 0x09249249

            codes = (batch_idx.long() << 32) | (xi | (yi << 1) | (zi << 2))
    else:
        codes = (batch_idx.long() << 32) | (data.sum(dim=1) * 1e6).to(torch.int64)

    sorted_order = codes.argsort()

    sorted_batch = batch_idx[sorted_order]
    batch_offsets = torch.cat(
        [torch.zeros(1, device=device, dtype=torch.int64), counts.cumsum(0)[:-1]]
    )

    position_in_sorted = torch.arange(n, device=device)
    sorted_batch_offsets = batch_offsets[sorted_batch]
    local_pos = position_in_sorted - sorted_batch_offsets

    indices = torch.empty(n, device=device, dtype=torch.int64)
    original_indices = torch.arange(n, device=device)[sorted_order]
    batch_starts_expanded = starts[sorted_batch]
    indices[sorted_batch_offsets + local_pos] = original_indices - batch_starts_expanded

    proj = torch.empty(n, device=device, dtype=dtype)

    seg_starts = starts.clone()
    seg_ends = ends.clone()
    seg_batch = torch.arange(n_batches, device=device, dtype=torch.int64)
    current_level = torch.zeros(n_batches, device=device, dtype=torch.int64)

    BLOCK = 64

    for level in range(global_max_level):
        n_segs = seg_starts.shape[0]
        if n_segs == 0:
            break

        seg_levels = current_level[seg_batch]
        active = (seg_levels < max_levels[seg_batch]).to(torch.int32)

        _fused_bounds_split_proj_kernel[(n_segs,)](
            data,
            indices,
            proj,
            seg_starts,
            seg_ends,
            seg_batch,
            starts,
            n_segs,
            dim,
            BLOCK=BLOCK,
        )

        seg_starts, seg_ends, seg_batch = _partition_fast(
            proj, indices, seg_starts, seg_ends, seg_batch, active
        )

        current_level += 1

    n_segs = seg_starts.shape[0]

    if n_segs == 0:
        return torch.zeros(
            total_tree_size, device=device, dtype=torch.int64
        ), torch.zeros(total_tree_size, device=device, dtype=torch.bool)

    seg_batch_sorted, batch_order = seg_batch.sort()
    batch_seg_counts = torch.bincount(seg_batch, minlength=n_batches)
    batch_seg_offsets = torch.cat(
        [
            torch.zeros(1, device=device, dtype=torch.int64),
            batch_seg_counts.cumsum(0)[:-1],
        ]
    )
    positions_in_batch = (
        torch.arange(n_segs, device=device) - batch_seg_offsets[seg_batch_sorted]
    )
    leaf_ids = torch.zeros(n_segs, device=device, dtype=torch.int64)
    leaf_ids[batch_order] = positions_in_batch

    out_idx = torch.zeros(total_tree_size, device=device, dtype=torch.int64)
    out_mask = torch.zeros(total_tree_size, device=device, dtype=torch.bool)

    _write_leaves_kernel[(n_segs,)](
        indices,
        starts,
        tree_offsets,
        seg_starts,
        seg_ends,
        seg_batch,
        leaf_ids,
        out_idx,
        out_mask,
        n_segs,
    )

    return out_idx, out_mask
