import torch
import triton
import triton.language as tl
import math


@triton.jit
def _morton_encode_2d_kernel(
    data_ptr,
    codes_ptr,
    n,
    min_x,
    min_y,
    scale_x,
    scale_y,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n

    x = tl.load(data_ptr + offs * 2, mask=mask, other=0.0)
    y = tl.load(data_ptr + offs * 2 + 1, mask=mask, other=0.0)

    xi = ((x - min_x) * scale_x).to(tl.uint32)
    yi = ((y - min_y) * scale_y).to(tl.uint32)

    xi = xi & 0xFFFF
    yi = yi & 0xFFFF

    xi = (xi | (xi << 8)) & 0x00FF00FF
    xi = (xi | (xi << 4)) & 0x0F0F0F0F
    xi = (xi | (xi << 2)) & 0x33333333
    xi = (xi | (xi << 1)) & 0x55555555

    yi = (yi | (yi << 8)) & 0x00FF00FF
    yi = (yi | (yi << 4)) & 0x0F0F0F0F
    yi = (yi | (yi << 2)) & 0x33333333
    yi = (yi | (yi << 1)) & 0x55555555

    code = xi | (yi << 1)
    tl.store(codes_ptr + offs, code, mask=mask)


@triton.jit
def _morton_encode_3d_kernel(
    data_ptr,
    codes_ptr,
    n,
    min_x,
    min_y,
    min_z,
    scale_x,
    scale_y,
    scale_z,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n

    x = tl.load(data_ptr + offs * 3, mask=mask, other=0.0)
    y = tl.load(data_ptr + offs * 3 + 1, mask=mask, other=0.0)
    z = tl.load(data_ptr + offs * 3 + 2, mask=mask, other=0.0)

    xi = ((x - min_x) * scale_x).to(tl.uint32)
    yi = ((y - min_y) * scale_y).to(tl.uint32)
    zi = ((z - min_z) * scale_z).to(tl.uint32)

    xi = xi & 0x3FF
    yi = yi & 0x3FF
    zi = zi & 0x3FF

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

    code = xi | (yi << 1) | (zi << 2)
    tl.store(codes_ptr + offs, code, mask=mask)


@triton.jit
def _compute_split_kernel(
    data_ptr,
    indices_ptr,
    proj_ptr,
    split_dims_ptr,
    pivots_ptr,
    seg_starts_ptr,
    seg_ends_ptr,
    seg_batch_ptr,
    batch_data_starts_ptr,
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

    if n <= 1:
        tl.store(split_dims_ptr + seg_id, 0)
        tl.store(pivots_ptr + seg_id, 0.0)
        return

    batch_id = tl.load(seg_batch_ptr + seg_id)
    data_offset = tl.load(batch_data_starts_ptr + batch_id)

    first_idx = tl.load(indices_ptr + start)
    best_dim = 0
    best_spread = tl.load(data_ptr + (data_offset + first_idx) * dim).to(tl.float64)
    best_spread = best_spread - best_spread

    for d in range(dim):
        min_val: tl.float64 = 1e308
        max_val: tl.float64 = -1e308
        for block_start in range(0, n, BLOCK):
            offs = block_start + tl.arange(0, BLOCK)
            mask = offs < n
            local_idx = tl.load(indices_ptr + start + offs, mask=mask, other=0)
            vals = tl.load(
                data_ptr + (data_offset + local_idx) * dim + d, mask=mask, other=0.0
            ).to(tl.float64)
            min_val = tl.minimum(min_val, tl.min(tl.where(mask, vals, 1e308)))
            max_val = tl.maximum(max_val, tl.max(tl.where(mask, vals, -1e308)))
        spread = max_val - min_val
        if spread > best_spread:
            best_spread = spread
            best_dim = d

    tl.store(split_dims_ptr + seg_id, best_dim)

    sum_val = best_spread - best_spread
    for block_start in range(0, n, BLOCK):
        offs = block_start + tl.arange(0, BLOCK)
        mask = offs < n
        local_idx = tl.load(indices_ptr + start + offs, mask=mask, other=0)
        vals = tl.load(
            data_ptr + (data_offset + local_idx) * dim + best_dim, mask=mask, other=0.0
        ).to(tl.float64)
        sum_val += tl.sum(tl.where(mask, vals, 0.0))
        tl.store(proj_ptr + start + offs, vals, mask=mask)

    pivot = sum_val / n.to(tl.float64)
    tl.store(pivots_ptr + seg_id, pivot)


@triton.jit
def _write_leaves_kernel(
    indices_ptr,
    batch_data_starts_ptr,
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

    data_offset = tl.load(batch_data_starts_ptr + batch)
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


def _presort_by_morton(data, starts, ends, n_batches, device):
    n, dim = data.shape
    dtype = data.dtype
    indices = torch.empty(n, device=device, dtype=torch.int64)
    BLOCK = 256

    for b in range(n_batches):
        s, e = starts[b].item(), ends[b].item()
        bn = e - s
        if bn == 0:
            continue

        batch_data = data[s:e]
        mins = batch_data.min(dim=0).values
        maxs = batch_data.max(dim=0).values
        ranges = maxs - mins
        ranges = torch.where(ranges < 1e-10, torch.ones_like(ranges), ranges)

        codes = torch.empty(bn, device=device, dtype=torch.int64)
        n_blocks = (bn + BLOCK - 1) // BLOCK

        if dim == 2:
            scale = (65535.0 / ranges).to(dtype)
            _morton_encode_2d_kernel[(n_blocks,)](
                batch_data,
                codes,
                bn,
                mins[0].item(),
                mins[1].item(),
                scale[0].item(),
                scale[1].item(),
                BLOCK=BLOCK,
            )
        elif dim == 3:
            scale = (1023.0 / ranges).to(dtype)
            _morton_encode_3d_kernel[(n_blocks,)](
                batch_data,
                codes,
                bn,
                mins[0].item(),
                mins[1].item(),
                mins[2].item(),
                scale[0].item(),
                scale[1].item(),
                scale[2].item(),
                BLOCK=BLOCK,
            )
        else:
            proj_dim = batch_data[:, 0]
            for d in range(1, dim):
                proj_dim = proj_dim + batch_data[:, d] * (1000**d)
            codes = proj_dim

        order = codes.argsort()
        indices[s:e] = order

    return indices


def _partition_and_split(
    proj, indices, seg_starts, seg_ends, seg_batch, pivots, active
):
    device = proj.device
    n = proj.shape[0]
    n_segs = seg_starts.shape[0]

    if n == 0 or n_segs == 0:
        empty = torch.tensor([], device=device, dtype=torch.int64)
        return empty, empty, empty

    active_bool = active.bool()
    seg_lengths = seg_ends - seg_starts

    point_seg = (
        torch.bucketize(torch.arange(n, device=device), seg_starts, right=True) - 1
    )
    point_seg = point_seg.clamp(0, n_segs - 1)

    max_proj = proj.abs().max() + 1
    sort_key = point_seg.double() * max_proj * 2 + proj.double()
    sorted_order = sort_key.argsort()

    new_indices = indices[sorted_order]
    indices.copy_(new_indices)

    left_counts = seg_lengths // 2
    left_counts = torch.where(active_bool & (seg_lengths > 1), left_counts, seg_lengths)
    left_counts = torch.clamp(left_counts, min=1)
    left_counts = torch.where(seg_lengths <= 1, seg_lengths, left_counts)

    mids = seg_starts + left_counts

    n_out = n_segs * 2
    new_starts = torch.empty(n_out, device=device, dtype=torch.int64)
    new_ends = torch.empty(n_out, device=device, dtype=torch.int64)
    new_batch = torch.empty(n_out, device=device, dtype=torch.int64)

    should_split = active_bool & (seg_lengths > 1)

    new_starts[0::2] = seg_starts
    new_ends[0::2] = torch.where(should_split, mids, seg_ends)
    new_starts[1::2] = torch.where(should_split, mids, seg_ends)
    new_ends[1::2] = seg_ends
    new_batch[0::2] = seg_batch
    new_batch[1::2] = seg_batch

    valid = (new_ends - new_starts) > 0
    return new_starts[valid], new_ends[valid], new_batch[valid]


def build_balltree_lbvh(data, batch_idx):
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

    indices = _presort_by_morton(data, starts, ends, n_batches, device)

    proj = torch.empty(n, device=device, dtype=dtype)

    seg_starts = starts.clone()
    seg_ends = ends.clone()
    seg_batch = torch.arange(n_batches, device=device, dtype=torch.int64)
    current_level = torch.zeros(n_batches, device=device, dtype=torch.int64)

    BLOCK = 128

    for level in range(global_max_level):
        n_segs = seg_starts.shape[0]
        if n_segs == 0:
            break

        seg_levels = current_level[seg_batch]
        active = (seg_levels < max_levels[seg_batch]).to(torch.int32)

        split_dims = torch.empty(n_segs, device=device, dtype=torch.int64)
        pivots = torch.empty(n_segs, device=device, dtype=dtype)

        _compute_split_kernel[(n_segs,)](
            data,
            indices,
            proj,
            split_dims,
            pivots,
            seg_starts,
            seg_ends,
            seg_batch,
            starts,
            n_segs,
            dim,
            BLOCK=BLOCK,
        )

        seg_starts, seg_ends, seg_batch = _partition_and_split(
            proj, indices, seg_starts, seg_ends, seg_batch, pivots, active
        )

        current_level += 1

    n_segs = seg_starts.shape[0]

    if n_segs == 0:
        return torch.zeros(
            total_tree_size, device=device, dtype=torch.int64
        ), torch.zeros(total_tree_size, device=device, dtype=torch.bool)

    seg_batch_sorted, batch_order = seg_batch.sort()
    leaf_ids = torch.zeros(n_segs, device=device, dtype=torch.int64)
    batch_counts = torch.bincount(seg_batch, minlength=n_batches)
    batch_offsets = torch.cat(
        [torch.zeros(1, device=device, dtype=torch.int64), batch_counts.cumsum(0)[:-1]]
    )
    positions_in_batch = (
        torch.arange(n_segs, device=device) - batch_offsets[seg_batch_sorted]
    )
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
