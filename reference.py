import torch


def build_balltree_ref(data, batch_idx):
    import balltree

    return balltree.build_balltree(data, batch_idx)
