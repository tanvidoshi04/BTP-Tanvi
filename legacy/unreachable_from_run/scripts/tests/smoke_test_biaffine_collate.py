#!/usr/bin/env python3
import json
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from models.data import AAECNew


def tensor_info(name, t):
    if isinstance(t, torch.Tensor):
        print(f"{name:28s} shape={tuple(t.shape)} dtype={t.dtype}")
    else:
        print(f"{name:28s} type={type(t)}")


def main():
    cfg_path = "./config/AAEC.json"
    data_path = "./data/AAEC/cleaned_data/data.train.json"

    with open(cfg_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    cfg = SimpleNamespace(**config)

    max_seq_len = config.get("max_seq_length", 1024)
    main_tok_name = config.get("t5_model_name", config.get("model_name_or_path", "t5-base"))
    edu_tok_name = config.get("t5_prefix_model_name", main_tok_name)

    tokenizer = AutoTokenizer.from_pretrained(main_tok_name, model_max_length=max_seq_len)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.unk_token

    edu_tokenizer = AutoTokenizer.from_pretrained(edu_tok_name, model_max_length=max_seq_len)
    if edu_tokenizer.pad_token is None:
        edu_tokenizer.pad_token = edu_tokenizer.eos_token if edu_tokenizer.eos_token is not None else edu_tokenizer.unk_token

    with open(data_path, "r", encoding="utf-8") as f:
        train_js = json.load(f)

    # Keep this tiny for fast validation.
    sample_count = 4
    dataset = AAECNew(cfg, tokenizer, "train", train_js[:sample_count], edu_tokenizer=edu_tokenizer)
    loader = DataLoader(dataset, batch_size=min(2, len(dataset)), shuffle=False, collate_fn=dataset.collate_fn)

    batch = next(iter(loader))

    print("\n=== Batch Keys ===")
    for k in batch.keys():
        tensor_info(k, batch[k])

    print("\n=== Required Biaffine Keys Present ===")
    req = [
        "biaffine_span_token_ranges",
        "biaffine_span_mask",
        "biaffine_pair_mask",
        "biaffine_arc_target",
        "biaffine_rel_target",
        "biaffine_rel_mask",
    ]
    for k in req:
        print(f"{k:28s} -> {'OK' if k in batch else 'MISSING'}")
    assert all(k in batch for k in req), "Missing one or more biaffine keys in collate output."

    span_ranges = batch["biaffine_span_token_ranges"]
    span_mask = batch["biaffine_span_mask"]
    pair_mask = batch["biaffine_pair_mask"]
    arc_target = batch["biaffine_arc_target"]
    rel_target = batch["biaffine_rel_target"]
    rel_mask = batch["biaffine_rel_mask"]

    print("\n=== Shape Consistency Checks ===")
    B, S, two = span_ranges.shape
    assert two == 2, "biaffine_span_token_ranges must have last dim=2"
    assert span_mask.shape == (B, S), "span_mask shape mismatch"
    assert pair_mask.shape == (B, S, S), "pair_mask shape mismatch"
    assert arc_target.shape == (B, S, S), "arc_target shape mismatch"
    assert rel_target.shape == (B, S, S), "rel_target shape mismatch"
    assert rel_mask.shape == (B, S, S), "rel_mask shape mismatch"
    print("All shape checks passed.")

    print("\n=== Logical Mask Checks ===")
    diag_sum = pair_mask.diagonal(dim1=1, dim2=2).sum().item()
    print(f"pair_mask diagonal true count: {diag_sum}")

    rel_outside_pair = (rel_mask & (~pair_mask)).sum().item()
    print(f"rel_mask outside pair_mask count: {rel_outside_pair}")
    assert rel_outside_pair == 0, "rel_mask must be subset of pair_mask"

    if bool(config.get("loss_on_gold_arcs_only", True)):
        expected_rel_mask = (arc_target > 0) & pair_mask
        mismatch = (rel_mask ^ expected_rel_mask).sum().item()
        print(f"rel_mask xor ((arc_target>0)&pair_mask) count: {mismatch}")
        assert mismatch == 0, "When loss_on_gold_arcs_only=True, rel_mask must match gold arcs on valid pairs."

    print("\n=== Data Sanity Checks ===")
    valid_span_counts = span_mask.sum(dim=1)
    print("valid spans per sample:", valid_span_counts.tolist())

    non_pad_span_ranges = span_ranges[span_mask]
    all_invalid_ranges = (non_pad_span_ranges[:, 0] < 0).all().item() if non_pad_span_ranges.numel() > 0 else True
    print("all valid spans are -1 ranges:", bool(all_invalid_ranges))

    arc_positive = (arc_target > 0).sum().item()
    print("total positive arcs in batch:", int(arc_positive))

    rel_labeled = (rel_target >= 0).sum().item()
    print("total labeled relation cells (>=0):", int(rel_labeled))

    print("\n=== Example Sample 0 Snapshot ===")
    s0 = 0
    print("span_mask[0]:", span_mask[s0].tolist())
    print("span_ranges[0]:", span_ranges[s0].tolist())
    print("pair_mask[0] true count:", int(pair_mask[s0].sum().item()))
    print("arc_target[0] positive count:", int((arc_target[s0] > 0).sum().item()))
    print("rel_mask[0] true count:", int(rel_mask[s0].sum().item()))

    print("\nSmoke test complete: collate outputs look structurally valid.")


if __name__ == "__main__":
    main()
