#!/usr/bin/env python
import argparse
import ast
import json
import os
import random
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

from models.model import EDUPrefixGenT5


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def bpe_token_to_piece(token: str) -> str:
    # Match the corpus token convention used in cleaned_data.
    if token == "Ċ":
        return "\n"
    if token.startswith("Ġ"):
        return " " + token[1:]
    return token


def build_clean_text_and_token_char_offsets(para_text: str):
    bpe_tokens = para_text.split()
    pieces = []
    token_char_offsets = []
    cursor = 0

    for tok in bpe_tokens:
        piece = bpe_token_to_piece(tok)
        start = cursor
        end = start + len(piece)
        pieces.append(piece)
        token_char_offsets.append((start, end))
        cursor = end

    clean_text = "".join(pieces)
    return clean_text, bpe_tokens, token_char_offsets


def normalize_label_text(label: str) -> str:
    mapping = {
        "MajorClaim": "major claim",
        "Claim": "claim",
        "Premise": "premise",
        "Evidence": "evidence",
        "Support": "support",
        "Attack": "attack",
        "Partial-Attack": "partial attack",
        "no relation": "no relation",
    }
    return mapping.get(label, label.replace("_", " ").lower())


def find_overlapping_token_indices(offset_mapping, char_start: int, char_end: int):
    token_indices = []
    for i, (s, e) in enumerate(offset_mapping):
        # Ignore special tokens with empty offsets.
        if e <= s:
            continue
        if not (e <= char_start or s >= char_end):
            token_indices.append(i)
    return token_indices


def build_single_sample_edu_tensors(sample, edu_tokenizer, device):
    edu_tokens = sample["EDU_text_cat"]
    edu_ids = edu_tokenizer.convert_tokens_to_ids(edu_tokens)
    edu_ids = torch.tensor([edu_ids], dtype=torch.long, device=device)

    pad_id = edu_tokenizer.pad_token_id
    if pad_id is None:
        pad_id = 0
    edu_attn = (edu_ids != pad_id).long()

    edu_index = [sample["EDU_index"]]

    edu_graph = torch.tensor([sample["EDU_graph"]], dtype=torch.float32, device=device)
    num_edu_nodes = len(sample["EDU_index"])
    edu_node_attn = torch.ones((1, num_edu_nodes), dtype=torch.float32, device=device)

    return {
        "EDU_graph": edu_graph,
        "EDU_text_cat_idxs": edu_ids,
        "EDU_text_cat_attn": edu_attn,
        "EDU_attn": edu_node_attn,
        "EDU_index": edu_index,
    }


def get_encoder_hidden_with_prefix(model, input_ids, attention_mask, edu_batch):
    edu_embedding = model.get_EDU_embedding(
        edu_batch["EDU_graph"],
        edu_batch["EDU_text_cat_idxs"],
        edu_batch["EDU_text_cat_attn"],
        edu_batch["EDU_attn"],
        edu_batch["EDU_index"],
    )
    prefix = model.get_prefix(edu_embedding)

    encoder = model.model.get_encoder()
    encoder_outputs = encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        return_dict=True,
        prefix=prefix,
    )
    return encoder_outputs.last_hidden_state


def main():
    parser = argparse.ArgumentParser(description="Extract span-wise representations from prefix-injected T5 encoder")
    parser.add_argument("--config", type=str, default="./config/AAEC.json")
    parser.add_argument("--split", type=str, default="train", choices=["train", "dev", "test"])
    parser.add_argument("--max_samples", type=int, default=3)
    parser.add_argument("--max_seq_length", type=int, default=None)
    parser.add_argument("--checkpoint", type=str, default="", help="Path to pytorch_model.bin from your trained checkpoint")
    parser.add_argument("--output_dir", type=str, default="./results/span_representations")
    parser.add_argument("--tokenizer_cache", type=str, default=None, help="Path to cached tokenizer (optional, uses HF cache by default)")
    parser.add_argument("--offline", action="store_true", help="Use only locally cached files (no internet download)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    set_seed(config.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    max_seq_length = args.max_seq_length or config.get("max_seq_length", 1024)

    base_model = config.get("base_model", "t5").lower()
    if base_model == "t5":
        main_tok_name = config.get("t5_model_name", "t5-base")
    else:
        main_tok_name = config.get("model_name_or_path", "t5-base")

    # Load tokenizer with offline fallback
    try:
        tokenizer = AutoTokenizer.from_pretrained(main_tok_name, model_max_length=max_seq_length)
    except (ValueError, OSError) as e:
        print(f"⚠️  Cannot download tokenizer '{main_tok_name}': {str(e)[:100]}")
        print(f"   Trying with local_files_only=True (using cached version if available)...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(main_tok_name, model_max_length=max_seq_length, local_files_only=True)
        except Exception as e2:
            print(f"❌ Error: {e2}")
            raise
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.unk_token

    edu_tok_name = config.get(
        "t5_prefix_model_name",
        config.get("t5_model_name", config.get("bart_prefix_model_name", config.get("model_name_or_path", "t5-base"))),
    )
    
    # Load EDU tokenizer with offline fallback
    try:
        edu_tokenizer = AutoTokenizer.from_pretrained(edu_tok_name, model_max_length=max_seq_length)
    except (ValueError, OSError) as e:
        print(f"⚠️  Cannot download EDU tokenizer '{edu_tok_name}': {str(e)[:100]}")
        print(f"   Trying with local_files_only=True (using cached version if available)...")
        try:
            edu_tokenizer = AutoTokenizer.from_pretrained(edu_tok_name, model_max_length=max_seq_length, local_files_only=True)
        except Exception as e2:
            print(f"❌ Error: {e2}")
            raise
    if edu_tokenizer.pad_token is None:
        edu_tokenizer.pad_token = edu_tokenizer.eos_token if edu_tokenizer.eos_token is not None else edu_tokenizer.unk_token

    data_path = f"./data/AAEC/cleaned_data/data.{args.split}.json"
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    denim_config = SimpleNamespace(**config)
    model = EDUPrefixGenT5(denim_config, tokenizer).to(device)

    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state, strict=True)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print("No checkpoint provided. Using current initialized model weights.")

    model.eval()

    os.makedirs(args.output_dir, exist_ok=True)

    all_span_records = []
    preview_records = []
    
    print(f"\n{'='*80}")
    print(f"SPAN REPRESENTATION EXTRACTION")
    print(f"{'='*80}")
    print(f"Device: {device}")
    print(f"Model: EDUPrefixGenT5")
    print(f"Tokenizer: {main_tok_name}")
    print(f"Split: {args.split}")
    print(f"Samples to process: {min(args.max_samples, len(data))}")
    print(f"{'='*80}\n")

    with torch.no_grad():
        for sample_idx, sample in enumerate(data[: args.max_samples]):
            print(f"\n[SAMPLE {sample_idx}] essay_id={sample.get('essay_id')}, para_id={sample.get('para_id')}")
            clean_text, bpe_tokens, bpe_char_offsets = build_clean_text_and_token_char_offsets(sample["para_text"])
            print(f"  Text (first 100 chars): {clean_text[:100]}...")
            print(f"  Total BPE tokens: {len(bpe_tokens)}")

            enc = tokenizer(
                clean_text,
                return_tensors="pt",
                return_offsets_mapping=True,
                truncation=True,
                max_length=max_seq_length,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            offset_mapping = enc["offset_mapping"][0].tolist()
            print(f"  T5 tokenized: {input_ids.shape[1]} tokens")

            edu_batch = build_single_sample_edu_tensors(sample, edu_tokenizer, device)
            print(f"  EDU graph size: {edu_batch['EDU_graph'].shape}")
            
            encoder_hidden = get_encoder_hidden_with_prefix(model, input_ids, attention_mask, edu_batch)
            token_hidden = encoder_hidden[0]
            print(f"  ✓ Encoder hidden shape: {token_hidden.shape}")

            adu_spans = ast.literal_eval(sample["adu_spans"])
            ac_types = ast.literal_eval(sample["AC_types"])
            print(f"  Components to extract: {len(adu_spans)}")

            emb_layer = model.model.get_input_embeddings()

            for comp_idx, ((bpe_start, bpe_end), label) in enumerate(zip(adu_spans, ac_types)):
                if bpe_start < 0 or bpe_end >= len(bpe_char_offsets) or bpe_start > bpe_end:
                    print(f"    [{comp_idx}] SKIPPED (invalid span: {bpe_start}-{bpe_end})")
                    continue

                char_start = bpe_char_offsets[bpe_start][0]
                char_end = bpe_char_offsets[bpe_end][1]

                token_indices = find_overlapping_token_indices(offset_mapping, char_start, char_end)
                if not token_indices:
                    print(f"    [{comp_idx}] SKIPPED (no T5 tokens found for char span {char_start}-{char_end})")
                    continue

                span_start_tok = token_indices[0]
                span_end_tok = token_indices[-1]

                span_hidden = token_hidden[span_start_tok : span_end_tok + 1]
                span_repr_no_label = span_hidden.mean(dim=0)

                label_text = normalize_label_text(label)
                label_ids = tokenizer(label_text, add_special_tokens=False)["input_ids"]
                if len(label_ids) == 0:
                    label_ids = [tokenizer.unk_token_id]
                label_ids_t = torch.tensor(label_ids, dtype=torch.long, device=device)
                label_repr = emb_layer(label_ids_t).mean(dim=0)

                span_repr_with_label = torch.cat([span_repr_no_label, label_repr], dim=-1)
                
                print(f"    [{comp_idx}] ✓ Label='{label}' ({label_text}) | "
                      f"T5 tokens {span_start_tok}-{span_end_tok} ({span_end_tok - span_start_tok + 1} tokens) | "
                      f"repr: {span_repr_no_label.shape[0]}D (no label) + {label_repr.shape[0]}D (label) = {span_repr_with_label.shape[0]}D")

                rec = {
                    "sample_index": sample_idx,
                    "essay_id": sample.get("essay_id"),
                    "para_id": sample.get("para_id"),
                    "component_index": comp_idx,
                    "label": label,
                    "label_text": label_text,
                    "bpe_span": [int(bpe_start), int(bpe_end)],
                    "char_span": [int(char_start), int(char_end)],
                    "t5_token_span": [int(span_start_tok), int(span_end_tok)],
                    "t5_token_count": int(span_end_tok - span_start_tok + 1),
                    "repr_no_label": span_repr_no_label.detach().cpu(),
                    "repr_with_label": span_repr_with_label.detach().cpu(),
                }
                all_span_records.append(rec)

                preview_records.append(
                    {
                        "sample_index": sample_idx,
                        "component_index": comp_idx,
                        "label": label,
                        "bpe_span": [int(bpe_start), int(bpe_end)],
                        "t5_token_span": [int(span_start_tok), int(span_end_tok)],
                        "repr_no_label_shape": [int(span_repr_no_label.shape[0])],
                        "repr_with_label_shape": [int(span_repr_with_label.shape[0])],
                        "repr_no_label_norm": float(torch.norm(span_repr_no_label).item()),
                        "repr_with_label_norm": float(torch.norm(span_repr_with_label).item()),
                        "repr_no_label_head8": [float(x) for x in span_repr_no_label[:8].detach().cpu()],
                        "repr_with_label_head8": [float(x) for x in span_repr_with_label[:8].detach().cpu()],
                    }
                )

    preview_path = os.path.join(args.output_dir, f"{args.split}_span_repr_preview.json")
    tensor_path = os.path.join(args.output_dir, f"{args.split}_span_repr_tensors.pt")

    with open(preview_path, "w", encoding="utf-8") as f:
        json.dump(preview_records, f, indent=2)

    torch.save(all_span_records, tensor_path)

    print(f"\n{'='*80}")
    print(f"EXTRACTION COMPLETE")
    print(f"{'='*80}")
    print(f"Saved preview JSON: {preview_path}")
    print(f"Saved tensor records: {tensor_path}")
    print(f"Total components encoded: {len(all_span_records)}")
    print(f"{'='*80}\n")

    if preview_records:
        print("SAMPLE COMPONENT #0 (Full Details):")
        print("-" * 80)
        first_rec = preview_records[0]
        print(json.dumps(first_rec, indent=2))
        print("-" * 80)
        
        # Also get the full tensor data for sample 0
        if all_span_records:
            full_rec = all_span_records[0]
            print(f"\nFull tensor shapes for component #0:")
            print(f"  repr_no_label: {full_rec['repr_no_label'].shape}")
            print(f"  repr_with_label: {full_rec['repr_with_label'].shape}")
            print(f"  repr_no_label (first 16 values): {[f'{x:.6f}' for x in full_rec['repr_no_label'][:16].tolist()]}")
            print(f"  repr_with_label (first 16 values): {[f'{x:.6f}' for x in full_rec['repr_with_label'][:16].tolist()]}")
            print("-" * 80)


if __name__ == "__main__":
    main()
