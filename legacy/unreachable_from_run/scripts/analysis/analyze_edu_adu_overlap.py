#!/usr/bin/env python
import argparse
import ast
import json
import os
from collections import Counter, defaultdict


def safe_div(a, b):
    return (a / b) if b else 0.0


def bpe_token_to_piece(token):
    if token == "Ċ":
        return "\n"
    if token.startswith("Ġ"):
        return " " + token[1:]
    if token in {"<s>", "</s>", "<pad>"}:
        # Keep special markers out of alignment text.
        return ""
    return token


def build_char_offsets(tokens):
    offsets = []
    cursor = 0
    for tok in tokens:
        piece = bpe_token_to_piece(tok)
        start = cursor
        end = start + len(piece)
        offsets.append((start, end))
        cursor = end
    return offsets


def overlap_len(a_s, a_e, b_s, b_e):
    left = max(a_s, b_s)
    right = min(a_e, b_e)
    return max(0, right - left)


def normalize_adu_rel(rel):
    x = str(rel).strip().lower().replace("_", "-")
    if x == "support":
        return "support"
    if x in {"attack", "partial-attack"}:
        return "attack"
    return x


def adu_span_char_ranges(para_tokens, adu_spans):
    offs = build_char_offsets(para_tokens)
    out = []
    for s, e in adu_spans:
        if s < 0 or e < s or e >= len(offs):
            out.append((-1, -1))
            continue
        out.append((offs[s][0], offs[e][1]))
    return out


def edu_span_char_ranges(edu_tokens, edu_index):
    offs = build_char_offsets(edu_tokens)
    out = []
    for s, e in edu_index:
        if s < 0 or e < s or e >= len(offs):
            out.append((-1, -1))
            continue
        out.append((offs[s][0], offs[e][1]))
    return out


def map_adu_to_best_edu(adu_ranges, edu_ranges):
    adu_to_edu = {}
    adu_to_overlap = {}
    for ai, (a_s, a_e) in enumerate(adu_ranges):
        if a_s < 0:
            continue
        best_ei = None
        best_ov = 0
        for ei, (e_s, e_e) in enumerate(edu_ranges):
            if e_s < 0:
                continue
            ov = overlap_len(a_s, a_e, e_s, e_e)
            if ov > best_ov:
                best_ov = ov
                best_ei = ei
        if best_ei is not None and best_ov > 0:
            adu_to_edu[ai] = best_ei
            adu_to_overlap[ai] = best_ov
    return adu_to_edu, adu_to_overlap


def bucket_for_pair(edu_graph, src_edu, tgt_edu):
    # edu_graph expected shape: [B][N][N], B=3 buckets.
    n_buckets = len(edu_graph)
    vals = [float(edu_graph[b][src_edu][tgt_edu]) for b in range(n_buckets)]
    best_b = max(range(n_buckets), key=lambda i: vals[i])
    sorted_vals = sorted(vals, reverse=True)
    margin = sorted_vals[0] - sorted_vals[1] if len(sorted_vals) > 1 else sorted_vals[0]
    return best_b, vals[best_b], margin, vals


def load_split_records(data_dir, split):
    split_map = {
        "train": "data.train.json",
        "dev": "data.dev.json",
        "test": "data.test.json",
    }
    if split == "all":
        out = []
        for s in ["train", "dev", "test"]:
            p = os.path.join(data_dir, split_map[s])
            with open(p, "r", encoding="utf-8") as f:
                out.extend(json.load(f))
        return out

    p = os.path.join(data_dir, split_map[split])
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Analyze ADU relation overlap with EDU relation buckets")
    parser.add_argument("--data-dir", default="./data/AAEC/cleaned_data", type=str)
    parser.add_argument("--split", default="train", choices=["train", "dev", "test", "all"])
    parser.add_argument("--min-margin", default=0.0, type=float,
                        help="Optional confidence filter on top1-top2 bucket margin")
    parser.add_argument("--min-weight", default=0.0, type=float,
                        help="Optional confidence filter on winning bucket score")
    parser.add_argument("--out", default="", type=str,
                        help="Output JSON path (default: ./results/edu_adu_overlap_<split>.json)")
    args = parser.parse_args()

    rows = load_split_records(args.data_dir, args.split)

    total_samples = len(rows)
    total_adu_arcs = 0
    mapped_adu_arcs = 0

    rel_bucket_counts = defaultdict(Counter)   # rel -> bucket
    bucket_rel_counts = defaultdict(Counter)   # bucket -> rel

    bucket_weight_sum = Counter()
    bucket_margin_sum = Counter()
    bucket_count = Counter()

    # Negatives: mapped EDU pairs that are not ADU positive arcs.
    neg_bucket_counts = Counter()
    pos_bucket_counts = Counter()

    dropped_by_margin = 0
    dropped_by_weight = 0

    for row in rows:
        para_tokens = str(row["para_text"]).split()
        edu_tokens = list(row["EDU_text_cat"])

        adu_spans = ast.literal_eval(row["adu_spans"])
        ar_pairs = ast.literal_eval(row["AR_pairs"])
        ar_types = ast.literal_eval(row["AR_types"])
        edu_graph = row["EDU_graph"]
        edu_index = row["EDU_index"]

        adu_ranges = adu_span_char_ranges(para_tokens, adu_spans)
        edu_ranges = edu_span_char_ranges(edu_tokens, edu_index)

        adu_to_edu, _ = map_adu_to_best_edu(adu_ranges, edu_ranges)

        pos_edu_pairs = set()
        for (tgt_adu, src_adu), rel in zip(ar_pairs, ar_types):
            total_adu_arcs += 1
            rel_n = normalize_adu_rel(rel)

            if src_adu not in adu_to_edu or tgt_adu not in adu_to_edu:
                continue

            src_edu = adu_to_edu[src_adu]
            tgt_edu = adu_to_edu[tgt_adu]
            if src_edu == tgt_edu:
                continue

            b, win_w, margin, _ = bucket_for_pair(edu_graph, src_edu, tgt_edu)

            if margin < float(args.min_margin):
                dropped_by_margin += 1
                continue
            if win_w < float(args.min_weight):
                dropped_by_weight += 1
                continue

            mapped_adu_arcs += 1
            rel_bucket_counts[rel_n][b] += 1
            bucket_rel_counts[b][rel_n] += 1
            bucket_weight_sum[b] += win_w
            bucket_margin_sum[b] += margin
            bucket_count[b] += 1
            pos_bucket_counts[b] += 1
            pos_edu_pairs.add((src_edu, tgt_edu))

        # Build a coarse negative pool from ADU-covered EDU nodes.
        mapped_edus = sorted(set(adu_to_edu.values()))
        for s in mapped_edus:
            for t in mapped_edus:
                if s == t:
                    continue
                if (s, t) in pos_edu_pairs:
                    continue
                b, _, _, _ = bucket_for_pair(edu_graph, s, t)
                neg_bucket_counts[b] += 1

    rel_labels = sorted(rel_bucket_counts.keys())
    all_buckets = sorted(set(list(bucket_rel_counts.keys()) + list(neg_bucket_counts.keys()) + list(pos_bucket_counts.keys())))

    summary = {
        "split": args.split,
        "samples": total_samples,
        "total_adu_arcs": total_adu_arcs,
        "mapped_adu_arcs_after_filters": mapped_adu_arcs,
        "mapping_rate": safe_div(mapped_adu_arcs, total_adu_arcs),
        "filters": {
            "min_margin": args.min_margin,
            "min_weight": args.min_weight,
            "dropped_by_margin": dropped_by_margin,
            "dropped_by_weight": dropped_by_weight,
        },
        "rel_to_bucket_counts": {
            rel: {str(b): int(rel_bucket_counts[rel][b]) for b in all_buckets}
            for rel in rel_labels
        },
        "bucket_to_rel_counts": {
            str(b): {rel: int(bucket_rel_counts[b][rel]) for rel in rel_labels}
            for b in all_buckets
        },
        "bucket_avg_win_weight": {
            str(b): safe_div(bucket_weight_sum[b], bucket_count[b])
            for b in all_buckets
        },
        "bucket_avg_margin": {
            str(b): safe_div(bucket_margin_sum[b], bucket_count[b])
            for b in all_buckets
        },
        "positive_bucket_counts": {str(b): int(pos_bucket_counts[b]) for b in all_buckets},
        "negative_bucket_counts": {str(b): int(neg_bucket_counts[b]) for b in all_buckets},
        "bucket_pos_neg_lift": {
            str(b): safe_div(
                safe_div(pos_bucket_counts[b], sum(pos_bucket_counts.values())),
                safe_div(neg_bucket_counts[b], sum(neg_bucket_counts.values()))
            )
            for b in all_buckets
        },
    }

    # Suggest a bucket->ADU-relation mapping by maximum precision per bucket.
    suggested = {}
    for b in all_buckets:
        rel_counts = bucket_rel_counts[b]
        if not rel_counts:
            continue
        best_rel, best_cnt = max(rel_counts.items(), key=lambda kv: kv[1])
        total_b = sum(rel_counts.values())
        suggested[str(b)] = {
            "best_relation": best_rel,
            "precision_within_bucket": safe_div(best_cnt, total_b),
            "support": int(total_b),
        }
    summary["suggested_bucket_mapping"] = suggested

    out_path = args.out.strip()
    if not out_path:
        out_path = f"./results/edu_adu_overlap_{args.split}.json"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    txt_path = out_path.replace(".json", ".txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("ADU-EDU Overlap Analysis\n")
        f.write(f"split={summary['split']} samples={summary['samples']}\n")
        f.write(
            f"mapped_adu_arcs={summary['mapped_adu_arcs_after_filters']}/{summary['total_adu_arcs']} "
            f"rate={summary['mapping_rate']:.4f}\n"
        )
        f.write("\nRel -> bucket counts\n")
        for rel in rel_labels:
            f.write(f"  {rel}: {summary['rel_to_bucket_counts'][rel]}\n")

        f.write("\nBucket -> rel counts\n")
        for b in all_buckets:
            f.write(f"  bucket {b}: {summary['bucket_to_rel_counts'][str(b)]}\n")

        f.write("\nBucket quality\n")
        for b in all_buckets:
            f.write(
                f"  bucket {b}: avg_win_weight={summary['bucket_avg_win_weight'][str(b)]:.4f}, "
                f"avg_margin={summary['bucket_avg_margin'][str(b)]:.4f}, "
                f"lift={summary['bucket_pos_neg_lift'][str(b)]:.4f}\n"
            )

        f.write("\nSuggested bucket mapping\n")
        for b, item in summary["suggested_bucket_mapping"].items():
            f.write(f"  bucket {b} -> {item['best_relation']} (precision={item['precision_within_bucket']:.4f}, n={item['support']})\n")

    print(f"Saved JSON: {out_path}")
    print(f"Saved TXT : {txt_path}")


if __name__ == "__main__":
    main()
