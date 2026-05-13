#!/usr/bin/env python
import argparse
import ast
import json
import os
import re
from collections import Counter, defaultdict


# Matches the 18-logit order used by discourse_graph/reduced_graph_processor.py.
RST_LABELS = [
    "Attribution", "Background", "Cause", "Comparison", "Condition", "Contrast",
    "Elaboration", "Enablement", "Evaluation", "Explanation", "Joint",
    "Manner-Means", "Same-Unit", "Summary", "Temporal", "TextualOrganization",
    "Topic-Change", "Topic-Comment"
]


NODE_RE = re.compile(r"\(([^)]+)\)")


def safe_div(a, b):
    return (a / b) if b else 0.0


def bpe_token_to_piece(token):
    if token == "\u010a":
        return "\n"
    if token.startswith("\u0120"):
        return " " + token[1:]
    if token in {"<s>", "</s>", "<pad>"}:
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


def parse_tree(tree_str):
    """Parse tuples like (1:Satellite=Background:1,2:Nucleus=span:7)."""
    rels = []
    for item in NODE_RE.findall(tree_str):
        sub_items = item.split(",")
        chips = []
        for sub_item in sub_items:
            parts = re.split(r"[:=]", sub_item)
            chips.append(tuple(parts))
        if len(chips) == 2:
            rels.append((chips[0], chips[1]))
    return rels


def build_edu_spans(input_tokens, segmentation_pred):
    spans = []
    start = 0
    for end in segmentation_pred:
        spans.append((start, end))
        start = end + 1
    if start < len(input_tokens):
        spans.append((start, len(input_tokens) - 1))
    return spans


def token_spans_to_char_ranges(tokens, spans):
    offs = build_char_offsets(tokens)
    out = []
    for s, e in spans:
        if s < 0 or e < s or e >= len(offs):
            out.append((-1, -1))
            continue
        out.append((offs[s][0], offs[e][1]))
    return out


def map_adu_to_best_edu(adu_ranges, edu_ranges):
    adu_to_edu = {}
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
    return adu_to_edu


def build_pair_relation_scores(tree_parsing_pred, all_relation_logits, n_edus):
    """
    Build pairwise relation-score matrix: rel_scores[rel_id][src_edu][tgt_edu].
    Following get_EDU_merge_logits logic, each tree relation contributes its
    18-way logits to all EDU pairs in the relation span product (both directions).
    """
    rel_scores = [[[0.0 for _ in range(n_edus)] for _ in range(n_edus)] for _ in range(len(RST_LABELS))]

    if not tree_parsing_pred:
        return rel_scores

    tree = tree_parsing_pred[0]
    parsed = parse_tree(tree)
    for k, (chip1, chip2) in enumerate(parsed):
        if k >= len(all_relation_logits):
            break
        logits = all_relation_logits[k]
        if len(logits) != len(RST_LABELS):
            # Skip malformed rows.
            continue

        s1 = int(chip1[0]) - 1
        e1 = int(chip1[3]) - 1
        s2 = int(chip2[0]) - 1
        e2 = int(chip2[3]) - 1

        s1 = max(0, min(s1, n_edus - 1))
        e1 = max(0, min(e1, n_edus - 1))
        s2 = max(0, min(s2, n_edus - 1))
        e2 = max(0, min(e2, n_edus - 1))

        for i in range(s1, e1 + 1):
            for j in range(s2, e2 + 1):
                for ridx in range(len(RST_LABELS)):
                    rel_scores[ridx][i][j] += float(logits[ridx])
                    rel_scores[ridx][j][i] += float(logits[ridx])

    return rel_scores


def suggest_three_buckets(rel_stats, min_count, attack_lift_th, support_precision_th):
    attack_bucket = []
    support_bucket = []
    neutral_bucket = []

    for label in RST_LABELS:
        st = rel_stats[label]
        n = st["hard_total"]
        if n < min_count:
            neutral_bucket.append(label)
            continue

        if st["attack_lift"] >= attack_lift_th and st["attack_precision"] >= 0.30:
            attack_bucket.append(label)
        elif st["support_precision"] >= support_precision_th:
            support_bucket.append(label)
        else:
            neutral_bucket.append(label)

    return {
        "attack_bucket": attack_bucket,
        "support_bucket": support_bucket,
        "neutral_bucket": neutral_bucket,
    }


def main():
    parser = argparse.ArgumentParser(description="Recommend EDU relation buckets from ADU overlap")
    parser.add_argument("--aaec-dir", default="./data/AAEC", type=str)
    parser.add_argument("--split", default="train", choices=["train", "dev", "test"])
    parser.add_argument("--min-margin", default=0.0, type=float,
                        help="Ignore ADU arcs where top1-top2 rel score margin is below this")
    parser.add_argument("--min-top-score", default=0.0, type=float,
                        help="Ignore ADU arcs where top relation score is below this")
    parser.add_argument("--min-count-for-assign", default=20, type=int,
                        help="Min hard-count support for assigning a relation to attack/support buckets")
    parser.add_argument("--attack-lift-th", default=1.3, type=float,
                        help="Threshold on attack_lift for attack-bucket assignment")
    parser.add_argument("--support-precision-th", default=0.8, type=float,
                        help="Threshold on support precision for support-bucket assignment")
    parser.add_argument("--out", default="", type=str)
    args = parser.parse_args()

    aaec_path = os.path.join(args.aaec_dir, f"aaec_{args.split}.json")
    rst_path = os.path.join(args.aaec_dir, f"aaec_RST_logits_{args.split}.json")

    with open(aaec_path, "r", encoding="utf-8") as f:
        aaec_rows = json.load(f)
    with open(rst_path, "r", encoding="utf-8") as f:
        rst_rows = json.load(f)

    if len(aaec_rows) != len(rst_rows):
        raise ValueError(f"Row count mismatch: {len(aaec_rows)} vs {len(rst_rows)}")

    rel_hard_counts = {lbl: Counter() for lbl in RST_LABELS}
    rel_soft_mass = {lbl: Counter() for lbl in RST_LABELS}

    dropped_by_margin = 0
    dropped_by_top_score = 0
    total_adu_arcs = 0
    mapped_adu_arcs = 0

    for row, rst in zip(aaec_rows, rst_rows):
        para_tokens = str(row["para_text"]).split()
        edu_tokens = rst["input_sentences"]
        edu_spans = build_edu_spans(edu_tokens, rst["all_segmentation_pred"])

        adu_spans = ast.literal_eval(row["adu_spans"])
        ar_pairs = ast.literal_eval(row["AR_pairs"])
        ar_types = ast.literal_eval(row["AR_types"])

        para_char_ranges = token_spans_to_char_ranges(para_tokens, adu_spans)
        edu_char_ranges = token_spans_to_char_ranges(edu_tokens, edu_spans)
        adu_to_edu = map_adu_to_best_edu(para_char_ranges, edu_char_ranges)

        rel_scores = build_pair_relation_scores(
            rst.get("all_tree_parsing_pred", []),
            rst.get("all_relation_logits", []),
            len(edu_spans),
        )

        for (tgt_adu, src_adu), rel in zip(ar_pairs, ar_types):
            total_adu_arcs += 1
            adu_rel = normalize_adu_rel(rel)
            if adu_rel not in {"support", "attack"}:
                continue

            if src_adu not in adu_to_edu or tgt_adu not in adu_to_edu:
                continue
            src_edu = adu_to_edu[src_adu]
            tgt_edu = adu_to_edu[tgt_adu]
            if src_edu == tgt_edu:
                continue

            scores = [rel_scores[r][src_edu][tgt_edu] for r in range(len(RST_LABELS))]
            best_idx = max(range(len(scores)), key=lambda i: scores[i])
            top_score = scores[best_idx]
            sorted_scores = sorted(scores, reverse=True)
            margin = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else sorted_scores[0]

            if margin < float(args.min_margin):
                dropped_by_margin += 1
                continue
            if top_score < float(args.min_top_score):
                dropped_by_top_score += 1
                continue

            mapped_adu_arcs += 1
            best_label = RST_LABELS[best_idx]
            rel_hard_counts[best_label][adu_rel] += 1

            pos_scores = [max(0.0, s) for s in scores]
            norm = sum(pos_scores)
            if norm > 0:
                for idx, s in enumerate(pos_scores):
                    rel_soft_mass[RST_LABELS[idx]][adu_rel] += s / norm

    total_attack = sum(rel_hard_counts[l]["attack"] for l in RST_LABELS)
    total_support = sum(rel_hard_counts[l]["support"] for l in RST_LABELS)

    rel_stats = {}
    for label in RST_LABELS:
        a = rel_hard_counts[label]["attack"]
        s = rel_hard_counts[label]["support"]
        n = a + s

        attack_precision = safe_div(a, n)
        support_precision = safe_div(s, n)

        attack_share = safe_div(a, total_attack)
        support_share = safe_div(s, total_support)
        attack_lift = safe_div(attack_share, support_share)

        rel_stats[label] = {
            "hard_attack": int(a),
            "hard_support": int(s),
            "hard_total": int(n),
            "soft_attack_mass": float(rel_soft_mass[label]["attack"]),
            "soft_support_mass": float(rel_soft_mass[label]["support"]),
            "attack_precision": attack_precision,
            "support_precision": support_precision,
            "attack_share": attack_share,
            "support_share": support_share,
            "attack_lift": attack_lift,
        }

    suggested = suggest_three_buckets(
        rel_stats,
        min_count=int(args.min_count_for_assign),
        attack_lift_th=float(args.attack_lift_th),
        support_precision_th=float(args.support_precision_th),
    )

    # For direct use in get_EDU_merge_logits relation_mapping (label -> index).
    label_to_idx = {lbl: idx for idx, lbl in enumerate(RST_LABELS)}
    suggested_index_mapping = {
        "attack_bucket_indices": [label_to_idx[x] for x in suggested["attack_bucket"]],
        "support_bucket_indices": [label_to_idx[x] for x in suggested["support_bucket"]],
        "neutral_bucket_indices": [label_to_idx[x] for x in suggested["neutral_bucket"]],
    }

    summary = {
        "split": args.split,
        "samples": len(aaec_rows),
        "total_adu_arcs": total_adu_arcs,
        "mapped_adu_arcs_after_filters": mapped_adu_arcs,
        "mapping_rate": safe_div(mapped_adu_arcs, total_adu_arcs),
        "filters": {
            "min_margin": args.min_margin,
            "min_top_score": args.min_top_score,
            "dropped_by_margin": dropped_by_margin,
            "dropped_by_top_score": dropped_by_top_score,
        },
        "label_stats": rel_stats,
        "suggested_label_buckets": suggested,
        "suggested_index_buckets": suggested_index_mapping,
        "rst_label_order": RST_LABELS,
    }

    out_path = args.out.strip()
    if not out_path:
        out_path = f"./results/rst_bucket_overlap_{args.split}.json"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    txt_path = out_path.replace(".json", ".txt")
    rows = sorted(
        [(lbl, rel_stats[lbl]) for lbl in RST_LABELS],
        key=lambda x: (x[1]["attack_lift"], x[1]["hard_total"]),
        reverse=True,
    )

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("RST label -> ADU relation overlap\n")
        f.write(f"split={summary['split']} samples={summary['samples']}\n")
        f.write(
            f"mapped_adu_arcs={summary['mapped_adu_arcs_after_filters']}/{summary['total_adu_arcs']} "
            f"rate={summary['mapping_rate']:.4f}\n\n"
        )
        f.write("Per-label stats (sorted by attack_lift)\n")
        for lbl, st in rows:
            f.write(
                f"{lbl:18s} | n={st['hard_total']:4d} "
                f"atk={st['hard_attack']:4d} sup={st['hard_support']:4d} "
                f"atk_prec={st['attack_precision']:.3f} sup_prec={st['support_precision']:.3f} "
                f"atk_lift={st['attack_lift']:.3f}\n"
            )

        f.write("\nSuggested buckets (labels)\n")
        f.write(f"attack_bucket : {suggested['attack_bucket']}\n")
        f.write(f"support_bucket: {suggested['support_bucket']}\n")
        f.write(f"neutral_bucket: {suggested['neutral_bucket']}\n")

        f.write("\nSuggested buckets (indices in RST_LABELS order)\n")
        f.write(f"attack_bucket_indices : {suggested_index_mapping['attack_bucket_indices']}\n")
        f.write(f"support_bucket_indices: {suggested_index_mapping['support_bucket_indices']}\n")
        f.write(f"neutral_bucket_indices: {suggested_index_mapping['neutral_bucket_indices']}\n")

    print(f"Saved JSON: {out_path}")
    print(f"Saved TXT : {txt_path}")


if __name__ == "__main__":
    main()
