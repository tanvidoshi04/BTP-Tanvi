#!/usr/bin/env python
import argparse
import json
import os
from collections import Counter, defaultdict
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from models.data import AAECNew, normalize_relation_label, bpe_token_to_piece
from models.model import EDUPrefixGenT5


def safe_div(num, den):
    return (num / den) if den > 0 else 0.0


def rel_id_to_name(rel_id, rel_num_classes):
    # This follows current data pipeline behavior.
    # rel_num_classes=2 => support=0, attack=1
    # rel_num_classes>=3 => support=0, attack=1, no-rel=last
    if rel_id == 0:
        return "support"
    if rel_id == 1:
        return "attack"
    if rel_num_classes >= 3 and rel_id == rel_num_classes - 1:
        return "no-rel"
    return f"class-{rel_id}"


def span_text_from_bpe_tokens(bpe_tokens, span):
    start, end = span
    tokens = bpe_tokens[start:end + 1]
    return "".join(bpe_token_to_piece(t) for t in tokens).strip()


def format_arc(src_idx, tgt_idx, rel_name):
    return f"{src_idx}->{tgt_idx} ({rel_name})"


def build_distance_bucket(src, tgt):
    d = abs(src - tgt)
    if d == 1:
        return "1"
    if d == 2:
        return "2"
    if d == 3:
        return "3"
    return "4+"


def main():
    parser = argparse.ArgumentParser(description="Qualitative analysis for biaffine relation-only outputs")
    parser.add_argument("--config", type=str, default="./config/AAEC.json")
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "dev", "test"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--arc-threshold", type=float, default=0.5)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means all")
    parser.add_argument("--top-k-errors", type=int, default=30)
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--strict", type=lambda x: x.lower() == "true", default=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    config["use_biaffine_relation_head"] = True
    config["relation_only_mode"] = True

    rel_num_classes = int(config.get("rel_num_classes", 2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    main_tok_name = config.get("t5_model_name", "t5-base")
    tokenizer = AutoTokenizer.from_pretrained(main_tok_name, model_max_length=config.get("max_seq_length", 1024))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.unk_token
    edu_tok_name = config.get("t5_prefix_model_name", main_tok_name)
    edu_tokenizer = AutoTokenizer.from_pretrained(edu_tok_name, model_max_length=config.get("max_seq_length", 1024))

    split_file = {
        "train": "./data/AAEC/cleaned_data/data.train.json",
        "dev": "./data/AAEC/cleaned_data/data.dev.json",
        "test": "./data/AAEC/cleaned_data/data.test.json",
    }[args.split]

    with open(split_file, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    dataset = AAECNew(config, tokenizer, args.split, split_data, edu_tokenizer=edu_tokenizer)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=dataset.collate_fn)

    model_cfg = SimpleNamespace(**config)
    model = EDUPrefixGenT5(model_cfg, tokenizer).to(device)
    state_path = os.path.join(args.checkpoint_dir, "pytorch_model.bin")
    model.load_state_dict(torch.load(state_path, map_location=device), strict=args.strict)
    model.eval()

    sample_reports = []
    error_counter = Counter()

    arc_tp = arc_fp = arc_fn = 0
    rev_arc_tp = rev_arc_fp = rev_arc_fn = 0
    labeled_tp = labeled_fp = labeled_fn = 0
    rel_correct = rel_total = 0

    class_tp = [0] * rel_num_classes
    class_fp = [0] * rel_num_classes
    class_fn = [0] * rel_num_classes
    pred_arc_rel_counts = [0] * rel_num_classes
    gold_arc_rel_counts = [0] * rel_num_classes
    pred_arc_gold_label_counts = [0] * rel_num_classes
    pred_arc_spurious_count = 0

    distance_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    sample_idx_global = 0

    with torch.no_grad():
        for batch in dataloader:
            if args.max_samples > 0 and sample_idx_global >= args.max_samples:
                break

            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            out = model(**batch)

            arc_logits = out.get("arc_logits")
            rel_logits = out.get("rel_logits")
            if arc_logits is None or rel_logits is None:
                raise RuntimeError("Missing arc_logits/rel_logits in model output.")

            arc_pred = (torch.sigmoid(arc_logits) > args.arc_threshold)
            rel_pred = rel_logits.argmax(dim=-1)

            pair_mask = batch["biaffine_pair_mask"].bool()
            rel_mask = batch["biaffine_rel_mask"].bool()
            arc_gold = batch["biaffine_arc_target"].bool()
            rel_gold = batch["biaffine_rel_target"].long()

            bsz = arc_pred.size(0)
            for b in range(bsz):
                if args.max_samples > 0 and sample_idx_global >= args.max_samples:
                    break

                sample = dataset.data[sample_idx_global]
                bpe_tokens = sample["bpe_tokens"]
                gold_spans = sample["gold_adu_spans"]

                span_texts = []
                for si, span in enumerate(gold_spans):
                    span_texts.append((si, span, span_text_from_bpe_tokens(bpe_tokens, span)))

                valid_pairs = pair_mask[b]
                gold_arcs_b = arc_gold[b]
                pred_arcs_b = arc_pred[b]
                rel_gold_b = rel_gold[b]
                rel_pred_b = rel_pred[b]

                gold_set = set()
                pred_set = set()

                n_spans = int(batch["biaffine_span_mask"][b].sum().item())
                for s in range(n_spans):
                    for t in range(n_spans):
                        if s == t:
                            continue
                        if not bool(valid_pairs[s, t].item()):
                            continue
                        if bool(gold_arcs_b[s, t].item()):
                            gid = int(rel_gold_b[s, t].item())
                            gold_set.add((s, t, gid))
                            if 0 <= gid < rel_num_classes:
                                gold_arc_rel_counts[gid] += 1
                        if bool(pred_arcs_b[s, t].item()):
                            pid = int(rel_pred_b[s, t].item())
                            pred_set.add((s, t, pid))
                            if 0 <= pid < rel_num_classes:
                                pred_arc_rel_counts[pid] += 1

                gold_pairs = {(s, t) for (s, t, _) in gold_set}
                pred_pairs = {(s, t) for (s, t, _) in pred_set}

                gold_pair_to_rel = {(s, t): r for (s, t, r) in gold_set}
                for (s, t) in pred_pairs:
                    if (s, t) in gold_pair_to_rel:
                        gid = gold_pair_to_rel[(s, t)]
                        if 0 <= gid < rel_num_classes:
                            pred_arc_gold_label_counts[gid] += 1
                    else:
                        pred_arc_spurious_count += 1

                tp_pairs = gold_pairs & pred_pairs
                fp_pairs = pred_pairs - gold_pairs
                fn_pairs = gold_pairs - pred_pairs

                arc_tp += len(tp_pairs)
                arc_fp += len(fp_pairs)
                arc_fn += len(fn_pairs)

                labeled_tp += len(gold_set & pred_set)
                labeled_fp += len(pred_set - gold_set)
                labeled_fn += len(gold_set - pred_set)

                # Reversed-direction diagnostic:
                # Treat each predicted edge (s->t) as (t->s) and recompute arc metrics.
                rev_pred_pairs = {(t, s) for (s, t) in pred_pairs}
                rev_tp_pairs = gold_pairs & rev_pred_pairs
                rev_fp_pairs = rev_pred_pairs - gold_pairs
                rev_fn_pairs = gold_pairs - rev_pred_pairs

                rev_arc_tp += len(rev_tp_pairs)
                rev_arc_fp += len(rev_fp_pairs)
                rev_arc_fn += len(rev_fn_pairs)

                for (s, t) in tp_pairs:
                    distance_stats[build_distance_bucket(s, t)]["tp"] += 1
                for (s, t) in fp_pairs:
                    distance_stats[build_distance_bucket(s, t)]["fp"] += 1
                for (s, t) in fn_pairs:
                    distance_stats[build_distance_bucket(s, t)]["fn"] += 1

                rel_mask_b = rel_mask[b]
                rel_correct += int(((rel_pred_b == rel_gold_b) & rel_mask_b).sum().item())
                rel_total += int(rel_mask_b.sum().item())

                for cls_id in range(rel_num_classes):
                    pred_c = rel_pred_b == cls_id
                    gold_c = rel_gold_b == cls_id
                    class_tp[cls_id] += int(((pred_c & gold_c) & rel_mask_b).sum().item())
                    class_fp[cls_id] += int(((pred_c & (~gold_c)) & rel_mask_b).sum().item())
                    class_fn[cls_id] += int((((~pred_c) & gold_c) & rel_mask_b).sum().item())

                # Human-readable per-sample report
                gold_lines = sorted([format_arc(s, t, rel_id_to_name(r, rel_num_classes)) for (s, t, r) in gold_set])
                pred_lines = sorted([format_arc(s, t, rel_id_to_name(r, rel_num_classes)) for (s, t, r) in pred_set])

                missed = []
                for (s, t, r) in gold_set:
                    if (s, t) not in pred_pairs:
                        missed.append(format_arc(s, t, rel_id_to_name(r, rel_num_classes)))

                spurious = []
                for (s, t, r) in pred_set:
                    if (s, t) not in gold_pairs:
                        spurious.append(format_arc(s, t, rel_id_to_name(r, rel_num_classes)))

                wrong_type = []
                pred_pair_to_rel = {(s, t): r for (s, t, r) in pred_set}
                for p in sorted(tp_pairs):
                    gr = gold_pair_to_rel[p]
                    pr = pred_pair_to_rel[p]
                    if gr != pr:
                        wrong_type.append(
                            f"{p[0]}->{p[1]} (gold={rel_id_to_name(gr, rel_num_classes)}, pred={rel_id_to_name(pr, rel_num_classes)})"
                        )
                        error_counter[(rel_id_to_name(gr, rel_num_classes), rel_id_to_name(pr, rel_num_classes))] += 1

                sample_reports.append({
                    "sample_index": sample_idx_global,
                    "text": sample["input"],
                    "spans": span_texts,
                    "gold": gold_lines,
                    "pred": pred_lines,
                    "missed": sorted(missed),
                    "spurious": sorted(spurious),
                    "wrong_type": sorted(wrong_type),
                    "num_gold": len(gold_set),
                    "num_pred": len(pred_set),
                })

                sample_idx_global += 1

    arc_p = safe_div(arc_tp, arc_tp + arc_fp)
    arc_r = safe_div(arc_tp, arc_tp + arc_fn)
    arc_f1 = safe_div(2 * arc_p * arc_r, arc_p + arc_r)

    labeled_p = safe_div(labeled_tp, labeled_tp + labeled_fp)
    labeled_r = safe_div(labeled_tp, labeled_tp + labeled_fn)
    labeled_f1 = safe_div(2 * labeled_p * labeled_r, labeled_p + labeled_r)

    rev_arc_p = safe_div(rev_arc_tp, rev_arc_tp + rev_arc_fp)
    rev_arc_r = safe_div(rev_arc_tp, rev_arc_tp + rev_arc_fn)
    rev_arc_f1 = safe_div(2 * rev_arc_p * rev_arc_r, rev_arc_p + rev_arc_r)

    rel_acc = safe_div(rel_correct, rel_total)

    per_class = []
    macro_f1_vals = []
    for cls_id in range(rel_num_classes):
        p = safe_div(class_tp[cls_id], class_tp[cls_id] + class_fp[cls_id])
        r = safe_div(class_tp[cls_id], class_tp[cls_id] + class_fn[cls_id])
        f1 = safe_div(2 * p * r, p + r)
        macro_f1_vals.append(f1)
        per_class.append({
            "class_id": cls_id,
            "class_name": rel_id_to_name(cls_id, rel_num_classes),
            "precision": p,
            "recall": r,
            "f1": f1,
            "tp": class_tp[cls_id],
            "fp": class_fp[cls_id],
            "fn": class_fn[cls_id],
        })

    rel_macro_f1 = sum(macro_f1_vals) / max(1, len(macro_f1_vals))

    pred_arc_rel_count_map = {
        rel_id_to_name(i, rel_num_classes): int(pred_arc_rel_counts[i])
        for i in range(rel_num_classes)
    }
    gold_arc_rel_count_map = {
        rel_id_to_name(i, rel_num_classes): int(gold_arc_rel_counts[i])
        for i in range(rel_num_classes)
    }
    pred_arc_gold_label_count_map = {
        rel_id_to_name(i, rel_num_classes): int(pred_arc_gold_label_counts[i])
        for i in range(rel_num_classes)
    }

    # Most informative samples: highest number of mistakes
    ranked_reports = sorted(
        sample_reports,
        key=lambda x: (len(x["missed"]) + len(x["spurious"]) + len(x["wrong_type"])),
        reverse=True,
    )

    out_path = args.output
    if not out_path:
        out_path = os.path.join(args.checkpoint_dir, f"qualitative_{args.split}.txt")

    summary_json = os.path.join(args.checkpoint_dir, f"qualitative_{args.split}.json")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("Biaffine Relation-Only Qualitative Analysis\n")
        f.write("=" * 90 + "\n")
        f.write(f"Checkpoint: {args.checkpoint_dir}\n")
        f.write(f"Split: {args.split}\n")
        f.write(f"Samples analyzed: {len(sample_reports)}\n")
        f.write(f"Arc threshold: {args.arc_threshold}\n\n")

        f.write("Overall Metrics\n")
        f.write("-" * 90 + "\n")
        f.write(f"arc_precision: {arc_p:.6f}\n")
        f.write(f"arc_recall:    {arc_r:.6f}\n")
        f.write(f"arc_f1:        {arc_f1:.6f}\n")
        f.write(f"labeled_edge_precision: {labeled_p:.6f}\n")
        f.write(f"labeled_edge_recall:    {labeled_r:.6f}\n")
        f.write(f"labeled_edge_f1:        {labeled_f1:.6f}\n")
        f.write("\n")
        f.write("Reversed-Direction Diagnostic\n")
        f.write("-" * 90 + "\n")
        f.write(f"rev_arc_precision: {rev_arc_p:.6f}\n")
        f.write(f"rev_arc_recall:    {rev_arc_r:.6f}\n")
        f.write(f"rev_arc_f1:        {rev_arc_f1:.6f}\n")
        if rev_arc_f1 - arc_f1 > 0.05:
            f.write("direction_warning: reversed direction is substantially better; check src/tgt convention.\n")
        else:
            f.write("direction_warning: no strong evidence of global direction inversion.\n")
        f.write("\n")
        f.write(f"rel_acc:       {rel_acc:.6f}\n")
        f.write(f"rel_macro_f1:  {rel_macro_f1:.6f}\n\n")

        f.write("Per-Class Relation Metrics\n")
        f.write("-" * 90 + "\n")
        for row in per_class:
            f.write(
                f"{row['class_name']} (id={row['class_id']}): "
                f"P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1']:.4f} "
                f"TP={row['tp']} FP={row['fp']} FN={row['fn']}\n"
            )
        f.write("\n")

        f.write("Arc Label Distribution (on predicted/gold arcs)\n")
        f.write("-" * 90 + "\n")
        pred_total = sum(pred_arc_rel_counts)
        gold_total = sum(gold_arc_rel_counts)
        for cls_id in range(rel_num_classes):
            cls_name = rel_id_to_name(cls_id, rel_num_classes)
            pred_c = pred_arc_rel_count_map[cls_name]
            gold_c = gold_arc_rel_count_map[cls_name]
            pred_ratio = safe_div(pred_c, pred_total)
            gold_ratio = safe_div(gold_c, gold_total)
            f.write(
                f"{cls_name}: pred_count={pred_c} pred_ratio={pred_ratio:.4f} "
                f"gold_count={gold_c} gold_ratio={gold_ratio:.4f}\n"
            )
        f.write("\n")

        f.write("Gold Label Breakdown Of Predicted Arcs\n")
        f.write("-" * 90 + "\n")
        pred_total_links = sum(pred_arc_rel_counts)
        matched_total = sum(pred_arc_gold_label_counts)
        for cls_id in range(rel_num_classes):
            cls_name = rel_id_to_name(cls_id, rel_num_classes)
            c = pred_arc_gold_label_count_map[cls_name]
            ratio_all_pred = safe_div(c, pred_total_links)
            ratio_on_matched = safe_div(c, matched_total)
            f.write(
                f"gold_{cls_name}_on_pred_arcs: count={c} "
                f"ratio_over_all_pred_arcs={ratio_all_pred:.4f} "
                f"ratio_over_matched_pred_arcs={ratio_on_matched:.4f}\n"
            )
        f.write(
            f"spurious_pred_arcs: count={pred_arc_spurious_count} "
            f"ratio_over_all_pred_arcs={safe_div(pred_arc_spurious_count, pred_total_links):.4f}\n"
        )
        f.write("\n")

        f.write("Arc Distance Buckets\n")
        f.write("-" * 90 + "\n")
        for bucket in ["1", "2", "3", "4+"]:
            st = distance_stats[bucket]
            p = safe_div(st["tp"], st["tp"] + st["fp"])
            r = safe_div(st["tp"], st["tp"] + st["fn"])
            f1 = safe_div(2 * p * r, p + r)
            f.write(
                f"distance={bucket}: P={p:.4f} R={r:.4f} F1={f1:.4f} "
                f"TP={st['tp']} FP={st['fp']} FN={st['fn']}\n"
            )
        f.write("\n")

        f.write("Most Common Relation-Type Confusions\n")
        f.write("-" * 90 + "\n")
        if len(error_counter) == 0:
            f.write("No relation-type confusions on predicted-correct-arc pairs.\n\n")
        else:
            for (g, p), c in error_counter.most_common(20):
                f.write(f"gold={g} -> pred={p}: {c}\n")
            f.write("\n")

        f.write("Top Error Samples\n")
        f.write("-" * 90 + "\n")
        for rep in ranked_reports[: args.top_k_errors]:
            f.write(f"Sample #{rep['sample_index']}\n")
            f.write(f"Text: {rep['text']}\n")
            f.write("Spans:\n")
            for si, span, st in rep["spans"]:
                f.write(f"  [{si}] {span} :: {st}\n")
            f.write(f"Gold arcs ({rep['num_gold']}): {rep['gold']}\n")
            f.write(f"Pred arcs ({rep['num_pred']}): {rep['pred']}\n")
            f.write(f"Missed arcs: {rep['missed']}\n")
            f.write(f"Spurious arcs: {rep['spurious']}\n")
            f.write(f"Wrong type on matched arcs: {rep['wrong_type']}\n")
            f.write("-" * 90 + "\n")

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "metrics": {
                    "arc_precision": arc_p,
                    "arc_recall": arc_r,
                    "arc_f1": arc_f1,
                    "labeled_edge_precision": labeled_p,
                    "labeled_edge_recall": labeled_r,
                    "labeled_edge_f1": labeled_f1,
                    "rev_arc_precision": rev_arc_p,
                    "rev_arc_recall": rev_arc_r,
                    "rev_arc_f1": rev_arc_f1,
                    "rel_acc": rel_acc,
                    "rel_macro_f1": rel_macro_f1,
                },
                "per_class": per_class,
                "arc_rel_label_counts": {
                    "pred": pred_arc_rel_count_map,
                    "gold": gold_arc_rel_count_map,
                },
                "pred_arc_gold_label_breakdown": {
                    "gold_label_counts_on_predicted_arcs": pred_arc_gold_label_count_map,
                    "spurious_predicted_arcs": int(pred_arc_spurious_count),
                },
                "top_confusions": [
                    {"gold": g, "pred": p, "count": c}
                    for (g, p), c in error_counter.most_common(20)
                ],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"Wrote qualitative report: {out_path}")
    print(f"Wrote summary json: {summary_json}")


if __name__ == "__main__":
    main()
