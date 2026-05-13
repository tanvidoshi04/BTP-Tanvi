import os
import json
import torch
from tqdm import tqdm
from discourse_graph.utils import decode_tanl_v2
from discourse_graph.evaluate import BatchEvaluator
from pipeline.helpers import (
    rel_id_to_name,
    build_predicted_span_batch_for_biaffine,
)


def perform_inference_new(
    model,
    dl,
    tokenizer,
    config,
    device,
    phase_name="Evaluation",
    output_dir=None,
    step=None,
    save_predictions=False,
    arc_threshold=0.5,
    arc_threshold_grid=None,
    component_model=None,
    component_tokenizer=None,
    use_predicted_spans_for_relation=False,
    component_num_beams=4,
    component_prediction_records=None,
    max_seq_length=None,
):
    if max_seq_length is None:
        max_seq_length = int(config.get("max_seq_length", 512))

    relation_only_biaffine = bool(
        config.get("use_biaffine_relation_head", False)
        and config.get("relation_only_mode", False)
    )
    if relation_only_biaffine and use_predicted_spans_for_relation:
        if component_prediction_records is None and (component_model is None or component_tokenizer is None):
            raise ValueError(
                "Predicted-span relation evaluation requires a component model and tokenizer; "
                "refusing to fall back to gold spans at test time."
            )
        use_predicted_spans = True
    else:
        use_predicted_spans = False

    def safe_div(num, den):
        return (num / den) if den > 0 else 0.0

    def binary_prf(tp, fp, fn):
        p = safe_div(tp, tp + fp)
        r = safe_div(tp, tp + fn)
        f1 = safe_div(2 * p * r, p + r)
        return p, r, f1

    def _decode_span_text(input_ids_row, tok_start, tok_end):
        tok_start = int(tok_start)
        tok_end = int(tok_end)
        if tok_start < 0 or tok_end < tok_start or tok_end >= int(input_ids_row.size(0)):
            return ""
        span_ids = input_ids_row[tok_start:tok_end + 1]
        return tokenizer.decode(span_ids, skip_special_tokens=True).strip()

    model.eval()
    evaluator = BatchEvaluator() if not relation_only_biaffine else None
    pbar = tqdm(dl, desc=phase_name, unit="batch")
    all_pairs = []

    total_loss = 0.0
    n_batches = 0

    arc_probs_all = []
    arc_gold_all = []
    pair_mask_all = []
    rel_pred_all = []
    rel_gold_all = []

    arc_tp = arc_fp = arc_fn = 0
    rel_correct = 0
    rel_total = 0

    rel_num_classes = int(config.get("rel_num_classes", 2))
    rel_cls_tp = [0] * rel_num_classes
    rel_cls_fp = [0] * rel_num_classes
    rel_cls_fn = [0] * rel_num_classes
    pred_arc_rel_counts = [0] * rel_num_classes
    gold_arc_rel_counts = [0] * rel_num_classes
    pred_arc_gold_label_counts = [0] * rel_num_classes
    pred_arc_spurious_count = 0
    strict_eval_batches = []
    component_pred_cursor = 0

    def compute_strict_relation_counts(threshold):
        s_arc_tp = s_arc_fp = s_arc_fn = 0
        s_ltp = s_lfp = s_lfn = 0

        for sb in strict_eval_batches:
            probs = sb["arc_probs"]
            rel_pred = sb["rel_pred"]
            pair_mask = sb["pair_mask"]
            pred_to_gold = sb["pred_to_gold_idx"]
            gold_arc_full = sb["gold_arc_full"]
            gold_rel_full = sb["gold_rel_full"]
            gold_span_mask = sb["gold_span_mask"]

            bsz, s1, s2 = probs.shape
            for bi in range(bsz):
                valid_gold = torch.nonzero(gold_span_mask[bi], as_tuple=False).flatten().tolist()
                gold_pairs = set()
                gold_triples = set()
                for gi in valid_gold:
                    for gj in valid_gold:
                        if gi == gj:
                            continue
                        if bool(gold_arc_full[bi, gi, gj].item()):
                            gold_pairs.add((int(gi), int(gj)))
                            rg = int(gold_rel_full[bi, gi, gj].item())
                            gold_triples.add((int(gi), int(gj), rg))

                matched_gold_pairs = set()
                matched_gold_triples = set()
                for pi in range(s1):
                    gi = int(pred_to_gold[bi, pi].item())
                    for pj in range(s2):
                        if not bool(pair_mask[bi, pi, pj].item()):
                            continue
                        if not bool((probs[bi, pi, pj] > float(threshold)).item()):
                            continue
                        gj = int(pred_to_gold[bi, pj].item())
                        pred_label = int(rel_pred[bi, pi, pj].item())

                        if gi < 0 or gj < 0 or gi == gj:
                            s_arc_fp += 1
                            s_lfp += 1
                            continue

                        gold_pair = (gi, gj)
                        gold_triple = (gi, gj, pred_label)

                        if gold_pair in gold_pairs and gold_pair not in matched_gold_pairs:
                            s_arc_tp += 1
                            matched_gold_pairs.add(gold_pair)
                        else:
                            s_arc_fp += 1

                        if gold_triple in gold_triples and gold_triple not in matched_gold_triples:
                            s_ltp += 1
                            matched_gold_triples.add(gold_triple)
                        else:
                            s_lfp += 1

                s_arc_fn += len(gold_pairs - matched_gold_pairs)
                s_lfn += len(gold_triples - matched_gold_triples)

        return s_arc_tp, s_arc_fp, s_arc_fn, s_ltp, s_lfp, s_lfn

    for batch in pbar:
        batch = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }

        pred_to_gold_idx_for_batch = None
        gold_span_ranges_for_export = None
        gold_span_mask_for_export = None
        gold_arc_target_for_export = None
        gold_rel_target_for_export = None

        if relation_only_biaffine and save_predictions:
            gold_span_ranges_for_export = batch["biaffine_span_token_ranges"].detach().cpu()
            gold_span_mask_for_export = batch["biaffine_span_mask"].detach().cpu().bool()
            gold_arc_target_for_export = batch["biaffine_arc_target"].detach().cpu().bool()
            gold_rel_target_for_export = batch["biaffine_rel_target"].detach().cpu().long()

        if use_predicted_spans:
            source_texts = tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=True)
            batch_component_records = None
            if component_prediction_records is not None:
                batch_size = int(batch["input_ids"].size(0))
                batch_component_records = component_prediction_records[component_pred_cursor:component_pred_cursor + batch_size]
                component_pred_cursor += batch_size
                if len(batch_component_records) != batch_size:
                    raise ValueError(
                        "Saved component prediction records do not match the evaluation batch order or length."
                    )
                pred_span_batch = build_predicted_span_batch_for_biaffine(
                    source_texts=source_texts,
                    pred_tanl_texts=[""] * batch_size,
                    gold_batch=batch,
                    enc_tokenizer=tokenizer,
                    max_length=max_seq_length,
                    rel_num_classes=int(config.get("rel_num_classes", 2)),
                    loss_on_gold_arcs_only=bool(config.get("loss_on_gold_arcs_only", True)),
                    use_span_label_features=bool(config.get("use_span_label_features", False)),
                    pred_span_records=batch_component_records,
                )
            else:
                comp_enc = component_tokenizer(
                    source_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_seq_length,
                    return_tensors="pt",
                )
                comp_enc = {k: v.to(device) for k, v in comp_enc.items()}

                with torch.no_grad():
                    comp_gen_ids = component_model.generate(
                        input_ids=comp_enc["input_ids"],
                        attention_mask=comp_enc["attention_mask"],
                        max_length=int(config.get("component_max_gen_length", max_seq_length)),
                        num_beams=int(component_num_beams),
                    )

                comp_preds = component_tokenizer.batch_decode(comp_gen_ids, skip_special_tokens=True)
                pred_span_batch = build_predicted_span_batch_for_biaffine(
                    source_texts=source_texts,
                    pred_tanl_texts=comp_preds,
                    gold_batch=batch,
                    enc_tokenizer=tokenizer,
                    max_length=max_seq_length,
                    rel_num_classes=int(config.get("rel_num_classes", 2)),
                    loss_on_gold_arcs_only=bool(config.get("loss_on_gold_arcs_only", True)),
                    use_span_label_features=bool(config.get("use_span_label_features", False)),
                )
            if "pred_to_gold_idx" in pred_span_batch:
                pred_to_gold_idx_for_batch = pred_span_batch["pred_to_gold_idx"].detach().cpu()
                strict_eval_batches.append(
                    {
                        "arc_probs": None,
                        "rel_pred": None,
                        "pair_mask": pred_span_batch["biaffine_pair_mask"].detach().cpu(),
                        "pred_to_gold_idx": pred_span_batch["pred_to_gold_idx"].detach().cpu(),
                        "gold_arc_full": batch["biaffine_arc_target"].detach().cpu(),
                        "gold_rel_full": batch["biaffine_rel_target"].detach().cpu(),
                        "gold_span_mask": batch["biaffine_span_mask"].detach().cpu(),
                    }
                )
            for k, v in pred_span_batch.items():
                if k == "pred_to_gold_idx":
                    continue
                batch[k] = v.to(device)

        raw_labels = batch["labels"].clone()

        batch["labels"][batch["labels"] == tokenizer.pad_token_id] = -100

        with torch.no_grad():
            out = model(**batch)
            loss = out.loss

        total_loss += loss.item()
        n_batches += 1

        pbar.set_postfix({"loss": f"{loss:.4f}"})

        if relation_only_biaffine:
            arc_logits = out.get("arc_logits")
            rel_logits = out.get("rel_logits")
            if arc_logits is None or rel_logits is None:
                raise ValueError("Relation-only evaluation expected arc_logits and rel_logits in model output.")

            pair_mask = batch["biaffine_pair_mask"].bool()
            arc_gold = batch["biaffine_arc_target"].bool()
            arc_probs = torch.sigmoid(arc_logits)

            arc_probs_all.append(arc_probs.detach().cpu())
            arc_gold_all.append(arc_gold.detach().cpu())
            pair_mask_all.append(pair_mask.detach().cpu())

            rel_gold = batch["biaffine_rel_target"].long()
            rel_pred = rel_logits.argmax(dim=-1)
            rel_mask = batch["biaffine_rel_mask"].bool()

            if use_predicted_spans and len(strict_eval_batches) > 0:
                strict_eval_batches[-1]["arc_probs"] = arc_probs.detach().cpu()
                strict_eval_batches[-1]["rel_pred"] = rel_pred.detach().cpu()

            rel_pred_all.append(rel_pred.detach().cpu())
            rel_gold_all.append(rel_gold.detach().cpu())

            rel_correct += int(((rel_pred == rel_gold) & rel_mask).sum().item())
            rel_total += int(rel_mask.sum().item())

            for cls_idx in range(rel_num_classes):
                pred_c = rel_pred == cls_idx
                gold_c = rel_gold == cls_idx
                rel_cls_tp[cls_idx] += int(((pred_c & gold_c) & rel_mask).sum().item())
                rel_cls_fp[cls_idx] += int(((pred_c & (~gold_c)) & rel_mask).sum().item())
                rel_cls_fn[cls_idx] += int((((~pred_c) & gold_c) & rel_mask).sum().item())

            if save_predictions:
                input_ids_cpu = batch["input_ids"].detach().cpu()
                span_ranges_cpu = batch["biaffine_span_token_ranges"].detach().cpu()
                span_mask_cpu = batch["biaffine_span_mask"].detach().cpu().bool()
                pair_mask_cpu = pair_mask.detach().cpu()
                arc_gold_cpu = arc_gold.detach().cpu()
                arc_probs_cpu = arc_probs.detach().cpu()
                rel_gold_cpu = rel_gold.detach().cpu()
                rel_pred_cpu = rel_pred.detach().cpu()

                bsz = int(input_ids_cpu.size(0))
                for bi in range(bsz):
                    n_spans = int(span_mask_cpu[bi].sum().item())
                    batch_record = None
                    record_spans = None
                    if batch_component_records is not None and bi < len(batch_component_records):
                        batch_record = batch_component_records[bi]
                        record_spans = batch_record.get("pred_span_extractions", []) or []
                    sample_spans = []
                    for si in range(n_spans):
                        t_s = int(span_ranges_cpu[bi, si, 0].item())
                        t_e = int(span_ranges_cpu[bi, si, 1].item())
                        span_text = _decode_span_text(input_ids_cpu[bi], t_s, t_e)
                        if record_spans is not None and si < len(record_spans):
                            span_text = str(record_spans[si].get("text", span_text))
                        sample_spans.append(
                            {
                                "span_idx": si,
                                "token_start": t_s,
                                "token_end": t_e,
                                "text": span_text,
                            }
                        )

                    gold_spans = []
                    gold_links = []
                    if (
                        gold_span_ranges_for_export is not None
                        and gold_span_mask_for_export is not None
                        and gold_arc_target_for_export is not None
                        and gold_rel_target_for_export is not None
                    ):
                        n_gold_spans = int(gold_span_mask_for_export[bi].sum().item())
                        for gi in range(n_gold_spans):
                            g_s = int(gold_span_ranges_for_export[bi, gi, 0].item())
                            g_e = int(gold_span_ranges_for_export[bi, gi, 1].item())
                            gold_spans.append(
                                {
                                    "span_idx": gi,
                                    "token_start": g_s,
                                    "token_end": g_e,
                                    "text": _decode_span_text(input_ids_cpu[bi], g_s, g_e),
                                }
                            )

                        for gi in range(n_gold_spans):
                            for gj in range(n_gold_spans):
                                if gi == gj:
                                    continue
                                if not bool(gold_arc_target_for_export[bi, gi, gj].item()):
                                    continue
                                g_rel_id = int(gold_rel_target_for_export[bi, gi, gj].item())
                                gold_links.append(
                                    {
                                        "src_span_idx": gi,
                                        "tgt_span_idx": gj,
                                        "label_id": g_rel_id,
                                        "label": rel_id_to_name(g_rel_id, rel_num_classes),
                                    }
                                )

                    true_links = []
                    pred_links = []

                    for si in range(n_spans):
                        for sj in range(n_spans):
                            if not bool(pair_mask_cpu[bi, si, sj].item()):
                                continue

                            if bool(arc_gold_cpu[bi, si, sj].item()):
                                g_rel_id = int(rel_gold_cpu[bi, si, sj].item())
                                true_links.append(
                                    {
                                        "src_span_idx": si,
                                        "tgt_span_idx": sj,
                                        "label_id": g_rel_id,
                                        "label": rel_id_to_name(g_rel_id, rel_num_classes),
                                    }
                                )

                            arc_prob = float(arc_probs_cpu[bi, si, sj].item())
                            if arc_prob > float(arc_threshold):
                                p_rel_id = int(rel_pred_cpu[bi, si, sj].item())
                                pred_links.append(
                                    {
                                        "src_span_idx": si,
                                        "tgt_span_idx": sj,
                                        "label_id": p_rel_id,
                                        "label": rel_id_to_name(p_rel_id, rel_num_classes),
                                        "arc_probability": arc_prob,
                                    }
                                )

                    sample_record = {
                        "sample_in_batch": bi,
                        "input_text": tokenizer.decode(input_ids_cpu[bi], skip_special_tokens=True),
                        "arc_threshold_used": float(arc_threshold),
                        "spans": sample_spans,
                        "gold_spans": gold_spans,
                        "gold_links": gold_links,
                        "true_links": true_links,
                        "pred_links": pred_links,
                    }

                    if pred_to_gold_idx_for_batch is not None:
                        mapped = pred_to_gold_idx_for_batch[bi][:n_spans].tolist()
                        sample_record["pred_span_to_gold_span_idx"] = [int(x) for x in mapped]

                    all_pairs.append(sample_record)
        else:
            with torch.no_grad():
                gen_ids = model.predict(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=raw_labels,
                    EDU_graph=batch.get("EDU_graph"),
                    EDU_text_cat_idxs=batch.get("EDU_text_cat_idxs"),
                    EDU_text_cat_attn=batch.get("EDU_text_cat_attn"),
                    EDU_attn=batch.get("EDU_attn"),
                    EDU_index=batch.get("EDU_index"),
                )

            preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            labels = tokenizer.batch_decode(raw_labels, skip_special_tokens=True)

            for t, p in zip(labels, preds):
                tqdm.write(f"True:{t}\nPred:{p}\n{'-'*80}\n")
                all_pairs.append({"true": t, "pred": p})

            proc = [decode_tanl_v2(p) for p in preds]
            truth_proc = [decode_tanl_v2(t) for t in labels]
            evaluator.add_batch(
                [x[0] for x in truth_proc], [x[1] for x in truth_proc],
                [x[0] for x in proc],        [x[1] for x in proc]
            )

    pbar.close()
    if relation_only_biaffine:
        if arc_threshold_grid is not None and len(arc_threshold_grid) > 0:
            best_thr = float(arc_threshold_grid[0])
            best_f1 = -1.0
            for thr in arc_threshold_grid:
                thr = float(thr)
                tp = fp = fn = 0
                if use_predicted_spans and len(strict_eval_batches) > 0:
                    tp, fp, fn, _, _, _ = compute_strict_relation_counts(thr)
                else:
                    for probs_b, gold_b, mask_b in zip(arc_probs_all, arc_gold_all, pair_mask_all):
                        pred_b = probs_b > thr
                        tp += int(((pred_b & gold_b) & mask_b).sum().item())
                        fp += int(((pred_b & (~gold_b)) & mask_b).sum().item())
                        fn += int((((~pred_b) & gold_b) & mask_b).sum().item())
                _, _, f1_thr = binary_prf(tp, fp, fn)
                if f1_thr > best_f1:
                    best_f1 = f1_thr
                    best_thr = thr
            arc_threshold = best_thr

        strict_arc_tp = strict_arc_fp = strict_arc_fn = 0
        strict_labeled_tp = strict_labeled_fp = strict_labeled_fn = 0
        if use_predicted_spans and len(strict_eval_batches) > 0:
            (
                strict_arc_tp,
                strict_arc_fp,
                strict_arc_fn,
                strict_labeled_tp,
                strict_labeled_fp,
                strict_labeled_fn,
            ) = compute_strict_relation_counts(float(arc_threshold))

        arc_tp = arc_fp = arc_fn = 0
        labeled_tp = labeled_fp = labeled_fn = 0
        for probs_b, gold_b, mask_b in zip(arc_probs_all, arc_gold_all, pair_mask_all):
            pred_b = probs_b > float(arc_threshold)
            arc_tp += int(((pred_b & gold_b) & mask_b).sum().item())
            arc_fp += int(((pred_b & (~gold_b)) & mask_b).sum().item())
            arc_fn += int((((~pred_b) & gold_b) & mask_b).sum().item())

        for probs_b, gold_arc_b, mask_b, rel_pred_b, rel_gold_b in zip(
            arc_probs_all,
            arc_gold_all,
            pair_mask_all,
            rel_pred_all,
            rel_gold_all,
        ):
            pred_arc_b = probs_b > float(arc_threshold)
            pred_triples = set()
            gold_triples = set()
            bsz, s1, s2 = pred_arc_b.shape
            for bi in range(bsz):
                for s in range(s1):
                    for t in range(s2):
                        if not bool(mask_b[bi, s, t].item()):
                            continue
                        if bool(gold_arc_b[bi, s, t].item()):
                            gid = int(rel_gold_b[bi, s, t].item())
                            gold_triples.add((int(bi), int(s), int(t), gid))
                            if 0 <= gid < rel_num_classes:
                                gold_arc_rel_counts[gid] += 1
                        if bool(pred_arc_b[bi, s, t].item()):
                            pid = int(rel_pred_b[bi, s, t].item())
                            pred_triples.add((int(bi), int(s), int(t), pid))
                            if 0 <= pid < rel_num_classes:
                                pred_arc_rel_counts[pid] += 1
                            if bool(gold_arc_b[bi, s, t].item()):
                                gid = int(rel_gold_b[bi, s, t].item())
                                if 0 <= gid < rel_num_classes:
                                    pred_arc_gold_label_counts[gid] += 1
                            else:
                                pred_arc_spurious_count += 1

            labeled_tp += len(pred_triples & gold_triples)
            labeled_fp += len(pred_triples - gold_triples)
            labeled_fn += len(gold_triples - pred_triples)

        arc_p, arc_r, arc_f1 = binary_prf(arc_tp, arc_fp, arc_fn)
        labeled_p, labeled_r, labeled_f1 = binary_prf(labeled_tp, labeled_fp, labeled_fn)
        rel_acc = safe_div(rel_correct, rel_total)

        if use_predicted_spans and len(strict_eval_batches) > 0:
            arc_p, arc_r, arc_f1 = binary_prf(strict_arc_tp, strict_arc_fp, strict_arc_fn)
            labeled_p, labeled_r, labeled_f1 = binary_prf(strict_labeled_tp, strict_labeled_fp, strict_labeled_fn)

        rel_f1_scores = []
        rel_per_class_f1 = {}
        for cls_idx in range(rel_num_classes):
            _, _, f1_c = binary_prf(rel_cls_tp[cls_idx], rel_cls_fp[cls_idx], rel_cls_fn[cls_idx])
            rel_f1_scores.append(f1_c)
            rel_per_class_f1[rel_id_to_name(cls_idx, rel_num_classes)] = f1_c
        rel_macro_f1 = float(sum(rel_f1_scores) / max(1, len(rel_f1_scores)))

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

        # Provide ARI (arc identification) and ARC (arc+label) precision/recall/F1
        results = {
            "loss": safe_div(total_loss, n_batches),
            "arc_threshold": float(arc_threshold),
            # ARI: arc identification (precision/recall/f1)
            "ARI_precision": float(arc_p),
            "ARI_recall": float(arc_r),
            "ARI_f1": float(arc_f1),
            # ARC: labeled arc (precision/recall/f1)
            "ARC_precision": float(labeled_p),
            "ARC_recall": float(labeled_r),
            "ARC_f1": float(labeled_f1),
        }
        if use_predicted_spans and len(strict_eval_batches) > 0:
            results["strict_all_gold_relation_eval"] = True
            results["strict_ARI_precision"] = float(arc_p)
            results["strict_ARI_recall"] = float(arc_r)
            results["strict_ARI_f1"] = float(arc_f1)
            results["strict_ARC_precision"] = float(labeled_p)
            results["strict_ARC_recall"] = float(labeled_r)
            results["strict_ARC_f1"] = float(labeled_f1)
    else:
        results = evaluator.evaluate()

    if save_predictions and output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        if step is not None:
            txt_path = os.path.join(output_dir, f"predictions_step_{step}.txt")
            json_path = os.path.join(output_dir, f"predictions_step_{step}.json")
        else:
            txt_path = os.path.join(output_dir, "predictions_test.txt")
            json_path = os.path.join(output_dir, "predictions_test.json")

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"Phase: {phase_name}\n")
            f.write(f"Results: {json.dumps(results, indent=2)}\n")
            f.write("=" * 100 + "\n\n")
            if relation_only_biaffine:
                f.write(f"Total samples: {len(all_pairs)}\n\n")
                for i, pair in enumerate(all_pairs):
                    f.write(f"--- Sample {i+1} ---\n")
                    f.write(f"Input: {pair.get('input_text', '')}\n")
                    f.write(f"Arc threshold used: {pair.get('arc_threshold_used', arc_threshold):.4f}\n")
                    f.write(f"Spans: {pair.get('spans', [])}\n")
                    f.write(f"True links: {pair.get('true_links', [])}\n")
                    f.write(f"Pred links: {pair.get('pred_links', [])}\n")
                    if "pred_span_to_gold_span_idx" in pair:
                        f.write(f"Pred span -> gold span: {pair.get('pred_span_to_gold_span_idx')}\n")
                    f.write("-" * 100 + "\n\n")
            else:
                f.write(f"Total samples: {len(all_pairs)}\n\n")
                for i, pair in enumerate(all_pairs):
                    true_comp, true_rel = decode_tanl_v2(pair["true"])
                    pred_comp, pred_rel = decode_tanl_v2(pair["pred"])
                    f.write(f"--- Sample {i+1} ---\n")
                    f.write(f"True: {pair['true']}\n")
                    f.write(f"Pred: {pair['pred']}\n")
                    f.write(f"True components: {true_comp}\n")
                    f.write(f"Pred components: {pred_comp}\n")
                    f.write(f"True relations:  {true_rel}\n")
                    f.write(f"Pred relations:  {pred_rel}\n")
                    f.write("-" * 100 + "\n\n")

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({
                "phase": phase_name,
                "results": results,
                "predictions": all_pairs
            }, f, indent=2, ensure_ascii=False)

        print(f"Predictions saved to:\n  {txt_path}\n  {json_path}")

    return results