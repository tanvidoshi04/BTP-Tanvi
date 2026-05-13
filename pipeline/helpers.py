import re
import os
import json
import random
import numpy as np
import torch
from discourse_graph.utils import decode_tanl_v2


def rel_id_to_name(rel_id, rel_num_classes):
    if rel_id == 0:
        return "support"
    if rel_num_classes == 3:
        if rel_id == 1:
            return "partial-attack"
        if rel_id == 2:
            return "attack"
    if rel_id == 1:
        return "attack"
    if rel_num_classes >= 3 and rel_id == rel_num_classes - 1:
        return "no-rel"
    return f"class-{rel_id}"


def _normalize_ws(text):
    return re.sub(r"\s+", " ", text.strip())


def _strip_boundary_punct(text):
    return str(text).strip(" \t\n\r.,;:!?\"'`()[]{}")


def extract_component_spans_and_labels(source_text, component_tuples):
    aligned = []
    if not source_text:
        return aligned

    src = str(source_text)
    src_l = src.lower()
    cursor = 0

    for comp_type, comp_span in component_tuples:
        span_text = _normalize_ws(comp_span)
        if not span_text:
            continue
        span_text_for_search = _strip_boundary_punct(span_text)
        if not span_text_for_search:
            span_text_for_search = span_text
        span_l = span_text_for_search.lower()

        pos = src_l.find(span_l, cursor)
        if pos < 0:
            pos = src_l.find(span_l)

        if pos >= 0:
            end = pos + len(span_text_for_search)
            aligned.append(
                {
                    "label": str(comp_type),
                    "text": src[pos:end],
                    "char_start": int(pos),
                    "char_end": int(end),
                }
            )
            cursor = end
        else:
            aligned.append(
                {
                    "label": str(comp_type),
                    "text": span_text_for_search,
                    "char_start": -1,
                    "char_end": -1,
                }
            )

    return aligned


def _char_span_to_token_range(sample_offsets, char_start, char_end):
    token_idxs = []
    for t_i, (o_s, o_e) in enumerate(sample_offsets):
        if o_e <= o_s:
            continue
        if not (o_e <= char_start or o_s >= char_end):
            token_idxs.append(t_i)
    if not token_idxs:
        return None
    return token_idxs[0], token_idxs[-1]


def _normalize_span_label_for_id(label):
    x = str(label).strip().lower().replace("-", " ").replace("_", " ")
    x = " ".join(x.split())
    if x in {"major claim", "majorclaim", "mc"}:
        return "major_claim"
    if x in {"claim", "c"}:
        return "claim"
    if x in {"premise", "prem", "p"}:
        return "premise"
    if x in {"evidence", "ev", "e"}:
        return "evidence"
    if x in {"policy"}:
        return "policy"
    if x in {"value"}:
        return "value"
    if x in {"testimony", "testimonial"}:
        return "testimony"
    if x in {"fact"}:
        return "fact"
    if x in {"common ground", "commonground", "cg"}:
        return "common_ground"
    if x in {"hypothetical instance", "hypotheticalinstance", "hi"}:
        return "hypothetical_instance"
    if x in {"statistics", "statistic", "stats"}:
        return "statistics"
    if x in {"real example", "realexample", "example"}:
        return "real_example"
    if x in {"other"}:
        return "other"
    return x


def build_predicted_span_batch_for_biaffine(
    source_texts,
    pred_tanl_texts,
    gold_batch,
    enc_tokenizer,
    max_length,
    rel_num_classes,
    loss_on_gold_arcs_only,
    use_span_label_features,
    pred_span_records=None,
):
    # Keep this mapping consistent with models/data.py training-time label IDs.
    span_label_map = {
        "major_claim": 0,
        "claim": 1,
        "premise": 2,
        "evidence": 0,
        "policy": 0,
        "value": 1,
        "testimony": 2,
        "fact": 3,
        "common_ground": 4,
        "hypothetical_instance": 5,
        "statistics": 6,
        "real_example": 7,
        "other": 8,
    }

    enc = enc_tokenizer(
        source_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offset_mapping = enc["offset_mapping"]

    pred_ranges_batch = []
    pred_label_ids_batch = []
    pred_span_text_norm_batch = []
    pred_span_char_batch = []
    sample_offsets_batch = []
    source_text_batch = []
    max_pred_spans = 0

    for i, src in enumerate(source_texts):
        if pred_span_records is not None:
            record = pred_span_records[i] if i < len(pred_span_records) else {}
            aligned = list(record.get("pred_span_extractions", []) or [])
        else:
            pred_tanl = pred_tanl_texts[i]
            pred_components, _ = decode_tanl_v2(pred_tanl)
            aligned = extract_component_spans_and_labels(src, pred_components)
        sample_offsets = offset_mapping[i].tolist()

        sample_ranges = []
        sample_labels = []
        sample_text_norms = []
        sample_char_spans = []
        for span in aligned:
            c_s = int(span.get("char_start", -1))
            c_e = int(span.get("char_end", -1))
            if c_s < 0 or c_e <= c_s:
                continue

            tok_range = _char_span_to_token_range(sample_offsets, c_s, c_e)
            if tok_range is None:
                continue

            sample_ranges.append(tok_range)
            sample_char_spans.append((c_s, c_e))
            span_text = str(span.get("text", ""))
            if not span_text:
                span_text = src[c_s:c_e]
            sample_text_norms.append(_strip_boundary_punct(span_text).lower())
            if use_span_label_features:
                n_label = _normalize_span_label_for_id(span.get("label", ""))
                sample_labels.append(span_label_map.get(n_label, span_label_map["claim"]))
            else:
                sample_labels.append(-1)

        pred_ranges_batch.append(sample_ranges)
        pred_label_ids_batch.append(sample_labels)
        pred_span_text_norm_batch.append(sample_text_norms)
        pred_span_char_batch.append(sample_char_spans)
        sample_offsets_batch.append(sample_offsets)
        source_text_batch.append(str(src))
        max_pred_spans = max(max_pred_spans, len(sample_ranges))

    bsz = len(source_texts)
    biaffine_span_token_ranges = torch.full((bsz, max_pred_spans, 2), -1, dtype=torch.long)
    biaffine_span_mask = torch.zeros((bsz, max_pred_spans), dtype=torch.bool)
    biaffine_span_label_ids = torch.full((bsz, max_pred_spans), -1, dtype=torch.long)
    pred_to_gold_idx = torch.full((bsz, max_pred_spans), -1, dtype=torch.long)
    biaffine_pair_mask = torch.zeros((bsz, max_pred_spans, max_pred_spans), dtype=torch.bool)
    biaffine_arc_target = torch.zeros((bsz, max_pred_spans, max_pred_spans), dtype=torch.float)
    biaffine_rel_target = torch.full((bsz, max_pred_spans, max_pred_spans), -100, dtype=torch.long)

    gold_ranges = gold_batch["biaffine_span_token_ranges"].detach().cpu()
    gold_span_mask = gold_batch["biaffine_span_mask"].detach().cpu()
    gold_arc = gold_batch["biaffine_arc_target"].detach().cpu()
    gold_rel = gold_batch["biaffine_rel_target"].detach().cpu()
    gold_input_ids = gold_batch["input_ids"].detach().cpu()

    for bi in range(bsz):
        sample_offsets = sample_offsets_batch[bi]
        src = source_text_batch[bi]
        pred_ranges = pred_ranges_batch[bi]
        pred_labels = pred_label_ids_batch[bi]
        pred_text_norms = pred_span_text_norm_batch[bi]
        pred_char_spans = pred_span_char_batch[bi]

        for pi, (s, e) in enumerate(pred_ranges):
            biaffine_span_token_ranges[bi, pi, 0] = int(s)
            biaffine_span_token_ranges[bi, pi, 1] = int(e)
            biaffine_span_mask[bi, pi] = True
            biaffine_span_label_ids[bi, pi] = int(pred_labels[pi])

        n_pred = len(pred_ranges)
        if n_pred == 0:
            continue

        for i in range(n_pred):
            for j in range(n_pred):
                if i != j:
                    biaffine_pair_mask[bi, i, j] = True

        gold_valid = torch.nonzero(gold_span_mask[bi], as_tuple=False).flatten().tolist()
        gold_list = []
        for gi in gold_valid:
            gs = int(gold_ranges[bi, gi, 0].item())
            ge = int(gold_ranges[bi, gi, 1].item())
            g_char_s = int(sample_offsets[gs][0]) if 0 <= gs < len(sample_offsets) else -1
            g_char_e = int(sample_offsets[ge][1]) if 0 <= ge < len(sample_offsets) else -1
            g_text = src[g_char_s:g_char_e] if g_char_s >= 0 and g_char_e > g_char_s else ""
            g_ids_text = ""
            if 0 <= gs <= ge < int(gold_input_ids[bi].size(0)):
                g_ids_text = enc_tokenizer.decode(
                    gold_input_ids[bi, gs:ge + 1],
                    skip_special_tokens=True,
                ).strip()
            g_norm_char = _strip_boundary_punct(g_text).lower()
            g_norm_ids = _strip_boundary_punct(g_ids_text).lower()
            gold_list.append((gi, gs, ge, g_norm_char, g_norm_ids))

        pred_to_gold = {}
        for pi, (ps, pe) in enumerate(pred_ranges):
            best_idx = None
            p_norm = pred_text_norms[pi] if pi < len(pred_text_norms) else ""
            p_char_s_direct, p_char_e_direct = (-1, -1)
            if pi < len(pred_char_spans):
                p_char_s_direct, p_char_e_direct = pred_char_spans[pi]

            for gi, gs, ge, g_norm_char, g_norm_ids in gold_list:
                if ps == gs and pe == ge:
                    best_idx = gi
                    break
                if (
                    p_char_s_direct >= 0
                    and p_char_e_direct > p_char_s_direct
                    and 0 <= gs < len(sample_offsets)
                    and 0 <= ge < len(sample_offsets)
                ):
                    g_char_s = int(sample_offsets[gs][0])
                    g_char_e = int(sample_offsets[ge][1])
                    if p_char_s_direct == g_char_s and p_char_e_direct == g_char_e:
                        best_idx = gi
                        break
                if p_norm and (p_norm == g_norm_char or p_norm == g_norm_ids):
                    best_idx = gi
                    break

            if best_idx is None:
                p_char_s = int(sample_offsets[ps][0]) if 0 <= ps < len(sample_offsets) else -1
                p_char_e = int(sample_offsets[pe][1]) if 0 <= pe < len(sample_offsets) else -1
                p_text = src[p_char_s:p_char_e] if p_char_s >= 0 and p_char_e > p_char_s else ""
                p_norm_tok = _strip_boundary_punct(p_text).lower()
                for gi, gs, ge, g_norm_char, g_norm_ids in gold_list:
                    if p_norm_tok and (p_norm_tok == g_norm_char or p_norm_tok == g_norm_ids):
                        best_idx = gi
                        break

            if best_idx is not None:
                pred_to_gold[pi] = best_idx
                pred_to_gold_idx[bi, pi] = int(best_idx)

        for i in range(n_pred):
            for j in range(n_pred):
                if i == j:
                    continue
                gi = pred_to_gold.get(i)
                gj = pred_to_gold.get(j)
                if gi is None or gj is None:
                    continue

                if float(gold_arc[bi, gi, gj].item()) > 0.0:
                    biaffine_arc_target[bi, i, j] = 1.0
                    rg = int(gold_rel[bi, gi, gj].item())
                    if rg >= 0:
                        biaffine_rel_target[bi, i, j] = rg

    if loss_on_gold_arcs_only:
        biaffine_rel_mask = (biaffine_arc_target > 0) & biaffine_pair_mask
    else:
        biaffine_rel_mask = biaffine_pair_mask

    return {
        "biaffine_span_token_ranges": biaffine_span_token_ranges,
        "biaffine_span_mask": biaffine_span_mask,
        "biaffine_span_label_ids": biaffine_span_label_ids,
        "pred_to_gold_idx": pred_to_gold_idx,
        "biaffine_pair_mask": biaffine_pair_mask,
        "biaffine_arc_target": biaffine_arc_target,
        "biaffine_rel_target": biaffine_rel_target,
        "biaffine_rel_mask": biaffine_rel_mask,
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def bpe_token_to_piece(token: str) -> str:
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
