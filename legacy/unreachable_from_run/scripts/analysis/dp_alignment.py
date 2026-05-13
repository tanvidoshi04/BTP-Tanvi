#!/usr/bin/env python
# postprocess_align_and_eval.py
# Fuzzy span alignment and evaluation for TANL predictions

import re
from pathlib import Path
# import nltk
# nltk.download('wordnet')

from discourse_graph.evaluate import BatchEvaluator
from discourse_graph.utils import decode_tanl_v2

# from nltk.corpus import wordnet

# def get_synonyms(word):
#     syns = set()
#     for syn in wordnet.synsets(word):
#         for lemma in syn.lemmas():
#             syns.add(lemma.name().lower())
#     return syns

# def replace_with_synonyms(pred_tokens, true_tokens):
#     aligned_tokens = []
#     for pt, tt in zip(pred_tokens, true_tokens):
#         if pt == tt:
#             aligned_tokens.append(pt)
#         elif tt in get_synonyms(pt):
#             aligned_tokens.append(tt)
#         else:
#             aligned_tokens.append(pt)
#     return aligned_tokens

# Component type normalization
def normalize_component_types(text):
    type_map = {
        "premise": "Premise",
        "premises": "Premise",
        "premising": "Premise",
        "premis": "Premise",
        "premize": "Premise",
        "premisa": "Premise",
        "prem": "Premise",
        "premised": "Premise",
        "majorclaim": "MajorClaim",
        "majorclaims": "MajorClaim",
        "claim": "Claim",
        "claims": "Claim"
    }
    bracket_pat = re.compile(r"\[\s*(.*?)\s*\]")
    def replace_types(match):
        parts = [p.strip() for p in match.group(1).split("|")]
        if len(parts) >= 2:
            comp_type = parts[1].strip()
            canonical = type_map.get(comp_type.lower(), parts[1].strip())
            parts[1] = canonical
        return "[ " + " | ".join(parts) + " ]"
    # Replace all bracketed tags
    text = bracket_pat.sub(replace_types, text)
    # Also replace any type variants outside brackets (rare, but for robustness)
    for variant, canonical in type_map.items():
        text = re.sub(rf"\\b{variant}\\b", canonical, text, flags=re.IGNORECASE)
    return text
    return bracket_pat.sub(replace_types, text)

# Tokenization helpers
def tokenize(txt: str):
    return txt.lower().strip().split()

def word_distance(a_tokens, b_tokens):
    return sum(x != y for x, y in zip(a_tokens, b_tokens)) + abs(len(a_tokens) - len(b_tokens))

# Bracket span parsing
SPAN_RE = re.compile(r"\[\s*([^\[\]]+?)\s*\]")

def extract_spans(text: str):
    return [(m.group(0), m.start(), m.end()) for m in SPAN_RE.finditer(text)]

def parse_span(span_text: str):
    parts = [p.strip() for p in span_text.strip("[]").split("|")]
    main  = parts[0] if len(parts) > 0 else ""
    label = parts[1] if len(parts) > 1 else ""
    tail  = parts[2:] if len(parts) > 2 else []
    return main, label, tail

def build_span(main: str, label: str, tail: list):
    fields = [main, label] + [t for t in tail if t]
    return "[ " + " | ".join(fields) + " ]"

# Alignment core
def align_pred_to_true(true: str, pred: str, max_diff: int) -> str:
    gold_spans = extract_spans(true)
    pred_spans = extract_spans(pred)
    replacements = []
    used_preds = set()

    for g_str, *_ in gold_spans:
        g_main, _, _ = parse_span(g_str)
        g_tok = tokenize(g_main)
        best_dist = None
        best_p_str = None
        best_parts = None

        for p_str, *_ in pred_spans:
            if p_str in used_preds:
                continue
            p_main, p_label, p_tail = parse_span(p_str)
            dist = word_distance(g_tok, tokenize(p_main))
            if dist <= max_diff and (best_dist is None or dist < best_dist):
                best_dist = dist
                best_p_str = p_str
                best_parts = (p_label, p_tail)

        if best_p_str is None:
            continue
        p_label, p_tail = best_parts
        new_pred_str = build_span(g_main, p_label, p_tail)
        if new_pred_str != best_p_str:
            replacements.append((best_p_str, new_pred_str))
        used_preds.add(best_p_str)

    replacements.sort(key=lambda tup: -len(tup[0]))
    aligned = pred
    for old_str, new_str in replacements:
        aligned = aligned.replace(old_str, new_str, 1)
    return aligned



# File-level processing
PAIR_RE_INPUT = re.compile(r"True:(.*?)\nPred:(.*?)\n-+", re.DOTALL)

def process_file(file_path: str, max_diff: int) -> str:
    raw = Path(file_path).read_text(encoding="utf-8")
    output = []
    for true_par, pred_par in PAIR_RE_INPUT.findall(raw):
        true_par_norm = normalize_component_types(true_par.strip())
        pred_par_norm = normalize_component_types(pred_par.strip())
        aligned_pred = align_pred_to_true(true_par_norm, pred_par_norm, max_diff)

        # Build mapping from original pred spans to aligned spans
        pred_spans = extract_spans(pred_par_norm)
        aligned_spans = extract_spans(aligned_pred)
        span_map = {}
        for (p_str, _, _), (a_str, _, _) in zip(pred_spans, aligned_spans):
            span_map[p_str] = a_str

        # Rebuild aligned_pred with relations referencing aligned spans
        # This is handled by decode_tanl_v2, but we want to ensure the text is consistent
        # Optionally, you can update the bracketed tags directly, but decode_tanl_v2 already matches by normalized text

        output.append(
            f"True:{true_par_norm}\n"
            f"Pred (original):{pred_par_norm}\n"
            f"Pred (aligned) :{aligned_pred.strip()}\n"
            f"{'-'*80}"
        )
    return "\n".join(output)

# Evaluation
PAIR_RE_OUTPUT = re.compile(
    r"True:(.*?)\nPred \(original\):(.*?)\nPred \(aligned\) :(.*?)\n-+",
    re.DOTALL
)

def evaluate_from_aligned_text(filepath: str):
    evaluator = BatchEvaluator()
    text = Path(filepath).read_text(encoding="utf-8")
    for true_par, pred_orig, pred_aligned in PAIR_RE_OUTPUT.findall(text):
        t_comps, t_rels = decode_tanl_v2(normalize_component_types(true_par.strip()))
        p_comps, p_rels = decode_tanl_v2(normalize_component_types(pred_aligned.strip()))
        evaluator.add_batch([t_comps], [t_rels], [p_comps], [p_rels])
    return evaluator.evaluate()

# Script entry-point
if __name__ == "__main__":
    SRC_FILE   = "results/AAEC-t5prefix_t5main_lr_3e-5_prefix_20_enconly-t5-base-steps16000-BS8/best_checkpoint/predictions_test.txt"
    ALIGNED_FN = "results/AAEC-t5prefix_t5main_lr_3e-5_prefix_20_enconly-t5-base-steps16000-BS8/best_checkpoint/aligned_predictions.txt"
    MAX_DIFF   = 20
    print("• Aligning predictions …")
    aligned_txt = process_file(SRC_FILE, max_diff=MAX_DIFF)
    Path(ALIGNED_FN).write_text(aligned_txt, encoding="utf-8")
    print(f"  ↳ aligned file saved to: {ALIGNED_FN}")

    print("\n• Evaluating …")
    metrics = evaluate_from_aligned_text(ALIGNED_FN)
    for key, value in metrics.items():
        print(f"{key:12s}: {value:.4f}")