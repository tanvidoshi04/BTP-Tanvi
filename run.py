
#!/usr/bin/env python
import os
import json
import shutil
import argparse
# import argparse
# import configparser
# import pickle
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, T5ForConditionalGeneration
from tqdm import tqdm
import re
import numpy as np
import random
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

#from utils.dataset import augment_with_prefix_and_tanl_target
from discourse_graph.utils import decode_tanl_v2
from discourse_graph.evaluate import BatchEvaluator
from types import SimpleNamespace
from models.data import AAECNew, AAECV2New, AbstRCTNew
from models.model import EDUPrefixGenT5
from models.dataset_specs import get_dataset_spec, normalize_dataset_name
# # ------------------------- CLI / config ------------------ #
# parser = argparse.ArgumentParser(description="Script for training and testing a model")
# parser.add_argument('--do_train', type=bool, default=True)
# parser.add_argument('--do_test', type=bool, default=True)
# parser.add_argument('--num_steps', type=int, default=1000)
# parser.add_argument('--step_interval', type=int, default=100)
# parser.add_argument('--learning_rate', type=float, default=3e-5)
# parser.add_argument('--max_seq_length', type=int, default=512)
# parser.add_argument('--batch_size', type=int, default=8)
# parser.add_argument('--batch_size_inference', type=int, default=8)
# parser.add_argument('--model_name_or_path', type=str, default="pretrained_model/bart-base")
# parser.add_argument('--dataset_name', type=str, default="AAEC")
# parser.add_argument('--variant_name', type=str, default="debug")
# args = parser.parse_args()

# Load JSON config
parser = argparse.ArgumentParser(description="Train and evaluate argument mining pipeline")
parser.add_argument("--config", type=str, default="./config/AAEC.json", help="Path to JSON config file")
parser.add_argument("--stage", type=str, default="both", choices=["1", "2", "both"], 
                    help="Which stage to run: 1 (component only), 2 (relation only), or both (default)")
parser.add_argument("--component-checkpoint", type=str, default=None,
                    help="Path to pretrained component checkpoint (for stage-2 reuse)")
parser.add_argument("--shared-output", type=str, default=None,
                    help="Shared parent folder for all results (for multi-config runs)")
parser.add_argument("--run-name", type=str, default=None,
                    help="Custom name for the run output folder")
parser.add_argument("--dataset", type=str, default=None,
                    help="Override the dataset at runtime: AAEC, AAEC_v2, or AbstRCT")
args = parser.parse_args()

with open(args.config) as f:
    config = json.load(f)

# Override with CLI arguments if provided
if args.component_checkpoint:
    config["component_checkpoint_dir"] = args.component_checkpoint
if args.shared_output:
    config["shared_output_root"] = args.shared_output
if args.run_name:
    config["run_name"] = args.run_name
if args.dataset:
    config["dataset"] = normalize_dataset_name(args.dataset)
    config["dataset_name"] = normalize_dataset_name(args.dataset)

resolved_dataset = normalize_dataset_name(config.get("dataset", config.get("dataset_name", "AAEC")))
config["dataset"] = resolved_dataset
config["dataset_name"] = config.get("dataset_name", resolved_dataset)

default_data_dirs = {
    "AAEC": "./data/AAEC/cleaned_data/",
    "AAEC_v2": "./data/AAEC_v2/cleaned_data/",
    "AbstRCT": "./data/AbstRCT/cleaned_data/",
}
if not config.get("path_data_dir"):
    config["path_data_dir"] = default_data_dirs[resolved_dataset]
else:
    config["path_data_dir"] = config["path_data_dir"]
if args.dataset:
    config["path_data_dir"] = default_data_dirs[resolved_dataset]

# Stage selection
stage_to_run = args.stage  # "1", "2", or "both"
enable_stage1 = stage_to_run in ["1", "both"]
enable_stage2 = stage_to_run in ["2", "both"]

# Component checkpoint settings
component_checkpoint_provided = bool(config.get("component_checkpoint_dir"))
shared_output_root = config.get("shared_output_root")
run_name = config.get("run_name")
dataset_spec = get_dataset_spec(resolved_dataset)

seed = config.get("seed", 42)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# def override_config(json_cfg, args):
#     for k, v in vars(args).items():
#         if v is not None:
#             json_cfg[k] = v
#     return json_cfg

# config = override_config(config_json, args)

# Now use config['do_train'], config['num_steps'], etc.
do_train = config['do_train']
do_test = config['do_test']
legacy_num_steps = int(config.get('num_steps', 5000))
legacy_step_interval = int(config.get('step_interval', 200))

# Relation/biaffine training schedule (kept separate from component schedule).
relation_num_steps = int(config.get('relation_num_steps', legacy_num_steps))
relation_step_interval = int(config.get('relation_step_interval', legacy_step_interval))

# Backward-compatible aliases used in the existing training loop.
num_steps = relation_num_steps
step_interval = relation_step_interval
learning_rate = config['learning_rate']
max_seq_length = config['max_seq_length']
batch_size = config['batch_size']
batch_size_inference = config['batch_size_inference']
model_name_or_path = config['model_name_or_path']
dataset_name = config['dataset_name']
variant_name = config['variant_name']

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

base_model = config.get("base_model", "t5").lower()

if base_model == "t5":
    main_tok_name = config.get("t5_model_name", "t5-base")
else:
    main_tok_name = model_name_or_path

tokenizer = AutoTokenizer.from_pretrained(
    main_tok_name,
    model_max_length=max_seq_length,
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.unk_token

# Use T5 tokenizer for EDU encoding (updated from BART for consistency)
# Fall back to old config name for backward compatibility
edu_tok_name = config.get("t5_prefix_model_name", config.get("t5_model_name", config.get("bart_prefix_model_name", model_name_or_path)))
edu_tokenizer = AutoTokenizer.from_pretrained(
    edu_tok_name,
    model_max_length=max_seq_length,
)
from pipeline.helpers import (
    rel_id_to_name,
    _normalize_ws,
    _strip_boundary_punct,
    extract_component_spans_and_labels,
    _char_span_to_token_range,
    _normalize_span_label_for_id,
    build_predicted_span_batch_for_biaffine,
)
from pipeline.component_stage import (
    perform_component_inference_tanl,
    train_component_generator_tanl,
)

from pipeline.relation_stage import (
    perform_inference_new,
)
import subprocess


def maybe_bootstrap_and_freeze_relation_encoder(model, cfg, component_artifacts):
    """
    Optionally initialize relation-stage T5 encoder from stage-1 component checkpoint,
    then freeze only encoder-side parameters for stage-2 training.
    """
    relation_only_biaffine = bool(
        cfg.get("use_biaffine_relation_head", False) and cfg.get("relation_only_mode", False)
    )
    if not relation_only_biaffine:
        return None

    reuse_stage1_encoder = bool(cfg.get("reuse_stage1_encoder_for_relation", True))
    freeze_stage2_encoder = bool(cfg.get("freeze_t5_encoder_in_relation_stage", True))

    stage1_ckpt_dir = cfg.get("stage1_component_checkpoint_for_relation_encoder", None)
    if stage1_ckpt_dir is None and isinstance(component_artifacts, dict):
        stage1_ckpt_dir = component_artifacts.get("component_best_checkpoint")

    if reuse_stage1_encoder:
        if stage1_ckpt_dir is not None and os.path.isdir(stage1_ckpt_dir):
            stage1_model = T5ForConditionalGeneration.from_pretrained(stage1_ckpt_dir)
            stage1_sd = stage1_model.state_dict()

            relation_sd = model.model.state_dict()
            transferred = 0
            for k, v in stage1_sd.items():
                # Reuse only encoder-side weights (and shared token embeddings).
                if (k.startswith("encoder.") or k == "shared.weight") and k in relation_sd:
                    if relation_sd[k].shape == v.shape:
                        relation_sd[k] = v
                        transferred += 1

            model.model.load_state_dict(relation_sd, strict=False)
            del stage1_model
            print(
                f"Loaded stage-1 encoder weights into relation model from {stage1_ckpt_dir} "
                f"(matched tensors: {transferred})."
            )
        else:
            print(
                "Stage-1 encoder reuse is enabled but no valid component checkpoint was found; "
                "falling back to current relation encoder initialization."
            )

    if freeze_stage2_encoder:
        for p in model.model.encoder.parameters():
            p.requires_grad = False
        # T5 encoder consumes shared embeddings; freeze them as part of encoder reuse.
        if hasattr(model.model, "shared") and getattr(model.model, "shared") is not None:
            model.model.shared.weight.requires_grad = False
        print("Stage-2 encoder freeze enabled: T5 encoder + shared embeddings frozen.")

    return stage1_ckpt_dir


def perform_component_inference_tanl(
    model,
    dl,
    tanl_tokenizer,
    phase_name="Component Evaluation",
    output_dir=None,
    step=None,
    save_predictions=False,
    max_gen_length=None,
):
    model.eval()
    evaluator = BatchEvaluator()
    pbar = tqdm(dl, desc=phase_name, unit="batch")

    total_loss = 0.0
    n_batches = 0
    all_pairs = []

    for batch in pbar:
        batch = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }

        raw_labels = batch["labels"].clone()
        labels_for_loss = raw_labels.clone()
        labels_for_loss[labels_for_loss == tanl_tokenizer.pad_token_id] = -100

        with torch.no_grad():
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=labels_for_loss,
            )
            loss = out.loss

            gen_ids = model.generate(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                max_length=int(max_gen_length if max_gen_length is not None else max_seq_length),
                num_beams=4,
            )

        total_loss += float(loss.item())
        n_batches += 1
        pbar.set_postfix({"loss": f"{loss:.4f}"})

        inputs_text = tanl_tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=True)
        preds = tanl_tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        labels = tanl_tokenizer.batch_decode(raw_labels, skip_special_tokens=True)

        for t, p in zip(labels, preds):
            tqdm.write(f"True:{t}\nPred:{p}\n{'-'*80}\n")

        pred_proc = [decode_tanl_v2(p) for p in preds]
        truth_proc = [decode_tanl_v2(t) for t in labels]
        evaluator.add_batch(
            [x[0] for x in truth_proc],
            [x[1] for x in truth_proc],
            [x[0] for x in pred_proc],
            [x[1] for x in pred_proc],
        )

        for src, t, p, true_item, pred_item in zip(inputs_text, labels, preds, truth_proc, pred_proc):
            true_components, true_relations = true_item
            pred_components, pred_relations = pred_item
            true_spans = extract_component_spans_and_labels(src, true_components)
            pred_spans = extract_component_spans_and_labels(src, pred_components)

            all_pairs.append(
                {
                    "source": src,
                    "true_tanl": t,
                    "pred_tanl": p,
                    "true_components": true_components,
                    "pred_components": pred_components,
                    "true_relations": true_relations,
                    "pred_relations": pred_relations,
                    "true_span_extractions": true_spans,
                    "pred_span_extractions": pred_spans,
                }
            )

    pbar.close()
    results = evaluator.evaluate()
    results["loss"] = (total_loss / n_batches) if n_batches > 0 else 0.0

    if save_predictions and output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

        if step is not None:
            txt_path = os.path.join(output_dir, f"component_predictions_step_{step}.txt")
            json_path = os.path.join(output_dir, f"component_predictions_step_{step}.json")
        else:
            txt_path = os.path.join(output_dir, "component_predictions_test.txt")
            json_path = os.path.join(output_dir, "component_predictions_test.json")

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"Phase: {phase_name}\n")
            f.write(f"Results: {json.dumps(results, indent=2)}\n")
            f.write("=" * 100 + "\n\n")
            f.write(f"Total samples: {len(all_pairs)}\n\n")

            for i, pair in enumerate(all_pairs):
                f.write(f"--- Sample {i + 1} ---\n")
                f.write(f"Input: {pair['source']}\n")
                f.write(f"True TANL: {pair['true_tanl']}\n")
                f.write(f"Pred TANL: {pair['pred_tanl']}\n")
                f.write(f"True extracted spans: {pair['true_span_extractions']}\n")
                f.write(f"Pred extracted spans: {pair['pred_span_extractions']}\n")
                f.write("-" * 100 + "\n\n")

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "phase": phase_name,
                    "results": results,
                    "predictions": all_pairs,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        print(f"Component predictions saved to:\n  {txt_path}\n  {json_path}")

    return results


def train_component_generator_tanl(train_dl, dev_dl, test_dl, out_dir, tanl_tokenizer):
    do_train_comp = bool(config.get("do_train_component_generator", do_train))
    do_test_comp = bool(config.get("do_test_component_generator", do_test))
    comp_num_steps = int(config.get("component_num_steps", num_steps))
    comp_step_interval = int(config.get("component_step_interval", step_interval))
    comp_lr = float(config.get("component_learning_rate", learning_rate))
    comp_model_name = config.get("component_t5_model_name", config.get("t5_model_name", "t5-base"))
    comp_max_len = int(config.get("component_max_gen_length", max_seq_length))

    model = T5ForConditionalGeneration.from_pretrained(comp_model_name).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=comp_lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: max(0.0, 1 - step / max(1, comp_num_steps)),
    )

    comp_out_dir = os.path.join(out_dir, "component_generator")
    best_ckpt_dir = os.path.join(comp_out_dir, "best_checkpoint")
    os.makedirs(comp_out_dir, exist_ok=True)

    best_score = -1.0

    if do_train_comp:
        print("=== Starting component TANL training (unmodified T5) ===")
        global_step = 0
        train_iter = iter(train_dl)
        pbar = tqdm(total=comp_num_steps, desc="Component Training", unit="step")

        while global_step < comp_num_steps:
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_dl)
                batch = next(train_iter)

            batch = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }

            labels = batch["labels"].clone()
            labels[labels == tanl_tokenizer.pad_token_id] = -100

            model.train()
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=labels,
            )
            loss = out.loss
            loss.backward()
            optimizer.step()
            scheduler.step()

            global_step += 1
            pbar.update(1)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

            should_eval = (global_step % comp_step_interval == 0) or (global_step == comp_num_steps)
            if should_eval:
                val_res = perform_component_inference_tanl(
                    model,
                    dev_dl,
                    tanl_tokenizer,
                    phase_name=f"Component Dev @ step {global_step}",
                    output_dir=best_ckpt_dir,
                    step=global_step,
                    save_predictions=False,
                    max_gen_length=comp_max_len,
                )

                comp_score = float(val_res.get("ACI_f1", 0.0)) + float(val_res.get("ACC_f1", 0.0))
                print(
                    f"[component step {global_step}] ACI_f1={val_res.get('ACI_f1', 0.0):.4f} "
                    f"ACC_f1={val_res.get('ACC_f1', 0.0):.4f} score={comp_score:.4f}"
                )

                if comp_score > best_score:
                    best_score = comp_score
                    if os.path.isdir(best_ckpt_dir):
                        shutil.rmtree(best_ckpt_dir)
                    os.makedirs(best_ckpt_dir, exist_ok=True)

                    model.save_pretrained(best_ckpt_dir)
                    tanl_tokenizer.save_pretrained(best_ckpt_dir)
                    torch.save(optimizer.state_dict(), os.path.join(best_ckpt_dir, "optimizer.pt"))
                    torch.save(scheduler.state_dict(), os.path.join(best_ckpt_dir, "scheduler.pt"))
                    with open(os.path.join(best_ckpt_dir, f"component_val_results_{global_step}.json"), "w") as fh:
                        json.dump(val_res, fh, indent=4)
                    print(f"    new BEST component checkpoint saved (score={best_score:.4f})")
                else:
                    print("    component dev: no improvement")

        pbar.close()
        print("=== Component TANL training finished ===")

    if do_test_comp:
        if os.path.isdir(best_ckpt_dir):
            eval_model = T5ForConditionalGeneration.from_pretrained(best_ckpt_dir).to(device)
            print(f"Testing best component checkpoint at {best_ckpt_dir}")
        else:
            if not do_train_comp:
                print("No component checkpoint found and component training is disabled; skipping component test.")
                return {
                    "component_output_dir": comp_out_dir,
                    "component_best_checkpoint": best_ckpt_dir,
                    "component_test_skipped": True,
                }
            eval_model = model
            print("No component best checkpoint found; testing current component model.")

        test_res = perform_component_inference_tanl(
            eval_model,
            test_dl,
            tanl_tokenizer,
            phase_name="Final Component Testing",
            output_dir=best_ckpt_dir if os.path.isdir(best_ckpt_dir) else comp_out_dir,
            save_predictions=True,
            max_gen_length=comp_max_len,
        )

        score_path_dir = best_ckpt_dir if os.path.isdir(best_ckpt_dir) else comp_out_dir
        with open(os.path.join(score_path_dir, "component_test_scores.json"), "w") as fh:
            json.dump(test_res, fh, indent=4)

        print("Component Test Results:")
        for k, v in test_res.items():
            if isinstance(v, (int, float)):
                print(f"{k:20}: {v:.4f}")
            else:
                print(f"{k:20}: {v}")

    return {
        "component_output_dir": comp_out_dir,
        "component_best_checkpoint": best_ckpt_dir,
    }

def perform_inference_new(
    model,
    dl,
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
):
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
        # Move all inputs to device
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
            # Preserve the original gold supervision tensors before strict predicted-span replacement.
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

        # Save unmasked labels for decoding later
        raw_labels = batch["labels"].clone()

        # Mask padding for loss computation (same as training)
        batch["labels"][batch["labels"] == tokenizer.pad_token_id] = -100

        with torch.no_grad():
            # Forward pass for loss
            out = model(**batch)
            loss = out.loss

        total_loss += loss.item()
        n_batches += 1
        
        pbar.set_postfix({'loss': f"{loss:.4f}"})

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
            # Generation evaluation (legacy TANL pipeline)
            with torch.no_grad():
                gen_ids = model.predict(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=raw_labels,  # only used for batch size in predict
                    EDU_graph=batch.get("EDU_graph"),
                    EDU_text_cat_idxs=batch.get("EDU_text_cat_idxs"),
                    EDU_text_cat_attn=batch.get("EDU_text_cat_attn"),
                    EDU_attn=batch.get("EDU_attn"),
                    EDU_index=batch.get("EDU_index"),
                )

            preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            labels = tokenizer.batch_decode(raw_labels, skip_special_tokens=True)

            # Print examples
            for t, p in zip(labels, preds):
                tqdm.write(f"True:{t}\nPred:{p}\n{'-'*80}\n")
                all_pairs.append({"true": t, "pred": p})

            # Evaluation metrics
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

        # Preserve precision/recall/F1 for both arc identification and labeled arc scoring.
        results = {
            "loss": safe_div(total_loss, n_batches),
            "arc_threshold": float(arc_threshold),
            "ARI_P": float(arc_p),
            "ARI_R": float(arc_r),
            "ARI": float(arc_f1),
            "ARC_P": float(labeled_p),
            "ARC_R": float(labeled_r),
            "ARC": float(labeled_f1),
            "ARC_F1": float(labeled_f1),
        }
        if use_predicted_spans and len(strict_eval_batches) > 0:
            results["strict_all_gold_relation_eval"] = True
            results["strict_ARI_P"] = float(arc_p)
            results["strict_ARI_R"] = float(arc_r)
            results["strict_ARI"] = float(arc_f1)
            results["strict_ARC_P"] = float(labeled_p)
            results["strict_ARC_R"] = float(labeled_r)
            results["strict_ARC"] = float(labeled_f1)
            results["strict_ARC_F1"] = float(labeled_f1)
    else:
        results = evaluator.evaluate()

    # Save predictions to file if requested
    if save_predictions and output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        
        # Save readable text file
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

        # Save structured JSON for programmatic analysis
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({
                "phase": phase_name,
                "results": results,
                "predictions": all_pairs
            }, f, indent=2, ensure_ascii=False)

        print(f"Predictions saved to:\n  {txt_path}\n  {json_path}")

    return results

def main():
    # load raw data using path_data_dir from config
    data_dir = config.get("path_data_dir", "./data/AAEC/cleaned_data/")
    train_js = json.load(open(os.path.join(data_dir, "data.train.json")))
    print("Sample raw train data:", train_js[0])
    dev_js   = json.load(open(os.path.join(data_dir, "data.dev.json")))
    test_js  = json.load(open(os.path.join(data_dir, "data.test.json")))

    print(f"Loaded {len(train_js)} training samples, {len(dev_js)} dev samples, {len(test_js)} test samples from {data_dir}.")
    # prepare prefix-augmented inputs and TANL targets

    component_tok_name = config.get("component_t5_model_name", config.get("t5_model_name", "t5-base"))
    component_tokenizer = AutoTokenizer.from_pretrained(
        component_tok_name,
        model_max_length=max_seq_length,
    )
    if component_tokenizer.pad_token is None:
        component_tokenizer.pad_token = (
            component_tokenizer.eos_token if component_tokenizer.eos_token is not None else component_tokenizer.unk_token
        )

    dataset_class_map = {
        "AAEC": AAECNew,
        "AAEC_v2": AAECV2New,
        "AbstRCT": AbstRCTNew,
    }
    dataset_class = dataset_class_map[resolved_dataset]

    # Create datasets
    train_dataset = dataset_class(config, tokenizer, "train", train_js, edu_tokenizer=edu_tokenizer)
    print("Sample processed dataset item:", train_dataset[0])
    dev_dataset   = dataset_class(config, tokenizer, "dev", dev_js, edu_tokenizer=edu_tokenizer)
    test_dataset  = dataset_class(config, tokenizer, "test", test_js, edu_tokenizer=edu_tokenizer)

    # Optional separate datasets for the component generation stage if tokenizer differs.
    if component_tok_name == main_tok_name:
        train_dataset_component = train_dataset
        dev_dataset_component = dev_dataset
        test_dataset_component = test_dataset
    else:
        train_dataset_component = dataset_class(config, component_tokenizer, "train", train_js, edu_tokenizer=edu_tokenizer)
        dev_dataset_component = dataset_class(config, component_tokenizer, "dev", dev_js, edu_tokenizer=edu_tokenizer)
        test_dataset_component = dataset_class(config, component_tokenizer, "test", test_js, edu_tokenizer=edu_tokenizer)

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Dev dataset size: {len(dev_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")

    # DataLoaders with collate_fn
    train_dl = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=train_dataset.collate_fn)
    dev_dl   = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, collate_fn=dev_dataset.collate_fn)
    test_dl  = DataLoader(test_dataset, batch_size=batch_size_inference, shuffle=False, collate_fn=test_dataset.collate_fn)

    train_dl_component = DataLoader(
        train_dataset_component,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=train_dataset_component.collate_fn,
    )
    dev_dl_component = DataLoader(
        dev_dataset_component,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=dev_dataset_component.collate_fn,
    )
    test_dl_component = DataLoader(
        test_dataset_component,
        batch_size=batch_size_inference,
        shuffle=False,
        collate_fn=test_dataset_component.collate_fn,
    )


    sample_batch = next(iter(train_dl))
    print("Sample batch keys:", list(sample_batch.keys()))
    for k, v in sample_batch.items():
        if isinstance(v, torch.Tensor):
            print(f"{k}: shape {v.shape}")
        else:
            print(f"{k}: type {type(v)}")

    

    denim_config = SimpleNamespace(**config)
    model = EDUPrefixGenT5(denim_config, tokenizer).to(device)
    print("Model loaded successfully!")





    # Print all trainable parameters to verify prefix params are included
    print("Trainable parameters (name, shape):")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(name, param.shape)

    # optimizer will be created later after optional encoder reuse/freezing

    # run training + checkpointing
    best_score = -1.0
    
    # Setup output directory (with shared root if provided)
    if shared_output_root:
        out_dir_name = run_name or f"{dataset_name}-{variant_name}"
        out_dir = os.path.join(shared_output_root, out_dir_name)
    else:
        out_dir_name = run_name or f"{dataset_name}-{variant_name}-{model_name_or_path}-steps{num_steps}-BS{batch_size}"
        out_dir = os.path.join("./results", out_dir_name)
    
    os.makedirs(out_dir, exist_ok=True)
    best_ckpt_dir = os.path.join(out_dir, "best_checkpoint")
    component_artifacts = None

    print(f"\n{'='*80}")
    print(f"STAGE SELECTION: stage={stage_to_run}")
    print(f"  - Stage 1 (Component):     {enable_stage1}")
    print(f"  - Stage 2 (Relation):      {enable_stage2}")
    print(f"Output directory:          {out_dir}")
    print(f"{'='*80}\n")

    def _resolve_component_checkpoint_dir(base_out_dir, explicit_dir=None):
        candidates = []
        if explicit_dir:
            candidates.append(explicit_dir)
        candidates.append(os.path.join(base_out_dir, "component_generator", "best_checkpoint"))
        parent_dir = os.path.dirname(base_out_dir.rstrip(os.sep))
        if parent_dir and parent_dir != base_out_dir:
            candidates.append(os.path.join(parent_dir, "component_generator", "best_checkpoint"))

        seen = set()
        for candidate in candidates:
            candidate = os.path.normpath(candidate)
            if candidate in seen:
                continue
            seen.add(candidate)
            if os.path.isdir(candidate):
                return candidate
        return None

    # STAGE 1: Train or load component generator
    if enable_stage1 and bool(config.get("enable_component_tanl_stage", True)):
        print(">>> STAGE 1: Component Generator Training <<<\n")
        component_artifacts = train_component_generator_tanl(
            train_dl_component,
            dev_dl_component,
            test_dl_component,
            out_dir=out_dir,
            tanl_tokenizer=component_tokenizer,
        )
    if component_artifacts is None and enable_stage2:
        resolved_component_ckpt = _resolve_component_checkpoint_dir(
            out_dir,
            config.get("component_checkpoint_dir"),
        )
        if resolved_component_ckpt is not None:
            component_artifacts = {"component_best_checkpoint": resolved_component_ckpt}

    # If this config contains a master "modes" list, automatically run selected stage-2 modes
    if enable_stage2 and isinstance(config.get("modes"), list):
        print("\nDetected component master config with modes; will trigger stage-2 runs for selected modes.")
        # determine component checkpoint path
        comp_ckpt_dir = None
        if isinstance(component_artifacts, dict):
            comp_ckpt_dir = component_artifacts.get("component_best_checkpoint")

        if not comp_ckpt_dir or not os.path.isdir(comp_ckpt_dir):
            raise ValueError(f"Component checkpoint not found at {comp_ckpt_dir}; cannot run stage-2 modes.")

        # For each mode marked run==true, invoke run.py recursively for stage 2
        for mode in config.get("modes", []):
            if not mode.get("run", False):
                continue
            mode_cfg = mode.get("config")
            mode_name = mode.get("name", os.path.splitext(os.path.basename(mode_cfg))[0])
            print(f"\n--- Launching stage-2 for mode: {mode_name} using config {mode_cfg} ---")
            cmd = [
                "python", "run.py",
                "--config", mode_cfg,
                "--stage", "2",
                "--shared-output", out_dir,
            ]
            # run and raise if failed
            ret = subprocess.run(cmd)
            if ret.returncode != 0:
                raise RuntimeError(f"Stage-2 run for mode {mode_name} failed (return code {ret.returncode})")
            print(f"Stage-2 mode {mode_name} completed successfully.")
        return
    elif component_checkpoint_provided and enable_stage2:
        print(f">>> STAGE 1: SKIPPED - Using provided component checkpoint <<<\n")
        resolved_component_ckpt = _resolve_component_checkpoint_dir(
            out_dir,
            config.get("component_checkpoint_dir"),
        )
        component_artifacts = {"component_best_checkpoint": resolved_component_ckpt} if resolved_component_ckpt else {"component_best_checkpoint": config.get("component_checkpoint_dir")}
    else:
        print(f">>> STAGE 1: SKIPPED (enable_stage1={enable_stage1}, enable_component={bool(config.get('enable_component_tanl_stage', True))}) <<<\n")

    relation_use_predicted_spans = bool(config.get("use_predicted_spans_for_relation_inference", False))
    relation_only_biaffine = bool(config.get("use_biaffine_relation_head", False) and config.get("relation_only_mode", False))
    relation_component_model = None
    relation_component_prediction_records = None
    if relation_use_predicted_spans:
        comp_ckpt_dir = None
        if isinstance(component_artifacts, dict):
            comp_ckpt_dir = component_artifacts.get("component_best_checkpoint")

        if comp_ckpt_dir is not None and os.path.isdir(comp_ckpt_dir):
            relation_component_model = T5ForConditionalGeneration.from_pretrained(comp_ckpt_dir).to(device)
            print(f"✓ Using component checkpoint: {comp_ckpt_dir}")

            comp_pred_path = os.path.join(comp_ckpt_dir, "component_predictions_test.json")
            if os.path.isfile(comp_pred_path):
                with open(comp_pred_path, "r", encoding="utf-8") as fh:
                    relation_component_prediction_records = json.load(fh).get("predictions", [])
                print(f"✓ Using saved component predictions: {comp_pred_path}")
        else:
            fallback_comp_model = config.get("component_t5_model_name", config.get("t5_model_name", "t5-base"))
            relation_component_model = T5ForConditionalGeneration.from_pretrained(fallback_comp_model).to(device)
            print(f"⚠ Component checkpoint not found; using base model: {fallback_comp_model}")
        relation_component_model.eval()

    if enable_stage2 and do_train:
        # Optionally bootstrap relation T5 encoder from stage-1 and freeze it.
        maybe_bootstrap_and_freeze_relation_encoder(model, config, component_artifacts)

        # Create optimizer over only trainable params (exclude frozen encoder/shared)
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: max(0.0, 1 - step / num_steps)
        )

        print(">>> STAGE 2: Relation Head Training <<<\n")
        print("=== Starting training loop ===")
        global_step   = 0
        best_score    = -1.0
        best_ckpt_dir = os.path.join(out_dir, "best_checkpoint")
        os.makedirs(out_dir, exist_ok=True)

        train_iter = iter(train_dl)          # infinite iterator over batches
        pbar = tqdm(total=num_steps, desc="Training", unit="step")

        first_grad_check = True
        skipped_no_grad_steps = 0
        while global_step < num_steps:
            # -------------------- 1. get next batch -----------------------
            try:
                batch = next(train_iter)
            except StopIteration:            # restart dataloader each epoch pass
                train_iter = iter(train_dl)
                batch = next(train_iter)

            # -------------------- 2. move + mask --------------------------
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            batch["labels"][batch["labels"] == tokenizer.pad_token_id] = -100

            # -------------------- 3. forward / backward -------------------
            model.train()
            torch.set_grad_enabled(True)
            optimizer.zero_grad(set_to_none=True)
            out  = model(**batch)
            loss = out.loss

            if loss is None:
                skipped_no_grad_steps += 1
                logger.warning(
                    f"[Step {global_step}] Encountered None loss; skipping this batch "
                    f"(skipped={skipped_no_grad_steps})."
                )
                global_step += 1
                pbar.update(1)
                continue

            if not isinstance(loss, torch.Tensor):
                loss = torch.as_tensor(loss, device=device)

            if not loss.requires_grad:
                skipped_no_grad_steps += 1
                logger.warning(
                    f"[Step {global_step}] Loss has no grad_fn (requires_grad=False); "
                    f"skipping this batch (skipped={skipped_no_grad_steps}, "
                    f"grad_enabled={torch.is_grad_enabled()})."
                )
                global_step += 1
                pbar.update(1)
                continue

            loss.backward()

            # Gradient check for prefix parameters after first backward
            if first_grad_check:
                print("\n[DEBUG] Checking gradients for prefix parameters after first backward pass...")
                for name, param in model.named_parameters():
                    if "prefix" in name:
                        print(f"Param: {name}, grad is not None: {param.grad is not None}")
                print("[DEBUG] End prefix gradient check.\n")
                first_grad_check = False

            optimizer.step()
            scheduler.step()

            global_step += 1
            pbar.update(1)
            
            # Extract loss components (relation-only mode)
            arc_loss = out.get('arc_loss', None)
            rel_loss = out.get('rel_loss', None)
            
            if arc_loss is not None and rel_loss is not None:
                # Biaffine mode: log arc and relation losses separately
                arc_val = arc_loss.item() if hasattr(arc_loss, 'item') else arc_loss
                rel_val = rel_loss.item() if hasattr(rel_loss, 'item') else rel_loss
                pbar.set_postfix(
                    loss=f"{loss.item():.4f}",
                    arc_loss=f"{arc_val:.4f}",
                    rel_loss=f"{rel_val:.4f}"
                )
                print(f"[Step {global_step}] Loss: {loss.item():.4f} | Arc: {arc_val:.4f} | Rel: {rel_val:.4f}")
            else:
                # Legacy generation mode
                pbar.set_postfix(loss=f"{loss.item():.4f}")
                print(f"[Step {global_step}] Loss: {loss.item():.4f}")

            # -------------------- 4. dev-eval & checkpoint --------------- 
            should_eval = (global_step % step_interval == 0) or (global_step == num_steps)
            if should_eval:
                os.makedirs(best_ckpt_dir, exist_ok=True)
                dev_threshold_grid = None
                if config.get("use_biaffine_relation_head", False) and config.get("relation_only_mode", False):
                    if config.get("dev_arc_threshold_sweep", True):
                        dev_threshold_grid = config.get(
                            "dev_arc_threshold_grid",
                            [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70],
                        )

                if config.get("use_biaffine_relation_head", False) and config.get("relation_only_mode", False):
                    val_res_oracle = perform_inference_new(
                        model,
                        dev_dl,
                        phase_name=f"Dev @ step {global_step} (Oracle spans)",
                        output_dir=best_ckpt_dir,
                        step=global_step,
                        save_predictions=False,
                        arc_threshold=float(config.get("arc_threshold", 0.5)),
                        arc_threshold_grid=None,
                        component_model=None,
                        component_tokenizer=None,
                        use_predicted_spans_for_relation=False,
                        component_num_beams=int(config.get("component_inference_num_beams", 4)),
                    )
                    val_res_strict = perform_inference_new(
                        model,
                        dev_dl,
                        phase_name=f"Dev @ step {global_step} (End-to-end strict)",
                        output_dir=best_ckpt_dir,
                        step=global_step,
                        save_predictions=False,
                        arc_threshold=float(config.get("arc_threshold", 0.5)),
                        arc_threshold_grid=dev_threshold_grid,
                        component_model=relation_component_model,
                        component_tokenizer=component_tokenizer,
                        use_predicted_spans_for_relation=relation_use_predicted_spans,
                        component_num_beams=int(config.get("component_inference_num_beams", 4)),
                    )

                    def _get_rel_scores(r):
                        ari = r.get("ARI", r.get("ARI_f1", r.get("arc_f1", 0.0)))
                        arc = r.get("ARC", r.get("ARC_f1", r.get("labeled_edge_f1", r.get("rel_macro_f1", 0.0))))
                        return float(ari), float(arc)

                    strict_ari, strict_arc = _get_rel_scores(val_res_strict)
                    oracle_ari, oracle_arc = _get_rel_scores(val_res_oracle)
                    rel_score = val_res_strict.get("strict_ARC", val_res_strict.get("strict_labeled_edge_f1", strict_arc))
                    # combine ARI + ARC (strict) as the combined score for ranking
                    comb_f1 = strict_ari + float(rel_score)
                    print(
                        f"\n[step {global_step}] dev strict thr={val_res_strict.get('arc_threshold', 0.5):.2f} "
                        f"ARI={strict_ari:.4f} rel_score={float(rel_score):.4f} score={comb_f1:.4f}"
                    )
                    print(
                        f"[step {global_step}] dev oracle ARI={oracle_ari:.4f} ARC={oracle_arc:.4f}"
                    )
                    config["best_dev_arc_threshold"] = float(
                        val_res_strict.get("arc_threshold", config.get("arc_threshold", 0.5))
                    )
                    with open(os.path.join(best_ckpt_dir, f"dev_results_oracle_{global_step}.json"), "w") as fh:
                        json.dump(val_res_oracle, fh, indent=4)
                    with open(os.path.join(best_ckpt_dir, f"dev_results_strict_{global_step}.json"), "w") as fh:
                        json.dump(val_res_strict, fh, indent=4)
                    with open(os.path.join(best_ckpt_dir, f"dev_results_{global_step}.json"), "w") as fh:
                        json.dump(
                            {
                                "oracle": val_res_oracle,
                                "strict": val_res_strict,
                            },
                            fh,
                            indent=4,
                        )
                    best_val_results_to_save = {
                        "oracle": val_res_oracle,
                        "strict": val_res_strict,
                    }
                else:
                    val_res = perform_inference_new(
                        model,
                        dev_dl,
                        phase_name=f"Dev @ step {global_step}",
                        output_dir=best_ckpt_dir,
                        step=global_step,
                        save_predictions=False,
                        arc_threshold=float(config.get("arc_threshold", 0.5)),
                        arc_threshold_grid=dev_threshold_grid,
                        component_model=relation_component_model,
                        component_tokenizer=component_tokenizer,
                        use_predicted_spans_for_relation=relation_use_predicted_spans,
                        component_num_beams=int(config.get("component_inference_num_beams", 4)),
                    )
                    # support both old (ARI_f1/ARC_f1) and new (ARI/ARC) keys
                    def _get_val(res, key):
                        return float(res.get(key, res.get(key + "_f1", 0.0)))

                    comb_f1 = (
                        _get_val(val_res, "ACI") + _get_val(val_res, "ACC") + _get_val(val_res, "ARI") + _get_val(val_res, "ARC")
                    )
                    print(f"\n[step {global_step}] dev combined F1 = {comb_f1:.4f}")
                    best_val_results_to_save = val_res

                if comb_f1 > best_score:                  # new best → save
                    best_score = comb_f1
                    if os.path.isdir(best_ckpt_dir):
                        shutil.rmtree(best_ckpt_dir)
                    os.makedirs(best_ckpt_dir, exist_ok=True)

                    torch.save(model.state_dict(), os.path.join(best_ckpt_dir, "pytorch_model.bin"))
                    tokenizer.save_pretrained(best_ckpt_dir)
                    torch.save(optimizer.state_dict(), os.path.join(best_ckpt_dir, "optimizer.pt"))
                    torch.save(scheduler.state_dict(), os.path.join(best_ckpt_dir, "scheduler.pt"))
                    print(f"    ✓ new BEST checkpoint saved  (F1={best_score:.4f})")
                    with open(os.path.join(best_ckpt_dir, f"val_results_{global_step}.json"), "w") as fh:
                        json.dump(best_val_results_to_save, fh, indent=4)
                else:
                    print("    (no improvement)")
        
        print("=== Training loop finished ===")
        pbar.close()
    elif not enable_stage2:
        print(">>> STAGE 2: SKIPPED (enable_stage2=False) <<<\n")
    else:
        print(">>> STAGE 2: SKIPPED (do_train=False) <<<\n")

    if enable_stage2 and do_test:
        print(f"\n{'='*80}")
        print(">>> STAGE 2: Relation Head Testing <<<")
        print(f"{'='*80}\n")
        print(f"Testing best checkpoint at {best_ckpt_dir}\n")

        # from models.model import EDUPrefixGenCopyReg
        # from types import SimpleNamespace
        # import json

        denim_config = SimpleNamespace(**config)
        best_model = EDUPrefixGenT5(denim_config, tokenizer).to(device)

        
        # Load saved weights
        state_path = os.path.join(best_ckpt_dir, "pytorch_model.bin")
        best_model.load_state_dict(
            torch.load(state_path, map_location=device),
            strict=True
        )
        # Optionally override encoder with stage-1 checkpoint and freeze encoder/shared
        maybe_bootstrap_and_freeze_relation_encoder(best_model, config, component_artifacts)
        # 3) evaluate
        test_res_oracle = None
        test_res_strict = None

        if relation_only_biaffine and relation_use_predicted_spans:
            test_res_oracle = perform_inference_new(
                best_model,
                test_dl,
                phase_name="Final Testing (Oracle spans)",
                output_dir=best_ckpt_dir,
                save_predictions=False,
                arc_threshold=float(config.get("best_dev_arc_threshold", config.get("arc_threshold", 0.5))),
                arc_threshold_grid=None,
                component_model=None,
                component_tokenizer=None,
                use_predicted_spans_for_relation=False,
                component_num_beams=int(config.get("component_inference_num_beams", 4)),
            )

            test_res_strict = perform_inference_new(
                best_model,
                test_dl,
                phase_name="Final Testing (End-to-end strict)",
                output_dir=best_ckpt_dir,
                save_predictions=True,
                arc_threshold=float(config.get("best_dev_arc_threshold", config.get("arc_threshold", 0.5))),
                arc_threshold_grid=None,
                component_model=relation_component_model,
                component_tokenizer=component_tokenizer,
                use_predicted_spans_for_relation=True,
                component_num_beams=int(config.get("component_inference_num_beams", 4)),
                component_prediction_records=relation_component_prediction_records,
            )

            with open(os.path.join(best_ckpt_dir, "best_checkpoint_test_score_oracle.json"), "w") as fh:
                json.dump(test_res_oracle, fh, indent=4)
            with open(os.path.join(best_ckpt_dir, "best_checkpoint_test_score_strict.json"), "w") as fh:
                json.dump(test_res_strict, fh, indent=4)
            with open(os.path.join(best_ckpt_dir, "best_checkpoint_test_score.json"), "w") as fh:
                json.dump(
                    {
                        "oracle": test_res_oracle,
                        "strict": test_res_strict,
                    },
                    fh,
                    indent=4,
                )

            print("Test Results (Oracle spans):")
            for k, v in test_res_oracle.items():
                if isinstance(v, (int, float)):
                    print(f"{k:20}: {v:.4f}")
                else:
                    print(f"{k:20}: {v}")

            print("\nTest Results (End-to-end strict):")
            for k, v in test_res_strict.items():
                if isinstance(v, (int, float)):
                    print(f"{k:20}: {v:.4f}")
                else:
                    print(f"{k:20}: {v}")
        else:
            test_res = perform_inference_new(
                best_model,
                test_dl,
                phase_name="Final Testing",
                output_dir=best_ckpt_dir,
                save_predictions=True,
                arc_threshold=float(config.get("best_dev_arc_threshold", config.get("arc_threshold", 0.5))),
                arc_threshold_grid=None,
                component_model=relation_component_model,
                component_tokenizer=component_tokenizer,
                use_predicted_spans_for_relation=relation_use_predicted_spans,
                component_num_beams=int(config.get("component_inference_num_beams", 4)),
                component_prediction_records=relation_component_prediction_records,
            )

            with open(os.path.join(best_ckpt_dir, "best_checkpoint_test_score.json"), "w") as fh:
                json.dump(test_res, fh, indent=4)

            print("Test Results:")
            for k, v in test_res.items():
                if isinstance(v, (int, float)):
                    print(f"{k:20}: {v:.4f}")
                else:
                    print(f"{k:20}: {v}")

    



if __name__ == "__main__":
    main()
