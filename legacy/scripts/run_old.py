
#!/usr/bin/env python
import os
import json
import shutil
# import argparse
# import configparser
# import pickle
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import BartTokenizerFast, BartForConditionalGeneration, BartConfig, AutoTokenizer, T5ForConditionalGeneration, AutoModel
from tqdm import tqdm
import numpy as np
import random
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

#from utils.dataset import augment_with_prefix_and_tanl_target
from discourse_graph.utils import decode_tanl_v2, decode_anl
from discourse_graph.evaluate import BatchEvaluator
from models.model import EDUPrefixGenCopyReg
from types import SimpleNamespace
from models.data import AAECNew 
from models.model import EDUPrefixGenT5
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
with open(f"./config/AAEC.json") as f:
    config = json.load(f)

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
num_steps = config['num_steps']
step_interval = config['step_interval']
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
t5_prefix_name = config.get("t5_prefix_model_name", config.get("t5_model_name", "t5-base"))
edu_tok_name = config.get("t5_prefix_model_name", config.get("t5_model_name", config.get("bart_prefix_model_name", model_name_or_path)))
edu_tokenizer = AutoTokenizer.from_pretrained(
    edu_tok_name,
    model_max_length=max_seq_length,
)


# dataset class
class CustomDataset(Dataset):
    def __init__(self, enc_in, enc_tgt):
        self.enc_in  = enc_in
        self.enc_tgt = enc_tgt
    def __len__(self): return len(self.enc_in["input_ids"])
    def __getitem__(self, idx):
        return {
            "input_ids":      self.enc_in ["input_ids"][idx],
            "attention_mask": self.enc_in ["attention_mask"][idx],
            "labels":         self.enc_tgt["input_ids"][idx],
        }

#ADDED BY TANVI
import random
@torch.no_grad()
def perform_inference(model, dl, phase_name="Evaluation", output_dir=None, step=None):
    model.eval()
    evaluator = BatchEvaluator()
    pbar = tqdm(dl, desc=phase_name, unit="batch")
    #sampled_pairs = []
    
    for batch in pbar:
        # Move all inputs to device
        batch = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }

        # Forward pass (graph_idx is passed through kwargs)
        out = model(**batch)
        loss = out.get('loss')
        pbar.set_postfix({'loss': f"{loss:.4f}"})
        

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        
        # Generation with decoding constraints
        gen_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_seq_length,
            num_beams=4,
        )

        preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        labels = tokenizer.batch_decode(batch["labels"], skip_special_tokens=True)

        # Sample a few pairs from this batch
        # indices = random.sample(range(len(preds)), min(10, len(preds)))
        # for idx in indices:
        #     true_text, pred_text = labels[idx], preds[idx]
        #     true_comp, true_rel = decode_tanl(true_text)
        #     pred_comp, pred_rel = decode_tanl(pred_text)

        #     # ACC (component-level, type-aware)
        #     correct_comp_tuples = set(true_comp) & set(pred_comp)
        #     comp_precision = len(correct_comp_tuples) / len(pred_comp) if pred_comp else 0
        #     comp_recall = len(correct_comp_tuples) / len(true_comp) if true_comp else 0
        #     comp_f1 = (2 * comp_precision * comp_recall / (comp_precision + comp_recall)) if (comp_precision + comp_recall) else 0

        #     # ARC (relation-level, type-aware)
        #     correct_rel_tuples = set(true_rel) & set(pred_rel)
        #     rel_precision = len(correct_rel_tuples) / len(pred_rel) if pred_rel else 0
        #     rel_recall = len(correct_rel_tuples) / len(true_rel) if true_rel else 0
        #     rel_f1 = (2 * rel_precision * rel_recall / (rel_precision + rel_recall)) if (rel_precision + rel_recall) else 0

        #     # ACI (component-level, type-agnostic)
        #     true_comp_spans = {span for _, span in true_comp}
        #     pred_comp_spans = {span for _, span in pred_comp}
        #     correct_comp_spans = set(true_comp_spans) & set(pred_comp_spans)
        #     aci_precision = len(correct_comp_spans) / len(pred_comp_spans) if pred_comp_spans else 0
        #     aci_recall = len(correct_comp_spans) / len(true_comp_spans) if true_comp_spans else 0
        #     aci_f1 = (2 * aci_precision * aci_recall / (aci_precision + aci_recall)) if (aci_precision + aci_recall) else 0

        #     # ARI (relation-level, type-agnostic)
        #     true_rel_spans = {(e1, e2) for (e1, _), _, (e2, _) in true_rel}
        #     pred_rel_spans = {(e1, e2) for (e1, _), _, (e2, _) in pred_rel}
        #     correct_rel_spans = set(true_rel_spans) & set(pred_rel_spans)
        #     ari_precision = len(correct_rel_spans) / len(pred_rel_spans) if pred_rel_spans else 0
        #     ari_recall = len(correct_rel_spans) / len(true_rel_spans) if true_rel_spans else 0
        #     ari_f1 = (2 * ari_precision * ari_recall / (ari_precision + ari_recall)) if (ari_precision + ari_recall) else 0

        #     sampled_pairs.append((true_text, pred_text, aci_f1, comp_f1, ari_f1, rel_f1))


        # Print examples
        for t, p in zip(labels, preds):
            tqdm.write(f"True:{t}\nPred:{p}\n{'-'*80}\n")

        # Evaluation metrics
        proc = [decode_tanl_v2(p) for p in preds]
        truth_proc = [decode_tanl_v2(t) for t in labels]
        evaluator.add_batch(
            [x[0] for x in truth_proc], [x[1] for x in truth_proc],
            [x[0] for x in proc],        [x[1] for x in proc]
        )
    # Optionally save sampled pairs to file
    # if output_dir is not None:
    #     os.makedirs(output_dir, exist_ok=True)
    #     if phase_name.lower().startswith("dev"):
    #         fname = f"sampled_predictions_eval_step_{step}.txt" if step is not None else "sampled_predictions_eval.txt"
    #     else:
    #         fname = "sampled_predictions_test.txt"
    #     with open(os.path.join(output_dir, fname), "w", encoding="utf-8") as f:
    #         for true_text, pred_text, aci_f1, acc_f1, ari_f1, arc_f1 in sampled_pairs:
    #             f.write(
    #                 f"True: {true_text}\n"
    #                 f"Pred: {pred_text}\n"
    #                 f"ACI_F1: {aci_f1:.4f} ACC_F1: {acc_f1:.4f} ARI_F1: {ari_f1:.4f} ARC_F1: {arc_f1:.4f}\n"
    #                 + "-"*80 + "\n"
    #             )

    pbar.close()
    from collections import Counter

    # After all batches, aggregate stats
    # true_comp_types = Counter()
    # pred_comp_types = Counter()
    # true_rel_types = Counter()
    # pred_rel_types = Counter()

    # for true_text, pred_text, *_ in sampled_pairs:
    #     true_comp, true_rel = decode_tanl(true_text)
    #     pred_comp, pred_rel = decode_tanl(pred_text)
    #     # Component type counts
    #     for t, _ in true_comp:
    #         true_comp_types[t] += 1
    #     for t, _ in pred_comp:
    #         pred_comp_types[t] += 1
    #     # Relation type counts
    #     for _, rel_type, _ in true_rel:
    #         true_rel_types[rel_type] += 1
    #     for _, rel_type, _ in pred_rel:
    #         pred_rel_types[rel_type] += 1

    # print("\nComponent type counts (True):", dict(true_comp_types))
    # print("Component type counts (Pred):", dict(pred_comp_types))
    # print("Relation type counts (True):", dict(true_rel_types))
    # print("Relation type counts (Pred):", dict(pred_rel_types))
    return evaluator.evaluate()

def perform_inference_new(model, dl, phase_name="Evaluation", output_dir=None, step=None, save_predictions=False):
    model.eval()
    evaluator = BatchEvaluator()
    pbar = tqdm(dl, desc=phase_name, unit="batch")
    all_pairs = []
    for batch in pbar:
        # Move all inputs to device
        batch = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }

        # Save unmasked labels for decoding later
        raw_labels = batch["labels"].clone()

        # Mask padding for loss computation (same as training)
        batch["labels"][batch["labels"] == tokenizer.pad_token_id] = -100

        with torch.no_grad():
            # Forward pass for loss
            out = model(**batch)
            loss = out.loss
        
        pbar.set_postfix({'loss': f"{loss:.4f}"})

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        
        # Generation — use model.generate()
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
            f.write(f"Total samples: {len(all_pairs)}\n")
            f.write(f"Results: {json.dumps(results, indent=2)}\n")
            f.write("=" * 100 + "\n\n")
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

    # load raw data from cleaned_data
    train_js = json.load(open(f"./data/AAEC/cleaned_data/data.train.json"))
    print("Sample raw train data:", train_js[0])
    dev_js   = json.load(open(f"./data/AAEC/cleaned_data/data.dev.json"))
    test_js  = json.load(open(f"./data/AAEC/cleaned_data/data.test.json"))

    print(f"Loaded {len(train_js)} training samples, {len(dev_js)} dev samples, {len(test_js)} test samples.")
    # prepare prefix-augmented inputs and TANL targets

    # Create datasets
    train_dataset = AAECNew(config, tokenizer, "train", train_js, edu_tokenizer=edu_tokenizer)
    print("Sample processed dataset item:", train_dataset[0])
    dev_dataset   = AAECNew(config, tokenizer, "dev", dev_js, edu_tokenizer=edu_tokenizer)
    test_dataset  = AAECNew(config, tokenizer, "test", test_js, edu_tokenizer=edu_tokenizer)

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Dev dataset size: {len(dev_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")

    # DataLoaders with collate_fn
    train_dl = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=train_dataset.collate_fn)
    dev_dl   = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, collate_fn=dev_dataset.collate_fn)
    test_dl  = DataLoader(test_dataset, batch_size=batch_size_inference, shuffle=False, collate_fn=test_dataset.collate_fn)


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




    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: max(0.0, 1 - step / num_steps)
    )

    # run training + checkpointing
    best_score = -1.0
    out_dir = f"./results/{dataset_name}-{variant_name}-{model_name_or_path}" + \
              f"-steps{num_steps}-BS{batch_size}"
    os.makedirs(out_dir, exist_ok=True)
    best_ckpt_dir = os.path.join(out_dir, "best_checkpoint")

    if do_train:
        print("=== Starting training loop ===")
        global_step   = 0
        best_score    = -1.0
        best_ckpt_dir = os.path.join(out_dir, "best_checkpoint")
        os.makedirs(out_dir, exist_ok=True)

        train_iter = iter(train_dl)          # infinite iterator over batches
        pbar = tqdm(total=num_steps, desc="Training", unit="step")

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
            optimizer.zero_grad()
            out  = model(**batch)
            loss = out.loss
            loss.backward()
            optimizer.step()
            scheduler.step()

            global_step += 1
            pbar.update(1)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

            print(f"[Step {global_step}] Loss: {loss.item():.4f}")  # <-- Add here

            # -------------------- 4. dev-eval & checkpoint --------------- 
            should_eval = (global_step % step_interval == 0) or (global_step == num_steps)
            if should_eval:
                val_res = perform_inference_new(model, dev_dl, f"Dev @ step {global_step}", output_dir=best_ckpt_dir, step=global_step, save_predictions=False)
                comb_f1 = sum(val_res[k] for k in ["ACI_f1", "ACC_f1", "ARI_f1", "ARC_f1"])
                print(f"\n[step {global_step}] dev combined F1 = {comb_f1:.4f}")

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
                        json.dump(val_res, fh, indent=4)
                else:
                    print("    (no improvement)")
        
        print("=== Training loop finished ===")
        pbar.close()

    if do_test:
        print(f"\nTesting best checkpoint at {best_ckpt_dir}\n")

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
        # 3) evaluate
        test_res = perform_inference_new(best_model, test_dl, "Final Testing", output_dir=best_ckpt_dir, save_predictions=True)

        with open(os.path.join(best_ckpt_dir, "best_checkpoint_test_score.json"), "w") as fh:
            json.dump(test_res, fh, indent=4)

        print("Test Results:")
        for k, v in test_res.items():
            print(f"{k:20}: {v:.4f}")

    



if __name__ == "__main__":
    main()
