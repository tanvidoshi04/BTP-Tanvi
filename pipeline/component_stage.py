import os
import json
import shutil
from tqdm import tqdm
import torch
import torch.optim as optim
from transformers import T5ForConditionalGeneration

from discourse_graph.utils import decode_tanl_v2
from discourse_graph.evaluate import BatchEvaluator
from pipeline.helpers import (
    extract_component_spans_and_labels,
)


def perform_component_inference_tanl(
    model,
    dl,
    tanl_tokenizer,
    phase_name="Component Evaluation",
    output_dir=None,
    step=None,
    save_predictions=False,
    max_gen_length=None,
    max_seq_length=512,
    device=None,
    config=None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    # Component checkpoints should only retain component-generation metrics.
    keep_keys = {"ACI_precision", "ACI_recall", "ACI_f1", "ACC_precision", "ACC_recall", "ACC_f1", "loss"}
    results = {k: v for k, v in results.items() if k in keep_keys}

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


def train_component_generator_tanl(train_dl, dev_dl, test_dl, out_dir, tanl_tokenizer, config, max_seq_length=512, device=None):
    do_train_comp = bool(config.get("do_train_component_generator", config.get('do_train', True)))
    do_test_comp = bool(config.get("do_test_component_generator", config.get('do_test', True)))
    comp_num_steps = int(config.get("component_num_steps", config.get('num_steps', 5000)))
    comp_step_interval = int(config.get("component_step_interval", config.get('step_interval', 200)))
    comp_lr = float(config.get("component_learning_rate", config.get('learning_rate', 3e-5)))
    comp_model_name = config.get("component_t5_model_name", config.get("t5_model_name", "t5-base"))
    comp_max_len = int(config.get("component_max_gen_length", max_seq_length))

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
                    max_seq_length=max_seq_length,
                    device=device,
                    config=config,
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
            max_seq_length=max_seq_length,
            device=device,
            config=config,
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
