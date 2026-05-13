# Argument Mining Pipeline: Component + Relation Stages

## Overview

This project implements a **two-stage neural argument mining pipeline**:
- **Stage 1 (Component Generation):** T5 model trained to predict argumentative components (premise, claim, etc.) from raw text using TANL format.
- **Stage 2 (Relation Prediction):** Biaffine relation head trained to predict argument relations (support/attack) between component pairs, with optional discourse integration.

The pipeline supports multiple discourse incorporation modes and datasets (AAEC, AAEC_v2, AbstRCT).

---

## Pipeline Architecture

### Stage 1: Component Generation (TANL)
Converts raw text into component sequences using a T5 model.

```
Input: Raw text tokens
  ↓
T5 Encoder → T5 Decoder
  ↓
Output: TANL component labels (ACI, ACC, etc.)
```

**Output Metrics (saved in `component_generator/best_checkpoint/`):**
- ACI precision, recall, F1 (Argument Component Identification)
- ACC precision, recall, F1 (Argument Component Classification)
- Loss

---

### Stage 2: Relation Prediction
Uses the T5 encoder from stage 1 + a biaffine relation head for end-to-end relation prediction.

#### Three Discourse Integration Modes:

**Mode A: Plain Relation (no discourse)**
```
Text → T5 Encoder → Token representations
         ↓
    Span pooling (avg)
         ↓
    Biaffine Head → Arc + Relation predictions
```

**Mode B: RGCN Discourse Fusion**
```
Text → T5 Encoder → Token representations
         ↓                ↓
    EDU parsing      EDU text tokens
         ↓                ↓
    RGCN (L layers over EDU graph)
         ↓
    Discourse vectors D
         ↓
    Span pooling (avg) → Span-Discourse Attention
         ↓
    Span fusion (concat + linear or gate)
         ↓
    Biaffine Head → Arc + Relation predictions
```

**Mode C: Projector Prefix Conditioning**
```
EDU parsing → EDU text → RGCN → Discourse vectors D
                                 ↓
                            Projector MLP
                                 ↓
                            Prefix embeddings
                                 ↓
Text → T5 Encoder (with prefix) → Token representations
         ↓
    Span pooling (avg)
         ↓
    Biaffine Head → Arc + Relation predictions
```

**Optional Component Label Features:**
When `use_span_label_features=true`, predicted component labels are incorporated:
```
Span pooling → [span_repr ; component_label_embedding] → Linear fusion → enriched_span_repr
```

---

## Results Directory Structure

```
results/
└── {dataset_name}-{variant_name}/
    ├── component_generator/
    │   └── best_checkpoint/
    │       ├── pytorch_model.bin
    │       ├── component_test_scores.json    ← ACI/ACC metrics (loss, prec, recall, f1)
    │       ├── component_val_results_*.json  ← Dev checkpoints
    │       ├── component_predictions_test.json
    │       └── ...
    │
    ├── {dataset}-vA_plain_relation/
    │   └── best_checkpoint/
    │       ├── pytorch_model.bin
    │       ├── best_checkpoint_test_score_oracle.json    ← Oracle spans: ARI/ARC metrics
    │       ├── best_checkpoint_test_score_strict.json    ← Predicted spans: ARI/ARC metrics
    │       ├── best_checkpoint_test_score.json
    │       ├── val_results_*.json
    │       ├── predictions_test.json
    │       └── ...
    │
    ├── {dataset}-vB_rgcn_spanfusion/
    │   └── best_checkpoint/
    │       └── ... (same structure as vA)
    │
    └── {dataset}-vC_projector_spanfusion/
        └── best_checkpoint/
            └── ... (same structure as vA)
```

**Metrics Saved:**
- **Component (Stage 1):** ACI/ACC precision, recall, F1, loss
- **Relation (Stage 2):**
  - Oracle: ARI/ARC precision, recall, F1, loss (gold component spans)
  - Strict: ARI/ARC precision, recall, F1, loss (predicted component spans)

---

## How to Run

### Prerequisites

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure data is in place:
   - `./data/AAEC/cleaned_data/` (data.train.json, data.dev.json, data.test.json)
   - `./data/AAEC_v2/cleaned_data/` (similar structure)
   - `./data/AbstRCT/cleaned_data/` (similar structure)

3. Check available config files in `./config/`:
   - Component configs: `{AAEC,AAEC_v2,AbstRCT}_component.json`
   - Mode A: `{AAEC,AAEC_v2,AbstRCT}_vA_plain_relation.json`
   - Mode B: `{AAEC,AAEC_v2,AbstRCT}_vB_rgcn_spanfusion.json`
   - Mode C: `{AAEC,AAEC_v2,AbstRCT}_vC_projector_spanfusion.json`

---

### Basic Usage

#### 1. **Run Both Stages (Component + All Modes)**

```bash
python run.py \
    --config config/AAEC_component.json \
    --stage both \
    --dataset AAEC
```

This will:
- Stage 1: Train component generator
- Stage 2: Train all three modes (vA, vB, vC) using the component checkpoint

Output folder: `./results/AAEC-{variant_name}/`

---

#### 2. **Run Stage 1 Only (Component Generation)**

```bash
python run.py \
    --config config/AAEC_component.json \
    --stage 1 \
    --dataset AAEC
```

Output folder: `./results/AAEC-{variant_name}/component_generator/`

---

#### 3. **Run Stage 2 Only (Relation with Existing Component Checkpoint)**

```bash
python run.py \
    --config config/AAEC_vA_plain_relation.json \
    --stage 2 \
    --component-checkpoint /path/to/component/best_checkpoint \
    --dataset AAEC
```

If the component checkpoint already exists in the same saved run tree, you can omit `--component-checkpoint` and instead point `--shared-output` at the parent output directory. The code will resolve `component_generator/best_checkpoint/` automatically.

Or, if you want to use the component checkpoint from the same output folder as earlier runs:

```bash
python run.py \
    --config config/AAEC_vB_rgcn_spanfusion.json \
    --stage 2 \
    --shared-output ./results/AAEC-{variant_name} \
    --dataset AAEC
```

When `--shared-output` is specified, the code looks for `component_generator/best_checkpoint/` in that folder.

Output mode folder: `./results/AAEC-{variant_name}/{dataset}-vB_rgcn_spanfusion/`

---

#### 4. **Run Multiple Modes with a Single Command**

Create a master config file (e.g., `config/AAEC_master.json`) with a `modes` list:

```json
{
  "dataset": "AAEC",
  "variant_name": "allmodes_fused_15000_7500_B8_M1024",
  "path_data_dir": "./data/AAEC/cleaned_data/",
  "enable_component_tanl_stage": true,
  "do_train_component_generator": true,
  "do_test_component_generator": true,
  "modes": [
    {
      "name": "vA_plain_relation",
      "config": "config/AAEC_vA_plain_relation.json",
      "run": true
    },
    {
      "name": "vB_rgcn_spanfusion",
      "config": "config/AAEC_vB_rgcn_spanfusion.json",
      "run": true
    },
    {
      "name": "vC_projector_spanfusion",
      "config": "config/AAEC_vC_projector_spanfusion.json",
      "run": true
    }
  ]
}
```

Then run:
```bash
python run.py \
    --config config/AAEC_master.json \
    --stage both \
    --dataset AAEC
```

---

#### 5. **Switch Datasets at Runtime**

Change the dataset without modifying the config file:

```bash
# AAEC_v2
python run.py \
    --config config/AAEC_v2_component.json \
    --stage both \
    --dataset AAEC_v2

# AbstRCT
python run.py \
    --config config/AbstRCT_component.json \
    --stage both \
    --dataset AbstRCT
```

The `--dataset` flag automatically updates the data directory and dataset class.

---

### Configuration Options (in JSON config files)

#### Component Stage (Stage 1)

```json
{
  "dataset": "AAEC",
  "path_data_dir": "./data/AAEC/cleaned_data/",
  "variant_name": "multi_component_v1",
  "t5_model_name": "t5-base",
  "max_seq_length": 512,
  "batch_size": 8,
  "component_num_steps": 15000,
  "component_step_interval": 500,
  "component_learning_rate": 1e-4,
  "do_train_component_generator": true,
  "do_test_component_generator": true
}
```

#### Relation Stage (Stage 2)

**Mode A (Plain):**
```json
{
  "dataset": "AAEC",
  "path_data_dir": "./data/AAEC/cleaned_data/",
  "variant_name": "vA_plain_relation_no_discourse_fusion",
  "use_biaffine_relation_head": true,
  "relation_only_mode": true,
  "discourse_integration_mode": "none",
  "use_plain_encoder_for_relation": false,
  "stage1_component_checkpoint_for_relation_encoder": true,
  "num_steps": 7500,
  "step_interval": 250
}
```

**Mode B (RGCN):**
```json
{
  "use_biaffine_relation_head": true,
  "relation_only_mode": true,
  "discourse_integration_mode": "rgcn",
  "discourse_fusion_type": "concat",
  "discourse_fusion_num_heads": 8,
  "graph_layer": 2,
  "use_span_label_features": false
}
```

**Mode C (Projector Prefix):**
```json
{
  "use_biaffine_relation_head": true,
  "relation_only_mode": true,
  "discourse_integration_mode": "projector",
  "use_encoder_prefix": true,
  "use_cross_prefix": false,
  "use_decoder_prefix": false,
  "prefix_length": 20
}
```

---

## Output Interpretation

### Component Test Scores
**File:** `results/{dataset}-{variant}/component_generator/best_checkpoint/component_test_scores.json`

```json
{
  "ACI_precision": 0.92,
  "ACI_recall": 0.89,
  "ACI_f1": 0.905,
  "ACC_precision": 0.88,
  "ACC_recall": 0.85,
  "ACC_f1": 0.865,
  "loss": 0.0234
}
```

- **ACI:** Identifies argumentative components (presence of components in text)
- **ACC:** Classifies component types (Premise, Claim, etc.)

### Relation Test Scores (Oracle Mode)
**File:** `results/{dataset}-{variant}/{mode}/best_checkpoint/best_checkpoint_test_score_oracle.json`

```json
{
  "ARI": 0.78,
  "ARI_precision": 0.81,
  "ARI_recall": 0.75,
  "ARC": 0.72,
  "ARC_precision": 0.76,
  "ARC_recall": 0.68,
  "loss": 0.215
}
```

- **ARI:** Argument Relation Identification (arc prediction, ignoring relation labels)
- **ARC:** Argument Relation Classification (arc + relation label prediction)

### Relation Test Scores (Strict Mode)
**File:** `results/{dataset}-{variant}/{mode}/best_checkpoint/best_checkpoint_test_score_strict.json`

Same metrics as oracle, but evaluated with **predicted component spans** (end-to-end).

---

## Comparing Modes

To compare the three modes on AAEC:

1. Run all modes:
```bash
python run.py --config config/AAEC_master.json --stage both --dataset AAEC
```

2. Compare results:
```bash
cat ./results/AAEC-*/*/best_checkpoint/best_checkpoint_test_score_strict.json | jq .ARC
```

---

## Common Issues & Solutions

### Issue: "Component checkpoint not found"
**Solution:** Ensure stage 1 is run first (`--stage both` or `--stage 1`), or provide `--component-checkpoint` explicitly.

### Issue: "Data directory not found"
**Solution:** 
1. Check that cleaned data exists in `./data/{DATASET}/cleaned_data/`
2. Verify the `path_data_dir` in your config file
3. Use `--dataset` flag to override at runtime

### Issue: Out of memory
**Solution:** Reduce `batch_size` or `max_seq_length` in the config file.

### Issue: Slow training
**Solution:** 
- Increase `step_interval` to evaluate less frequently
- Use `DataLoader` with `num_workers > 0`
- Ensure GPU is being used (`torch.cuda.is_available()`)

---

## References

- **Component Stage:** TANL format (Task-oriented Natural Language generation)
- **Relation Stage:** Biaffine relation heads for structured prediction
- **Discourse Integration:** 
  - RGCN: Relational Graph Convolutional Networks over EDU graphs
  - Projector: Prefix-tuning conditioning for T5 encoders

For more details, see:
- `discourse_fusion_explanation.md` — Mathematical explanation of discourse incorporation
- `models/model.py` — Main model implementation
- `pipeline/` — Stage-specific training and evaluation logic

