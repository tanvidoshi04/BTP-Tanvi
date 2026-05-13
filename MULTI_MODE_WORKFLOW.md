# Multi-Mode Workflow: Train Component Once, Run Stage-2 Multiple Times

This guide explains how to train the stage-1 component generator once, then reuse it to train multiple stage-2 relation models with different discourse integration modes (vA, vB, vC).

## Architecture

```
Stage 1 (Component Generator - TRAIN ONCE)
    ↓
    ├→ Stage 2 Mode A (vA_plain_relation)
    ├→ Stage 2 Mode B (vB_rgcn_spanfusion)  
    └→ Stage 2 Mode C (vC_projector_spanfusion)
```

## Workflow

### 1️⃣ Train Component Generator (Stage-1 Only)

Train the component generator once and save its checkpoint:

```bash
python run.py \
  --config ./config/AAEC_vA_plain_relation.json \
  --stage 1 \
  --shared-output ./results/multi_mode_experiment
```

**Output:**
```
./results/multi_mode_experiment/
  └── AAEC-vA_plain_relation_no_discourse_fusion_2_same/
      └── component_generator/
          └── best_checkpoint/  ← Component checkpoint saved here
```

**Config Notes:**
- Use any of the 3 configs (vA, vB, or vC) for stage-1 training
- Set `do_train: true` and `enable_component_tanl_stage: true` in config
- Set `do_test: false` or `do_train_component_generator: true` based on your needs

### 2️⃣ Train Stage-2 Models with Shared Component

Train each stage-2 model using the component checkpoint from step 1:

#### Mode A (Plain Relation - No Discourse)
```bash
python run.py \
  --config ./config/AAEC_vA_plain_relation.json \
  --stage 2 \
  --component-checkpoint ./results/multi_mode_experiment/AAEC-vA_plain_relation_no_discourse_fusion_2_same/component_generator/best_checkpoint \
  --shared-output ./results/multi_mode_experiment
```

#### Mode B (RGCN Discourse Integration)
```bash
python run.py \
  --config ./config/AAEC_vB_rgcn_spanfusion.json \
  --stage 2 \
  --component-checkpoint ./results/multi_mode_experiment/AAEC-vA_plain_relation_no_discourse_fusion_2_same/component_generator/best_checkpoint \
  --shared-output ./results/multi_mode_experiment
```

#### Mode C (Projector Discourse Fusion)
```bash
python run.py \
  --config ./config/AAEC_vC_projector_spanfusion.json \
  --stage 2 \
  --component-checkpoint ./results/multi_mode_experiment/AAEC-vA_plain_relation_no_discourse_fusion_2_same/component_generator/best_checkpoint \
  --shared-output ./results/multi_mode_experiment
```

**Output Structure:**
```
./results/multi_mode_experiment/
  ├── AAEC-vA_plain_relation_no_discourse_fusion_2_same/
  │   ├── component_generator/best_checkpoint/    ← Shared component
  │   └── best_checkpoint/                       ← Mode A relation head
  ├── AAEC-vB_plain_relation_rgcn_span_fusion_2/
  │   └── best_checkpoint/                       ← Mode B relation head
  └── AAEC-vC_plain_relation_projector_span_fusion_2/
      └── best_checkpoint/                       ← Mode C relation head
```

## CLI Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--config` | string | `./config/AAEC.json` | Path to config file |
| `--stage` | string | `both` | Which stage(s) to run: `1`, `2`, or `both` |
| `--component-checkpoint` | string | None | Path to pretrained component checkpoint (for stage-2 reuse) |
| `--shared-output` | string | None | Shared parent folder for all results |

## Config File Options

Add these to your JSON config to enable multi-mode workflow:

```json
{
  "stage": "both",                           // or "1" or "2"
  "component_checkpoint_dir": "/path/to/checkpoint",
  "shared_output_root": "./results/multi_mode_experiment",
  
  "do_train": true,
  "do_test": true,
  "enable_component_tanl_stage": true,
  "do_train_component_generator": false,
  "do_test_component_generator": false,
  "use_predicted_spans_for_relation_inference": true
}
```

## Stage Options

### `--stage 1` (Component Only)
- Trains stage-1 component generator
- Skips stage-2 training and testing
- **Use this:** For initial component training

### `--stage 2` (Relation Only)  
- Skips stage-1 training
- Requires `--component-checkpoint` to point to a trained component
- Trains stage-2 relation head with the provided component
- **Use this:** For training different stage-2 models with the same component

### `--stage both` (Default)
- Trains both stages sequentially
- **Use this:** For full end-to-end training with a single config

## Complete Example Script

Save as `run_multi_mode.sh`:

```bash
#!/bin/bash

SHARED_OUTPUT="./results/biaffine_multi_mode_v1"
COMPONENT_CHECKPOINT=""

# Step 1: Train component once
echo "=== Step 1: Training Component (Stage-1) ==="
python run.py \
  --config ./config/AAEC_vA_plain_relation.json \
  --stage 1 \
  --shared-output $SHARED_OUTPUT

# Get component checkpoint path
COMPONENT_CHECKPOINT="$SHARED_OUTPUT/AAEC-vA_plain_relation_no_discourse_fusion_2_same/component_generator/best_checkpoint"

# Step 2: Train Mode A
echo -e "\n=== Step 2: Training Stage-2 Mode A (Plain Relation) ==="
python run.py \
  --config ./config/AAEC_vA_plain_relation.json \
  --stage 2 \
  --component-checkpoint $COMPONENT_CHECKPOINT \
  --shared-output $SHARED_OUTPUT

# Step 3: Train Mode B
echo -e "\n=== Step 3: Training Stage-2 Mode B (RGCN) ==="
python run.py \
  --config ./config/AAEC_vB_rgcn_spanfusion.json \
  --stage 2 \
  --component-checkpoint $COMPONENT_CHECKPOINT \
  --shared-output $SHARED_OUTPUT

# Step 4: Train Mode C
echo -e "\n=== Step 4: Training Stage-2 Mode C (Projector) ==="
python run.py \
  --config ./config/AAEC_vC_projector_spanfusion.json \
  --stage 2 \
  --component-checkpoint $COMPONENT_CHECKPOINT \
  --shared-output $SHARED_OUTPUT

echo -e "\n=== All Modes Complete ===" 
echo "Results saved in: $SHARED_OUTPUT"
```

Run with:
```bash
chmod +x run_multi_mode.sh
./run_multi_mode.sh
```

## Benefits

✅ **Efficiency:** Train component only once, reuse for all modes  
✅ **Fair Comparison:** All modes use identical component predictions  
✅ **Organized Results:** All results in one shared folder structure  
✅ **Flexible:** Choose which stages/modes to run independently  
✅ **Reproducibility:** Shared component ensures consistent starting point

## Troubleshooting

### Error: "Component checkpoint not found"
- Verify the path provided to `--component-checkpoint` exists
- Check that it contains `pytorch_model.bin`

### Error: "Stage 2 requires component checkpoint"  
- When running stage 2 only (`--stage 2`), you must provide `--component-checkpoint`
- This ensures the correct component is used

### Results in different folders?
- Use `--shared-output` consistently across all stage-2 runs
- Or manually copy results to desired folder structure
