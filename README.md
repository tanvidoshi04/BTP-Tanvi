# Argument Mining Pipeline: Component + Relation Stages

This repository implements a **two-stage neural argument mining pipeline** combining TANL component generation with biaffine relation prediction and optional discourse integration.

## Quick Start

```bash
# Run both component generation and all relation modes
python run.py --config config/AAEC_component.json --stage both

# Run component stage only
python run.py --config config/AAEC_component.json --stage 1

# Run relation stage only (with existing component checkpoint)
python run.py --config config/AAEC_vA_plain_relation.json --stage 2 \
    --component-checkpoint /path/to/component/checkpoint
```

If you already have the parent output directory from stage 1, you can skip `--component-checkpoint` and pass `--shared-output` instead; the code will look for `component_generator/best_checkpoint/` inside that tree.

## Pipeline Architecture

### Stage 1: Component Generation (TANL)
- Converts raw text to argumentative component sequences
- Input: Raw text tokens
- Output: Component labels (Premise, Claim, etc.) in TANL format

**Saved Metrics:** ACI/ACC precision, recall, F1, loss

### Stage 2: Relation Prediction
Uses the T5 encoder from stage 1 plus a biaffine relation head.

**Three Discourse Integration Modes:**

| Mode | Approach | Use Case |
|------|----------|----------|
| **vA: Plain** | Direct span pooling → biaffine head | Baseline, no discourse |
| **vB: RGCN** | EDU graph RGCN → discourse fusion → biaffine | Graph-aware discourse |
| **vC: Projector** | EDU graph RGCN → prefix conditioning | Prefix-tuned T5 encoder |

**Optional:** Component label embedding fusion with span representations

**Saved Metrics:** ARI/ARC precision, recall, F1, loss (oracle & strict modes)

## Results Directory Structure

```
results/{dataset}-{variant}/
├── component_generator/
│   └── best_checkpoint/
│       ├── pytorch_model.bin
│       ├── component_test_scores.json      # ACI/ACC metrics
│       └── component_val_results_*.json
│
├── {dataset}-vA_plain_relation/
│   └── best_checkpoint/                    # ARI/ARC metrics
├── {dataset}-vB_rgcn_spanfusion/
│   └── best_checkpoint/                    # ARI/ARC metrics
└── {dataset}-vC_projector_spanfusion/
    └── best_checkpoint/                    # ARI/ARC metrics
```

## Full Documentation

See [PIPELINE_AND_USAGE.md](PIPELINE_AND_USAGE.md) for:
- Detailed stage descriptions and control flow
- Complete command-line reference
- Configuration options for each dataset/mode
- Output format and interpretation
- Troubleshooting guide

## Repository Structure

- `run.py`: Main training/evaluation entrypoint
- `models/`: T5-based model, biaffine head, discourse modules
- `pipeline/`: Stage-specific training and evaluation logic
- `config/`: Dataset and mode configurations
- `data/`: Cleaned dataset files
- `discourse_graph/`: EDU parsing and discourse graph utilities
- `legacy/`: Archived code (see `legacy/LEGACY_INDEX.md`)

## Supported Datasets

- **AAEC:** Argument Annotation for Essays Corpus
- **AAEC_v2:** Enhanced AAEC dataset
- **AbstRCT:** Argument structures in medical abstracts

Switch datasets at runtime: `--dataset AAEC_v2` or `--dataset AbstRCT`

## Key Features

✅ Two-stage pipeline (component + relation)  
✅ Multiple discourse integration strategies  
✅ Multi-dataset support with runtime selection  
✅ Flexible stage execution (1, 2, or both)  
✅ Component encoder reuse in stage 2  
✅ Comprehensive metrics (precision, recall, F1, loss)  
✅ Oracle and strict evaluation modes for relations  

## Notes

- Component generation optimization: `CLEANUP_PLAN.md`
- Data preprocessing pipeline: `DATA_PREPROCESSING_PIPELINE.md`
- Discourse incorporation explained: `discourse_fusion_explanation.md`
