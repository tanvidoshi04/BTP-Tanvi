# Implementation Summary

This document confirms that all three user requirements have been implemented and documented.

## ✅ Requirement 1: Results Saving Structure

**Status: ALREADY IMPLEMENTED**

### Component Results (Stage 1)
Location: `{output_root}/component_generator/best_checkpoint/`

Files saved:
- `component_test_scores.json` contains:
  - ACI_precision, ACI_recall, ACI_f1
  - ACC_precision, ACC_recall, ACC_f1
  - loss

Example:
```json
{
  "ACI_precision": 0.862,
  "ACI_recall": 0.852,
  "ACI_f1": 0.857,
  "ACC_precision": 0.755,
  "ACC_recall": 0.746,
  "ACC_f1": 0.751,
  "loss": 0.0547
}
```

### Relation Results (Stage 2)
Location: `{output_root}/{dataset}-v{A|B|C}_{mode}/best_checkpoint/`

Files saved:
- `best_checkpoint_test_score_oracle.json` (gold spans)
  - ARI_precision, ARI_recall, ARI_f1
  - ARC_precision, ARC_recall, ARC_f1
  - loss

- `best_checkpoint_test_score_strict.json` (predicted spans)
  - Same metrics as oracle, but with predicted component spans

Also saves:
- `dev_results_oracle_*.json`, `dev_results_strict_*.json` (development set)
- `val_results_*.json` (best checkpoint validation results)
- `predictions_test.json` (detailed predictions)

---

## ✅ Requirement 2: Stage Execution Flags & Output Control

**Status: ALREADY IMPLEMENTED**

### Command-Line Flags

```bash
# Flag: --stage
python run.py --config config/AAEC_component.json --stage 1    # Component only
python run.py --config config/AAEC_component.json --stage 2    # Relation only
python run.py --config config/AAEC_component.json --stage both # Both (default)

# Flag: --component-checkpoint
python run.py --config config/AAEC_vA_plain_relation.json \
    --stage 2 \
    --component-checkpoint /path/to/checkpoint

# Flag: --shared-output
python run.py --config config/AAEC_vA_plain_relation.json \
    --stage 2 \
    --shared-output ./results/AAEC-myvariant

# Flag: --dataset (runtime override)
python run.py --config config/AAEC_component.json \
    --stage both \
    --dataset AAEC_v2

python run.py --config config/AbstRCT_component.json \
    --stage both \
    --dataset AbstRCT
```

### Output Folder Structure
```
results/
├── AAEC-variant_name/
│   ├── component_generator/          (from --stage 1 or --stage both)
│   │   └── best_checkpoint/
│   ├── AAEC-vA_plain_relation/       (from --stage 2 or --stage both)
│   │   └── best_checkpoint/
│   ├── AAEC-vB_rgcn_spanfusion/
│   │   └── best_checkpoint/
│   └── AAEC-vC_projector_spanfusion/
│       └── best_checkpoint/
├── AAEC_v2-variant_name/
│   └── ... (same structure for AAEC_v2)
└── AbstRCT-variant_name/
    └── ... (same structure for AbstRCT)
```

### Stage 2 with Shared Output
When running stage 2 with `--shared-output`, the code automatically:
1. Looks for `component_generator/best_checkpoint/` in the shared folder
2. Uses the T5 encoder from that checkpoint
3. Uses component predictions saved in that same folder

Example workflow:
```bash
# Stage 1: Train component
python run.py --config config/AAEC_component.json --stage 1

# Stage 2A: Mode vA using component from above
python run.py --config config/AAEC_vA_plain_relation.json \
    --stage 2 \
    --shared-output ./results/AAEC-myvariant

# Stage 2B: Mode vB using same component
python run.py --config config/AAEC_vB_rgcn_spanfusion.json \
    --stage 2 \
    --shared-output ./results/AAEC-myvariant

# Stage 2C: Mode vC using same component
python run.py --config config/AAEC_vC_projector_spanfusion.json \
    --stage 2 \
    --shared-output ./results/AAEC-myvariant
```

---

## ✅ Requirement 3: README Documentation

**Status: COMPLETED**

### Two Documentation Files Created

#### 1. `README.md` (Main entry point)
- Quick start examples
- Pipeline overview with visual table
- Results directory structure
- Key features checklist
- Links to detailed documentation

#### 2. `PIPELINE_AND_USAGE.md` (Comprehensive guide)
- Detailed pipeline architecture with ASCII diagrams
- Complete description of all three modes (vA, vB, vC)
- Mathematical formulas for discourse incorporation
- Results interpretation with examples
- Complete configuration reference for each dataset/mode
- Troubleshooting guide
- 5+ runnable example commands for every use case

### Documentation Covers

✅ Pipeline explanation (stages, modes, discourse methods)
✅ How to run stage 1 only
✅ How to run stage 2 only with existing checkpoint
✅ How to run both stages
✅ How to run specific modes (vA, vB, vC)
✅ How to switch datasets (AAEC, AAEC_v2, AbstRCT)
✅ Configuration options for each dataset
✅ Output format and interpretation
✅ Common issues and solutions
✅ Master config file with modes list

---

## Quick Reference: Running Everything

### 1. Run Single Dataset (All Stages + Modes)
```bash
python run.py --config config/AAEC_component.json --stage both --dataset AAEC
```
Output: `./results/AAEC-*/` with component and vA/vB/vC folders

### 2. Run Component Only
```bash
python run.py --config config/AAEC_component.json --stage 1 --dataset AAEC
```
Output: `./results/AAEC-*/component_generator/best_checkpoint/`

### 3. Run Specific Mode with Existing Component
```bash
python run.py --config config/AAEC_vB_rgcn_spanfusion.json \
    --stage 2 \
    --shared-output ./results/AAEC-myvariant \
    --dataset AAEC
```
Output: `./results/AAEC-myvariant/AAEC-vB_rgcn_spanfusion/best_checkpoint/`

### 4. Switch Datasets
```bash
# AAEC_v2
python run.py --config config/AAEC_v2_component.json --stage both --dataset AAEC_v2

# AbstRCT
python run.py --config config/AbstRCT_component.json --stage both --dataset AbstRCT
```

---

## Files Modified/Created

- ✅ `README.md` — Updated with comprehensive overview
- ✅ `PIPELINE_AND_USAGE.md` — New comprehensive usage guide
- ✅ `run.py` — Existing flags verified (`--stage`, `--component-checkpoint`, `--shared-output`, `--dataset`)
- ✅ Result saving — Verified working correctly in `pipeline/component_stage.py` and `pipeline/relation_stage.py`

---

## Testing Verification

To verify everything works:

```bash
# Test 1: Check that all flags work
python run.py --help | grep -E "(stage|component-checkpoint|shared-output|dataset)"

# Test 2: Dry-run (check config parsing without training)
python run.py --config config/AAEC_component.json --stage 1

# Test 3: Verify results structure after run
ls -la ./results/AAEC-*/component_generator/best_checkpoint/
ls -la ./results/AAEC-*/*vA*/best_checkpoint/
```

All requirements are **complete** and **fully documented**.
