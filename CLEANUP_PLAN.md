# Repository Cleanup Plan (Step-by-Step)

This plan is focused on safe cleanup for the two-stage pipeline:
- Stage 1: TANL component identification
- Stage 2: Biaffine relation parsing (+ discourse integration variants)

## Step 1 (Completed): Safe artifact cleanup

Completed removals:
- Python cache directories: all `__pycache__/`
- Compiled artifacts: all `*.pyc`
- Accidental log file: `discourse_graph/=2.0` (pip output text, not source code)

Reason:
- These files are generated artifacts and not part of runtime logic.

## Step 2 (Completed): Runtime dependency audit and dead-file quarantine

Goal:
- Identify files that are not reachable from `run.py` and are not required by the active T5+baffine path.

Current candidates to review carefully:
- `run_old.py` (quarantined to `legacy/scripts/run_old.py`)
- `models/modeling_auto.py` (stub, already quarantined to `legacy/stub_quarantine/modeling_auto.py`)
- `downloadBART.py` (quarantined to `legacy/scripts/downloadBART.py`)
- `models/train_and_eval.py` (quarantined to `legacy/models/train_and_eval.py`)
- `t5init.py` (empty file, quarantined to `legacy/scripts/t5init.py`)

### Conservative pass status
- Completed: moved `models/modeling_auto.py` to `legacy/stub_quarantine/modeling_auto.py`
- Rationale: file contained placeholder-only content and had no runtime references from the active pipeline.

### Moderate pass status
- Completed: moved `run_old.py` to `legacy/scripts/run_old.py`
- Completed: moved `downloadBART.py` to `legacy/scripts/downloadBART.py`
- Completed: moved `t5init.py` to `legacy/scripts/t5init.py`
- Completed: moved `models/train_and_eval.py` to `legacy/models/train_and_eval.py`
- Validation: active modules still compile (`run.py`, `models/model.py`, `models/data.py`).

Action in this step:
- Move likely-unused files into a `legacy/` folder first (non-destructive), instead of deleting immediately.
- Keep all currently imported modules used by `run.py`, `models/model.py`, and `models/data.py`.

## Step 3: Folder organization

Proposed structure:
- `scripts/analysis/` for analysis scripts
- `scripts/tests/` for smoke and overfit scripts
- `scripts/data_prep/` for data-build and extraction utilities
- `legacy/` for retired code paths

Also add a small launcher doc that maps:
- training command
- evaluation command
- component-only command
- relation-only command

### Step 3 status
- Completed reorganization into `scripts/*`.
- Follow-up aggressive cleanup then moved those scripts to `legacy/unreachable_from_run/` because they are not in the `run.py` dependency closure.

## Step 4: Internal code hygiene in active path

Refactor targets:
- Split oversized `run.py` into:
  - `pipeline/component_stage.py`
  - `pipeline/relation_stage.py`
  - `pipeline/eval.py`
  - thin `run.py` CLI entrypoint
- Remove unused imports and dead helpers in active files.
- Preserve model behavior and config compatibility.

### Step 4 status
- Completed dead-code removal in `run.py`:
  - Removed unused import symbols (BART-only classes, unused aliases).
  - Removed unused `CustomDataset` class.
  - Removed unused legacy `perform_inference` helper.
  - Removed unused `_span_overlap` helper.
- Validation: `run.py`, `models/model.py`, `models/data.py`, `discourse_graph/evaluate.py`, and `discourse_graph/utils.py` compile successfully.

## Step 5: Validation and freeze

Validation checklist after each step:
- `smoke_test_biaffine_collate.py`
- short `run.py --config config/AAEC.json` dry run
- ensure checkpoint loading/testing path still works

### Aggressive pass status (requested)
- Quarantined 36 Python files not reachable from `run.py` into `legacy/unreachable_from_run/`.
- Full moved-file inventory is tracked in `legacy/unreachable_from_run/INDEX.md`.

Final deliverables:
- Clean directory layout
- Updated README with exact file map
- Removal log with rationale for each moved/deleted file
