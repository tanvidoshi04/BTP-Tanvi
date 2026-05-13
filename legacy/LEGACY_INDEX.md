# Legacy Quarantine Index

This folder contains files moved out of the active runtime path during repository cleanup.

## Moderate pass (Option 2)

Moved files:
- `run_old.py` -> `legacy/scripts/run_old.py`
- `downloadBART.py` -> `legacy/scripts/downloadBART.py`
- `t5init.py` -> `legacy/scripts/t5init.py`
- `models/train_and_eval.py` -> `legacy/models/train_and_eval.py`

Reasons:
- Not imported by the active pipeline rooted at `run.py`.
- Legacy runner/setup code or obsolete training entrypoint.
- Kept for traceability and rollback, not deleted.

## Conservative pass carryover
- `models/modeling_auto.py` -> `legacy/stub_quarantine/modeling_auto.py`

## Aggressive pass (unreachable from run.py)
- Quarantined all Python files that are outside the static local dependency closure of `run.py`.
- Location: `legacy/unreachable_from_run/`
- Inventory: `legacy/unreachable_from_run/INDEX.md`
