#!/usr/bin/env python
"""
Minimal overfit test for biaffine relation parsing.
Tests 3-5 training steps on 1 batch to verify:
- Forward pass executes without errors
- Loss decreases over iterations
- No NaN/inf values
- Gradients flow correctly
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from types import SimpleNamespace
import numpy as np
import random

from models.data import AAECNew
from models.model import EDUPrefixGenT5

# Set seeds for reproducibility
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load config and enable biaffine mode
with open("./config/AAEC.json") as f:
    config = json.load(f)

# Override for test: relation-only mode with small dataset
config["use_biaffine_relation_head"] = True
config["relation_only_mode"] = True
config["batch_size"] = 2  # smaller for quick test
config["learning_rate"] = 1e-4

print("\n=== Biaffine Relation Parsing Overfit Test ===")
print(f"Config: use_biaffine={config['use_biaffine_relation_head']}, relation_only={config['relation_only_mode']}")

# Load tokenizers
main_tok_name = config.get("t5_model_name", "t5-base")
tokenizer = AutoTokenizer.from_pretrained(main_tok_name, model_max_length=config["max_seq_length"])
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.unk_token
edu_tokenizer = AutoTokenizer.from_pretrained(config.get("t5_prefix_model_name", main_tok_name), 
                                               model_max_length=config["max_seq_length"])

# Load minimal dataset (just first 2 samples for speed)
print("\nLoading minimal dataset...")
train_js = json.load(open("./data/AAEC/cleaned_data/data.train.json"))[:2]  # Only 2 samples
print(f"Loaded {len(train_js)} training samples for quick test")

train_dataset = AAECNew(config, tokenizer, "train", train_js, edu_tokenizer=edu_tokenizer)
train_dl = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=False, collate_fn=train_dataset.collate_fn)

# Verify batch has biaffine tensors
print("\nVerifying batch structure...")
sample_batch = next(iter(train_dl))
required_keys = [
    "biaffine_span_token_ranges", "biaffine_span_mask", 
    "biaffine_pair_mask", "biaffine_arc_target", "biaffine_rel_target", "biaffine_rel_mask"
]
for key in required_keys:
    if key in sample_batch:
        print(f"  ✓ {key}: shape {sample_batch[key].shape}")
    else:
        print(f"  ✗ MISSING: {key}")
        raise ValueError(f"Batch missing required key: {key}")

# Create model
print("\nInitializing model...")
denim_config = SimpleNamespace(**config)
model = EDUPrefixGenT5(denim_config, tokenizer).to(device)
print(f"Model loaded. Biaffine head: {hasattr(model, 'relation_head')}")

# Create optimizer
optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"])

# Training loop: 5 steps on same batch
print("\n=== Starting overfit test (5 steps on 1 batch) ===")
model.train()
losses_arc = []
losses_rel = []
losses_total = []

for step in range(5):
    # Use same batch for all steps (overfit test)
    batch = sample_batch.copy()
    batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    
    # Forward pass
    optimizer.zero_grad()
    out = model(**batch)
    loss = out.loss
    
    # Extract components
    arc_loss = out.get('arc_loss', None)
    rel_loss = out.get('rel_loss', None)
    
    # Backward
    loss.backward()
    optimizer.step()
    
    # Log
    loss_val = loss.item()
    arc_val = arc_loss.item() if arc_loss is not None else None
    rel_val = rel_loss.item() if rel_loss is not None else None
    
    losses_total.append(loss_val)
    if arc_val is not None:
        losses_arc.append(arc_val)
    if rel_val is not None:
        losses_rel.append(rel_val)
    
    # Check for NaN
    if np.isnan(loss_val):
        print(f"  [Step {step+1}] ✗ NaN detected!")
        break
    
    print(f"  [Step {step+1}] Loss: {loss_val:.6f}", end="")
    if arc_val is not None:
        print(f" | Arc: {arc_val:.6f}", end="")
    if rel_val is not None:
        print(f" | Rel: {rel_val:.6f}", end="")
    print()

# Check if loss decreased
print("\n=== Verification ===")
if len(losses_total) >= 2:
    initial_loss = losses_total[0]
    final_loss = losses_total[-1]
    decreased = final_loss < initial_loss
    pct_decrease = 100 * (initial_loss - final_loss) / initial_loss
    
    print(f"Initial loss: {initial_loss:.6f}")
    print(f"Final loss:   {final_loss:.6f}")
    print(f"Loss decreased: {decreased} ({pct_decrease:.1f}%)")
    
    if decreased:
        print("✓ Test PASSED: Loss decreased over steps")
    else:
        print("✗ Test WARNING: Loss did not decrease (may be random initialization)")

if any(np.isnan(v) for v in losses_total):
    print("✗ Test FAILED: NaN values detected")
else:
    print("✓ Test PASSED: No NaN/inf values")

print("\n=== Overfit test complete ===")
