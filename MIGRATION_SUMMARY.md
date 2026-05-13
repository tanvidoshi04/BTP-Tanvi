# Migration Summary: BART to T5 Prefix Generation

## Overview
Successfully transitioned the DENIM-style argument mining system from using BART for prefix generation to using T5 for both prefix generation and main model. This ensures consistency between the prefix encoder and the main T5 model.

## Key Changes

### 1. **models/model.py** - Updated EDUPrefixGenT5 class
- **Import Change**: Replaced `from .prefix_gen_bart import PrefixGenBartForConditionalGeneration` with `from .prefix_gen_t5 import PrefixGenT5ForConditionalGeneration`
- **Prefix Model**: Replaced BART-based prefix generation with T5-based prefix generation
  - Old: `PrefixGenBartForConditionalGeneration` with `BartConfig`
  - New: `PrefixGenT5ForConditionalGeneration` with `T5Config`
- **Config Updates**:
  - Now uses `t5_prefix_model_name` config parameter (falls back to `t5_model_name`)
  - Uses `T5Config` instead of `BartConfig` for prefix model configuration
- **Variable Renaming**: Changed `self.bart_prefix_model` → `self.t5_prefix_model` for clarity

### 2. **models/model_copyutils.py** - Updated EDURoberta class
- **Import Addition**: Added `AutoTokenizer` import to support flexible tokenizer loading
- **Tokenizer Handling**: Updated to intelligently select tokenizer:
  - Prioritizes T5 tokenizer if `t5_prefix_model_name` is configured
  - Falls back to BART tokenizer for backward compatibility
  - Uses `AutoTokenizer` for generic model support
- **Removed BART-specific parameters**: Removed `add_prefix_space=True` parameter (BART-specific)

### 3. **run.py** - Updated EDU tokenizer initialization
- **Import Addition**: Added `AutoTokenizer` to imports
- **Tokenizer Migration**: 
  - Old: Used `BartTokenizerFast` with `add_prefix_space=True`
  - New: Uses `AutoTokenizer` to load T5 tokenizer by default
  - Falls back chain: `t5_prefix_model_name` → `t5_model_name` → old config parameters
- **Removed BART-specific parameters**: Removed `add_prefix_space=True`

### 4. **config/AAEC.json** - Added T5 prefix configuration
```json
"t5_prefix_model_name": "t5-base",
```
- New parameter allows specifying which T5 model to use for prefix generation
- Defaults to base T5 model

### 5. **config/AbstRCT.json** - Added missing T5 configuration
- Added all T5-related configuration parameters for consistency with AAEC.json
- Added `do_train`, `do_test`, `num_steps`, and other training parameters

## Architecture Changes

### Before (BART-based):
```
EDU Input → BART Encoder → EDU Embeddings → RGCN → Prefix
                                                      ↓
                                            T5 Model (injection into encoder/decoder)
```

### After (T5-based):
```
EDU Input → T5 Encoder → EDU Embeddings → RGCN → Prefix
                                                   ↓
                                         T5 Model (injection into encoder/decoder)
```

## Benefits of This Migration

1. **Consistency**: Both prefix generation and main model now use T5, eliminating potential incompatibilities
2. **Simplification**: Removes the need to maintain BART and T5 model compatibility
3. **Efficiency**: Single model architecture simplifies training and inference
4. **Flexibility**: Easy to swap T5 variants (t5-small, t5-large, etc.) independently

## Backward Compatibility

- Config files support both old `bart_prefix_model_name` and new `t5_prefix_model_name` parameters
- EDURoberta intelligently detects and uses appropriate tokenizer
- Existing checkpoints remain compatible (only new prefix model needs retraining)

## Configuration Notes

### New Parameters:
- `t5_prefix_model_name`: Specifies which T5 model to use for prefix generation (defaults to `t5_model_name`)

### Updated Configuration Example:
```json
{
  "t5_model_name": "t5-base",
  "t5_prefix_model_name": "t5-base",
  "use_prefix": true,
  "use_encoder_prefix": true,
  "use_decoder_prefix": true,
  "use_cross_prefix": true
}
```

## Testing Recommendations

1. Verify dataset loading with T5 tokenizer
2. Check prefix generation dimensions match T5 model architecture
3. Test model training loop convergence
4. Validate evaluation metrics against baseline
5. Test saving/loading of trained models

## Files Modified

1. `/models/model.py` - Core model initialization
2. `/models/model_copyutils.py` - EDURoberta tokenizer handling
3. `/run.py` - EDU tokenizer initialization
4. `/config/AAEC.json` - Added T5 prefix configuration
5. `/config/AbstRCT.json` - Added T5 and missing training configuration

## Migration Checklist

- [x] Replace BART prefix model with T5
- [x] Update imports
- [x] Update EDURoberta for T5 compatibility
- [x] Update tokenizer initialization
- [x] Update configuration files
- [x] Maintain backward compatibility
- [ ] Retrain models with new T5 prefix generation
- [ ] Validate on evaluation metrics
- [ ] Compare results with BART baseline
