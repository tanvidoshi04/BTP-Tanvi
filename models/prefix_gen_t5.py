import torch
from .modeling_t5 import T5ForConditionalGeneration


class PrefixGenT5ForConditionalGeneration(T5ForConditionalGeneration):
    """
    T5 generation wrapper that keeps DENIM `prefix` aligned during generation:
    - expands prefix for beam search / num_return_sequences
    - preserves prefix across decoding steps
    """

    def _index_first_dim(self, x, idx):
        if not torch.is_tensor(x):
            return x
        if x.dim() == 0:
            return x
        # Prefix tensors are expected to be batch-first.
        if x.size(0) == idx.size(0):
            return x
        return x.index_select(0, idx)

    def _expand_prefix(self, x, idx):
        if x is None:
            return None
        if torch.is_tensor(x):
            return self._index_first_dim(x, idx)
        if isinstance(x, dict):
            return {k: self._expand_prefix(v, idx) for k, v in x.items()}
        if isinstance(x, tuple):
            return tuple(self._expand_prefix(v, idx) for v in x)
        if isinstance(x, list):
            return [self._expand_prefix(v, idx) for v in x]
        return x

    def _expand_inputs_for_generation(self, input_ids, expand_size=1, is_encoder_decoder=False, **model_kwargs):
        # Build expansion index from original (pre-expanded) batch.
        bsz = input_ids.shape[0]
        expand_idx = (
            torch.arange(bsz, device=input_ids.device)
            .view(-1, 1)
            .repeat(1, expand_size)
            .view(-1)
        )

        input_ids, model_kwargs = super()._expand_inputs_for_generation(
            input_ids,
            expand_size=expand_size,
            is_encoder_decoder=is_encoder_decoder,
            **model_kwargs
        )

        prefix = model_kwargs.get("prefix", None)
        if prefix is not None:
            model_kwargs["prefix"] = self._expand_prefix(prefix, expand_idx)

        return input_ids, model_kwargs

    def _update_model_kwargs_for_generation(self, outputs, model_kwargs, is_encoder_decoder=False):
        # Keep prefix across generation steps.
        prefix = model_kwargs.get("prefix", None)
        model_kwargs = super()._update_model_kwargs_for_generation(
            outputs,
            model_kwargs,
            is_encoder_decoder=is_encoder_decoder,
        )
        if prefix is not None:
            model_kwargs["prefix"] = prefix
        return model_kwargs