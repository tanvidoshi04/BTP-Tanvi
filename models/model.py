import logging, os
from sys import prefix
import numpy as np
import torch
import torch.nn as nn
from transformers.utils import ModelOutput
from transformers import AutoConfig
from .model_copyutils import  EDURoberta, BartWithPointer, T5WithPrefix
from .prefix_gen_t5 import PrefixGenT5ForConditionalGeneration
from .projector import Projector
from .relation_parser import RelationBiaffineHead
import torch.nn.functional as F
from transformers import BartConfig, T5Config

from models.dataset_specs import get_dataset_spec, normalize_dataset_name

logger = logging.getLogger(__name__)

class GenerativeModel(nn.Module):
    def __init__(self, config, tokenizer):
        super().__init__()
        self.config = config
        self.tokenizer = tokenizer

        base_model = getattr(config, "base_model", "bart").lower()
        if base_model == "t5" or hasattr(config, "t5_model_name"):
            self.model = EDUPrefixGenT5(config, tokenizer)
        else:
            self.model = EDUPrefixGenCopyReg(config, tokenizer)


    def forward(self, batch):
        return self.model(**batch)
        
    def predict(self, batch):
        return self.model.predict(**batch)
    

    def save_model(self, save_path):
        """
        This save model is created mainly in case we need partial save and load. Such as cases with pretraining.
        """
        self.model.save_model(save_path)

    def load_model(self, load_path):
        """
        This load model is created mainly in case we need partial save and load. Such as cases with pretraining.
        """
        self.model.load_model(load_path)


class EDUPrefixGenBase(nn.Module):
    def __init__(self, config, tokenizer):
        super().__init__()
        """
        Need to init by class
        """

    def get_EDU_embedding(self, EDU_graph, EDU_text_cat_idxs, EDU_text_cat_attn, EDU_attn, EDU_index):
        return self.EDU_model.get_encoder_output(EDU_graph, EDU_text_cat_idxs, EDU_text_cat_attn, EDU_attn, EDU_index)
    
    def set_output_embeddings(self, new_embeddings):
        self.model.lm_head = new_embeddings

    def get_output_embeddings(self):
        return self.model.lm_head

    def init_weights(self, module):
        """Initialize the weights"""
        if isinstance(module, nn.Linear):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=0.01)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.01)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def init_embedding(self):

        dataset_name = normalize_dataset_name(getattr(self.config, "dataset", "AAEC"))
        spec = get_dataset_spec(dataset_name)
        label_dict = {i: label for i, label in enumerate(spec["model_label_tokens"])}

        label_dict = {i: self.tokenizer.convert_tokens_to_ids(self.tokenizer.tokenize(v)) for i, v in label_dict.items()}
        label_emb = []
        input_embeds = self.model.get_input_embeddings()
        # print("input_embeds", type(input_embeds))
        for i in range(len(label_dict)):
            label_emb.append(
                torch.index_select(input_embeds.weight, 0, torch.tensor(label_dict[i])).mean(dim=0))
        label_emb = torch.stack(label_emb)


        prompt_embedding = nn.Embedding(int(spec["prompt_token_size"]), input_embeds.weight.size(1), 0)
        self.init_weights(prompt_embedding)

        # label prompt mask
        prompt_emb = prompt_embedding.weight[:, :]
        self.embedding = prompt_Embedding(self.config, input_embeds, label_emb, prompt_emb, self.tokenizer)
        self.model.set_input_embeddings(self.embedding)

        output_embeddings = OutputEmbedding(self.get_output_embeddings().bias)
        output_embeddings.weight = self.embedding.weight
        vocab_size = output_embeddings.bias.size(0)
        assert self.vocab_size == vocab_size, print("self.vocab_size", self.vocab_size, "vocab_size", vocab_size)
        output_embeddings.bias.data = F.pad(output_embeddings.bias.data,
                                            (0, self.embedding.size - output_embeddings.bias.shape[0],), "constant", 0)
        self.set_output_embeddings(output_embeddings)
        self.model_config.vocab_size = self.embedding.size
        self.model.config.vocab_size = self.embedding.size  # Also update the underlying model's config
        self.model._resize_final_logits_bias(self.embedding.size)

    def get_prefix(self, EDU_embedding):
        batch_size = EDU_embedding[0].size(0)
        prefix_len = getattr(self.model_config, "prefix_length", getattr(self.config, "prefix_length", 20))
        device = EDU_embedding[0].device

        input_tokens = torch.arange(prefix_len, device=device).long()
        input_tokens = input_tokens.unsqueeze(0).expand(batch_size, -1)
        input_embeds = self.wte(input_tokens)  # bz, prefix_len, dim
        prefix = {}
        if not self.model_config.use_prefix:
            return prefix

        if getattr(self.model_config, "use_encoder_prefix", False):
            prefix["encoder_prefix"] = self.enc_prefix_projector.project(EDU_embedding, input_embeds)
        if getattr(self.model_config, "use_cross_prefix", False):
            prefix["cross_prefix"] = self.cross_prefix_projector.project(EDU_embedding, input_embeds)
        if getattr(self.model_config, "use_decoder_prefix", False):
            prefix["decoder_prefix"] = self.dec_prefix_projector.project(EDU_embedding, input_embeds)

        return prefix

    def _encode_with_prefix(self, input_ids, attention_mask,
                            EDU_graph, EDU_text_cat_idxs, EDU_text_cat_attn, EDU_attn, EDU_index):
        EDU_embedding = self.get_EDU_embedding(EDU_graph, EDU_text_cat_idxs, EDU_text_cat_attn, EDU_attn, EDU_index)
        prefix = self.get_prefix(EDU_embedding)
        encoder = self.model.get_encoder()
        encoder_outputs = encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prefix=prefix,
            return_dict=True,
        )
        return encoder_outputs.last_hidden_state, prefix

    def _encode_plain(self, input_ids, attention_mask):
        encoder = self.model.get_encoder()
        encoder_outputs = encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        return encoder_outputs.last_hidden_state

    @staticmethod
    def _first_layer_prefix_to_memory(prefix_tuple):
        # prefix_tuple: (key, value) with shape (B, L, P, H, D)
        if prefix_tuple is None:
            return None
        if not isinstance(prefix_tuple, tuple) or len(prefix_tuple) != 2:
            return None

        p_key, p_value = prefix_tuple
        if p_key is None or p_value is None or p_key.dim() != 5 or p_value.dim() != 5:
            return None

        key_l0 = p_key[:, 0]  # (B, P, H, D)
        val_l0 = p_value[:, 0]  # (B, P, H, D)

        bsz, pref_len, n_heads, head_dim = key_l0.shape
        d_model = n_heads * head_dim
        key_mem = key_l0.reshape(bsz, pref_len, d_model)
        val_mem = val_l0.reshape(bsz, pref_len, d_model)
        return 0.5 * (key_mem + val_mem)

    def _fuse_span_with_discourse(self, span_reprs, span_mask, discourse_reprs, discourse_mask):
        # span_reprs: (B, S, D), discourse_reprs: (B, N, D)
        if discourse_reprs is None or discourse_reprs.numel() == 0:
            return span_reprs

        if discourse_mask is None:
            discourse_mask = torch.ones(
                discourse_reprs.size(0),
                discourse_reprs.size(1),
                device=discourse_reprs.device,
                dtype=torch.bool,
            )
        else:
            discourse_mask = discourse_mask.to(device=discourse_reprs.device).bool()

        if span_mask is None:
            span_mask = torch.ones(
                span_reprs.size(0),
                span_reprs.size(1),
                device=span_reprs.device,
                dtype=torch.bool,
            )
        else:
            span_mask = span_mask.to(device=span_reprs.device).bool()

        key_padding_mask = ~discourse_mask
        attn_out, _ = self.span_discourse_attn(
            query=span_reprs,
            key=discourse_reprs,
            value=discourse_reprs,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )

        if self.discourse_fusion_type == "gate":
            gate_in = torch.cat([span_reprs, attn_out], dim=-1)
            gate = torch.sigmoid(self.span_discourse_gate(gate_in))
            fused = gate * span_reprs + (1.0 - gate) * attn_out
        else:
            fused = self.span_discourse_fuse(torch.cat([span_reprs, attn_out], dim=-1))

        fused = self.span_discourse_ln(self.span_discourse_dropout(fused))
        fused = torch.where(span_mask.unsqueeze(-1), fused, span_reprs)
        return fused

    def _maybe_add_discourse_to_spans(
        self,
        span_reprs,
        span_mask,
        EDU_graph,
        EDU_text_cat_idxs,
        EDU_text_cat_attn,
        EDU_attn,
        EDU_index,
    ):
        mode = str(getattr(self.config, "discourse_integration_mode", "none")).lower()
        if mode == "none":
            return span_reprs

        EDU_embedding = self.get_EDU_embedding(
            EDU_graph,
            EDU_text_cat_idxs,
            EDU_text_cat_attn,
            EDU_attn,
            EDU_index,
        )

        if mode == "rgcn":
            discourse_reprs, discourse_mask = EDU_embedding
            return self._fuse_span_with_discourse(span_reprs, span_mask, discourse_reprs, discourse_mask)

        if mode == "projector":
            prefix = self.get_prefix(EDU_embedding)
            encoder_prefix = prefix.get("encoder_prefix") if isinstance(prefix, dict) else None
            discourse_reprs = self._first_layer_prefix_to_memory(encoder_prefix)
            if discourse_reprs is None:
                discourse_reprs, discourse_mask = EDU_embedding
                return self._fuse_span_with_discourse(span_reprs, span_mask, discourse_reprs, discourse_mask)

            discourse_mask = torch.ones(
                discourse_reprs.size(0),
                discourse_reprs.size(1),
                device=discourse_reprs.device,
                dtype=torch.bool,
            )
            return self._fuse_span_with_discourse(span_reprs, span_mask, discourse_reprs, discourse_mask)

        raise ValueError(f"Unsupported discourse_integration_mode: {mode}")

    @staticmethod
    def _pool_span_representations(token_reprs, span_token_ranges, span_mask):
        # token_reprs: (B, T, H), span_token_ranges: (B, S, 2), span_mask: (B, S)
        bsz, _, hidden = token_reprs.shape
        n_spans = span_token_ranges.shape[1]
        span_reprs = token_reprs.new_zeros((bsz, n_spans, hidden))

        for b in range(bsz):
            valid_idxs = torch.nonzero(span_mask[b], as_tuple=False).flatten()
            for s in valid_idxs:
                start = int(span_token_ranges[b, s, 0].item())
                end = int(span_token_ranges[b, s, 1].item())
                if start < 0 or end < start:
                    continue
                span_reprs[b, s] = token_reprs[b, start:end + 1].mean(dim=0)

        return span_reprs


    # 为了获取不在词表中表示的embedding
    def get_extra_embeddings(self, input_ids, batch_size):
        embeds = self.model.get_input_embeddings()

        embedding_vacab_size = embeds.size

        dataset_name = normalize_dataset_name(getattr(self.config, "dataset", "AAEC"))
        spec = get_dataset_spec(dataset_name)
        prompt_token_size = int(spec["prompt_token_size"])
        label_token_size = len(spec["model_label_tokens"])
        
        
        para_embeddings = embeds(input_ids)[:, 1:, :]

        label_index = torch.arange(label_token_size).long().cuda() + embedding_vacab_size - prompt_token_size - label_token_size 
        embeds_weight = embeds.weight()
        label_embeddings = torch.index_select(embeds_weight, 0, label_index.int())

        ACs_embeddings = label_embeddings[:spec["num_component_label_embeddings"]].repeat(batch_size, 1, 1)
        ARs_embeddings = label_embeddings[spec["num_component_label_embeddings"]:].repeat(batch_size, 1, 1)
        
        return para_embeddings, ACs_embeddings, ARs_embeddings
        


    # def forward(self, batch):
    #     batch_size = batch['labels'].size(0)
    #     EDU_graph = batch['EDU_graph']
    #     EDU_text_cat_idxs = batch['EDU_text_cat_idxs']
    #     EDU_text_cat_attn = batch['EDU_text_cat_attn']
    #     EDU_attn = batch['EDU_attn']
    #     EDU_index = batch['EDU_index']
    #     EDU_embedding = self.get_EDU_embedding(EDU_graph, EDU_text_cat_idxs, EDU_text_cat_attn, EDU_attn, EDU_index)
    #     prefix = self.get_prefix(EDU_embedding)

    #     __, ACs_embeddings, ARs_embeddings = self.get_extra_embeddings(batch['enc_idxs'], batch_size)
    #     # if self.mask_type == "full":
		
    #     masks = batch['enc_attn']

    #     loss, loss_acs, loss_actc, loss_artc = self.model(input_ids=batch['enc_idxs'],
    #                         prefix=prefix,
    #                         attention_mask=batch['enc_attn'],
    #                         decoder_input_ids=batch['dec_idxs'],
    #                         decoder_attention_mask=batch['dec_attn'],
    #                         cross_attention_mask=masks,
    #                         labels=batch['labels'],
    #                         mode="train",
    #                         return_dict=True,
    #                         embedding_ACs=ACs_embeddings,
    #                         embedding_ARs=ARs_embeddings
    #                     )
        
        
    #     return loss, loss_acs, loss_actc, loss_artc

    def forward(self, input_ids=None, attention_mask=None, labels=None, EDU_graph=None, EDU_text_cat_idxs=None, EDU_text_cat_attn=None, EDU_attn=None, EDU_index=None, **kwargs):
        # logger.info(">> Entering EDUPrefixGenBase.forward")
        use_biaffine = bool(getattr(self.config, "use_biaffine_relation_head", False))
        relation_only = bool(getattr(self.config, "relation_only_mode", False))

        if not use_biaffine or not hasattr(self, "relation_head"):
            EDU_embedding = self.get_EDU_embedding(EDU_graph, EDU_text_cat_idxs, EDU_text_cat_attn, EDU_attn, EDU_index)
            prefix = self.get_prefix(EDU_embedding)
            loss_out = self.model(
                input_ids=input_ids,
                prefix=prefix,
                attention_mask=attention_mask,
                labels=labels,
                return_dict=True,
            )
            return loss_out

        required = [
            "biaffine_span_token_ranges",
            "biaffine_span_mask",
            "biaffine_pair_mask",
            "biaffine_arc_target",
            "biaffine_rel_target",
            "biaffine_rel_mask",
        ]
        if not all(k in kwargs for k in required):
            raise ValueError("Missing required biaffine tensors in batch for relation head training.")

        use_plain_encoder_for_relation = bool(getattr(self.config, "use_plain_encoder_for_relation", True))
        prefix_for_gen = None

        if use_plain_encoder_for_relation:
            token_reprs = self._encode_plain(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        else:
            token_reprs, prefix_for_gen = self._encode_with_prefix(
                input_ids=input_ids,
                attention_mask=attention_mask,
                EDU_graph=EDU_graph,
                EDU_text_cat_idxs=EDU_text_cat_idxs,
                EDU_text_cat_attn=EDU_text_cat_attn,
                EDU_attn=EDU_attn,
                EDU_index=EDU_index,
            )

        span_reprs = self._pool_span_representations(
            token_reprs=token_reprs,
            span_token_ranges=kwargs["biaffine_span_token_ranges"],
            span_mask=kwargs["biaffine_span_mask"],
        )

        span_reprs = self._maybe_add_discourse_to_spans(
            span_reprs=span_reprs,
            span_mask=kwargs["biaffine_span_mask"],
            EDU_graph=EDU_graph,
            EDU_text_cat_idxs=EDU_text_cat_idxs,
            EDU_text_cat_attn=EDU_text_cat_attn,
            EDU_attn=EDU_attn,
            EDU_index=EDU_index,
        )

        if bool(getattr(self.config, "use_span_label_features", False)):
            if "biaffine_span_label_ids" not in kwargs:
                raise ValueError("Missing biaffine_span_label_ids while use_span_label_features is enabled.")
            span_label_ids = kwargs["biaffine_span_label_ids"].long()
            unknown_label_id = int(getattr(self.config, "num_span_label_types", 3))
            span_label_ids = torch.where(
                span_label_ids >= 0,
                span_label_ids,
                torch.full_like(span_label_ids, unknown_label_id),
            )
            label_embeds = self.span_label_embedding(span_label_ids)
            span_reprs = self.span_label_fuse(torch.cat([span_reprs, label_embeds], dim=-1))

        arc_logits, rel_logits = self.relation_head(span_reprs)

        rel_class_weights = None
        cfg_rel_w = getattr(self.config, "rel_class_weights", None)
        if cfg_rel_w is not None:
            rel_class_weights = torch.tensor(
                cfg_rel_w,
                dtype=rel_logits.dtype,
                device=rel_logits.device,
            )

        rel_loss_dict = self.relation_head.compute_loss(
            arc_logits=arc_logits,
            rel_logits=rel_logits,
            arc_target=kwargs["biaffine_arc_target"],
            rel_target=kwargs["biaffine_rel_target"],
            pair_mask=kwargs["biaffine_pair_mask"],
            rel_mask=kwargs["biaffine_rel_mask"],
            lambda_arc=float(getattr(self.config, "lambda_arc", 1.0)),
            lambda_rel=float(getattr(self.config, "lambda_rel", 1.0)),
            rel_class_weights=rel_class_weights,
        )

        if relation_only:
            total_loss = rel_loss_dict["biaffine_loss"]
            return ModelOutput(
                loss=total_loss,
                arc_loss=rel_loss_dict["arc_loss"],
                rel_loss=rel_loss_dict["rel_loss"],
                biaffine_loss=rel_loss_dict["biaffine_loss"],
                arc_logits=arc_logits,
                rel_logits=rel_logits,
            )

        if prefix_for_gen is None:
            EDU_embedding = self.get_EDU_embedding(
                EDU_graph,
                EDU_text_cat_idxs,
                EDU_text_cat_attn,
                EDU_attn,
                EDU_index,
            )
            prefix_for_gen = self.get_prefix(EDU_embedding)

        gen_out = self.model(
            input_ids=input_ids,
            prefix=prefix_for_gen,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True,
        )
        lambda_gen = float(getattr(self.config, "lambda_gen", 1.0))
        total_loss = lambda_gen * gen_out.loss + rel_loss_dict["biaffine_loss"]

        return ModelOutput(
            loss=total_loss,
            gen_loss=gen_out.loss,
            arc_loss=rel_loss_dict["arc_loss"],
            rel_loss=rel_loss_dict["rel_loss"],
            biaffine_loss=rel_loss_dict["biaffine_loss"],
            arc_logits=arc_logits,
            rel_logits=rel_logits,
        )
        
    # def predict(self, batch):
        
    #     if self.config.dataset == "AAEC":
    #         num_span_label = 12
    #         num_ac_label = 12
    #     elif self.config.dataset == "AbstRCT":
    #         num_span_label = 11
    #         num_ac_label = 11
    #     else:
    #         raise ValueError
        
    #     self.eval()
        
    #     with torch.no_grad():
    #         batch_size = batch['labels'].size(0)
    #         EDU_graph = batch['EDU_graph']
    #         EDU_text_cat_idxs = batch['EDU_text_cat_idxs']
    #         EDU_text_cat_attn = batch['EDU_text_cat_attn']
    #         EDU_attn = batch['EDU_attn']
    #         EDU_index = batch['EDU_index']
    #         EDU_embedding = self.get_EDU_embedding(EDU_graph, EDU_text_cat_idxs, EDU_text_cat_attn, EDU_attn, EDU_index)
    #         prefix = self.get_prefix(EDU_embedding)

    #         __, ACs_embeddings, ARs_embeddings = self.get_extra_embeddings(batch['enc_idxs'], batch_size)


    #         context_rep_return, logits_para= self.model.predict(input_ids=batch['enc_idxs'],
    #                                                         prefix=prefix,
    #                                                         attention_mask=batch['enc_attn'],
    #                                                         decoder_input_ids=batch['dec_idxs'],
    #                                                         decoder_attention_mask=batch['dec_attn'],
    #                                                         labels=None,
    #                                                         mode="ACS",
    #                                                         predict_result=None,
    #                                                         return_dict=True,
    #                                                         embedding_ACs=ACs_embeddings,
    #                                                         embedding_ARs=ARs_embeddings,
    #                                                         context_rep=None
    #                                                     )
        
    #     # 先预测出span，再重新构建decoder_embedding输入模型中
        
    #         mask_pad = batch['enc_attn'].unsqueeze(1).repeat(1, logits_para.size(1), 1)[:,:,1:].bool()
    #         logits_para[~mask_pad] = torch.tensor(float("-inf")).cuda()
    #         span_predict_mask = []
            
    #         for bth in  range(logits_para.size(0)):

    #             a_span_predict_mask_begin = []
    #             a_span_predict_mask_end = []
    #             last_meaningful_token_index = (mask_pad[bth, 0] == True).nonzero()[-1].item()
                
    #             flag_first_predict = True
                
    #             if self.config.dataset == "AAEC" or self.config.dataset == "AbstRCT":  # 补充预测
    #                 if self.config.predict_supplement == True:  # 不连续+补充预测
    #                     for span in range(int(logits_para.size(1)/2)):
    #                         if flag_first_predict:
    #                             last_time_end = -1
    #                             flag_first_predict = False
    #                         else:
    #                             last_time_end = int(a_span_predict_mask_end[-1])
                                
    #                         if last_time_end < last_meaningful_token_index:
    #                             last_time_end += 1
    #                         a_span_predict_mask_begin.append(torch.argmax(logits_para[bth, span, last_time_end:]) + last_time_end)
                            
    #                         this_time_begin = int(a_span_predict_mask_begin[-1])
    #                         if this_time_begin < last_meaningful_token_index:
    #                             this_time_begin += 1
    #                         this_time_end = torch.argmax(logits_para[bth, span + num_span_label, this_time_begin:]) + this_time_begin
    #                         if this_time_begin != last_meaningful_token_index and this_time_end == last_meaningful_token_index:
    #                             __, this_time_end = torch.topk(logits_para[bth, span + num_span_label, this_time_begin:], 2)
    #                             this_time_end = this_time_end[1] + this_time_begin
    #                         a_span_predict_mask_end.append(this_time_end)
                    
    #                     a_span_predict_mask_begin = torch.stack(a_span_predict_mask_begin, dim=0)  
    #                     a_span_predict_mask_end = torch.stack(a_span_predict_mask_end, dim=0)  
    #                 else:
    #                     for span in range(int(logits_para.size(1)/2)):
    #                         if flag_first_predict:
    #                             last_time_end = -1
    #                             flag_first_predict = False
    #                         else:
    #                             last_time_end = int(a_span_predict_mask_end[-1])
                                
    #                         if last_time_end < last_meaningful_token_index:
    #                             last_time_end += 1
    #                         a_span_predict_mask_begin.append(torch.argmax(logits_para[bth, span, last_time_end:]) + last_time_end)
                            
    #                         this_time_begin = int(a_span_predict_mask_begin[-1])
    #                         if this_time_begin < last_meaningful_token_index:
    #                             this_time_begin += 1
    #                         a_span_predict_mask_end.append(torch.argmax(logits_para[bth, span + num_span_label, this_time_begin:])+this_time_begin)
                        
    #                     a_span_predict_mask_begin = torch.stack(a_span_predict_mask_begin, dim=0)  
    #                     a_span_predict_mask_end = torch.stack(a_span_predict_mask_end, dim=0)  
                
                    
    #             span_predict_mask.append(torch.cat([a_span_predict_mask_begin, a_span_predict_mask_end]))
                
    #         span_predict_mask = torch.stack(span_predict_mask, dim=0)    
                
    #         padding_tensor = torch.zeros(batch_size, num_ac_label, dtype=torch.int64).cuda()
    #         predict_result = torch.cat((span_predict_mask, padding_tensor), dim=1)
            
    #         __, logits_ACs = self.model.predict(input_ids=batch.enc_idxs,
    #                                                         prefix=prefix,
    #                                                         attention_mask=batch.enc_attn, 
    #                                                         decoder_input_ids=batch.dec_idxs, 
    #                                                         decoder_attention_mask=batch.dec_attn, 
    #                                                         labels=None, 
    #                                                         mode="ACTC",
    #                                                         predict_result=predict_result,
    #                                                         return_dict=True,
    #                                                         embedding_ACs=ACs_embeddings,
    #                                                         embedding_ARs=ARs_embeddings,
    #                                                         context_rep=context_rep_return
    #                                                         )

    #         ACs_predict = torch.argmax(logits_ACs,dim=2)
    #         predict_result = torch.cat((span_predict_mask, ACs_predict), dim=1)
    #         __, logits_ARs = self.model.predict(input_ids=batch.enc_idxs,
    #                                                         prefix=prefix,
    #                                                         attention_mask=batch.enc_attn, 
    #                                                         decoder_input_ids=batch.dec_idxs, 
    #                                                         decoder_attention_mask=batch.dec_attn, 
    #                                                         labels=None, 
    #                                                         mode="ARTC",
    #                                                         predict_result=predict_result,
    #                                                         return_dict=True,
    #                                                         embedding_ACs=ACs_embeddings,
    #                                                         embedding_ARs=ARs_embeddings,
    #                                                         context_rep=context_rep_return
    #                                                         )
    #         ARs_predict = torch.argmax(logits_ARs,dim=2)
        
    #     return span_predict_mask, ACs_predict, ARs_predict

    def predict(self, input_ids=None, attention_mask=None, labels=None, EDU_graph=None, EDU_text_cat_idxs=None, EDU_text_cat_attn=None, EDU_attn=None, EDU_index=None, **kwargs):
        # logger.info(">> Entering EDUPrefixGenBase.predict")
        self.eval()
        with torch.no_grad():
            batch_size = labels.size(0) if labels is not None else input_ids.size(0)
            EDU_embedding = self.get_EDU_embedding(EDU_graph, EDU_text_cat_idxs, EDU_text_cat_attn, EDU_attn, EDU_index)
            prefix = self.get_prefix(EDU_embedding)
            gen_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                prefix=prefix,
                max_length=512,
                num_beams=4,
            )
        # logger.info("<< Exiting EDUPrefixGenBase.predict") 
        return gen_ids
    
    def save_model(self, save_path):
        ckpt_name = getattr(self, "checkpoint_name", "checkpoint-bart")
        self.model.save_pretrained(os.path.join(save_path, ckpt_name))
        torch.save(self.wte.state_dict(), os.path.join(save_path, "wte.mdl"))
        torch.save(self.EDU_model.state_dict(), os.path.join(save_path, "edumodel.mdl"))
        if self.model_config.use_prefix:
            self.enc_prefix_projector.save(os.path.join(save_path, "enc_prefix_projector.mdl"))
            self.cross_prefix_projector.save(os.path.join(save_path, "cross_prefix_projector.mdl"))
            self.dec_prefix_projector.save(os.path.join(save_path, "dec_prefix_projector.mdl"))

    def load_model(self, load_path):
        # logger.info(f"Loading model from {load_path}")
        ckpt_name = getattr(self, "checkpoint_name", "checkpoint-bart")
        self.model = self.model.from_pretrained(os.path.join(load_path, ckpt_name))
        map_loc = f'cuda:{self.config.gpu_device}' if torch.cuda.is_available() else 'cpu'
        self.wte.load_state_dict(torch.load(os.path.join(load_path, "wte.mdl"), map_location=map_loc))
        self.EDU_model.load_state_dict(torch.load(os.path.join(load_path, "edumodel.mdl"), map_location=map_loc))
        if self.model_config.use_prefix:
            self.enc_prefix_projector.load(os.path.join(load_path, "enc_prefix_projector.mdl"))
            self.cross_prefix_projector.load(os.path.join(load_path, "cross_prefix_projector.mdl"))
            self.dec_prefix_projector.load(os.path.join(load_path, "dec_prefix_projector.mdl"))

class EDUPrefixGenT5(EDUPrefixGenBase):
    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self.checkpoint_name = "checkpoint-t5"
        self.config = config
        self.tokenizer = tokenizer
        self.vocab_size = len(self.tokenizer)

        t5_name = getattr(config, "t5_model_name", "t5-base")
        t5_prefix_name = getattr(config, "t5_prefix_model_name", t5_name)

        hf_config = T5Config.from_pretrained(t5_name)
        hf_config.use_prefix = getattr(config, "use_prefix", True)
        hf_config.use_encoder_prefix = getattr(config, "use_encoder_prefix", True)
        hf_config.use_cross_prefix = getattr(config, "use_cross_prefix", True)
        hf_config.use_decoder_prefix = getattr(config, "use_decoder_prefix", True)
        hf_config.prefix_length = getattr(config, "t5_prefix_length", getattr(config, "prefix_length", 20))
        hf_config.num_hidden_layers = hf_config.num_layers
        hf_config.encoder_attention_heads = hf_config.num_heads
        config.prefix_length = hf_config.prefix_length

        self.model_config = hf_config
        self.model = T5WithPrefix.from_pretrained(t5_name, config=hf_config)
        self.model.resize_token_embeddings(len(tokenizer))

        # NOW load T5 model for prefix generation (replacing BART)
        t5_prefix_config = T5Config.from_pretrained(t5_prefix_name)
        t5_prefix_config.use_prefix = getattr(config, "use_prefix", True)
        t5_prefix_config.use_encoder_prefix = getattr(config, "use_encoder_prefix", True)
        t5_prefix_config.use_cross_prefix = getattr(config, "use_cross_prefix", True)
        t5_prefix_config.use_decoder_prefix = getattr(config, "use_decoder_prefix", False)
        t5_prefix_config.prefix_length = getattr(config, "prefix_length", 20)

        self.t5_prefix_model = PrefixGenT5ForConditionalGeneration.from_pretrained(
            t5_prefix_name,
            config=t5_prefix_config
        )

        self.EDU_model = EDURoberta(self.config, self.t5_prefix_model)

        self.wte = nn.Embedding(hf_config.prefix_length, config.latent_dim)

        if self.model_config.use_prefix:
            self.enc_prefix_projector = Projector(self.config, self.model_config, "AttIndep")
            self.cross_prefix_projector = Projector(self.config, self.model_config, "AttIndep")
            self.dec_prefix_projector = Projector(self.config, self.model_config, "AttIndep")

        if bool(getattr(config, "use_biaffine_relation_head", False)):
            self.discourse_integration_mode = str(getattr(config, "discourse_integration_mode", "none")).lower()
            self.discourse_fusion_type = str(getattr(config, "discourse_fusion_type", "concat")).lower()
            self.relation_head = RelationBiaffineHead(
                hidden_size=self.model_config.d_model,
                dim_biaffine=int(getattr(config, "dim_biaffine", 512)),
                rel_num_classes=int(getattr(config, "rel_num_classes", 2)),
                mlp_dropout=float(getattr(config, "mlp_dropout", 0.1)),
            )

            if self.discourse_integration_mode != "none":
                n_heads = int(getattr(config, "discourse_fusion_num_heads", 8))
                dropout = float(getattr(config, "discourse_fusion_dropout", 0.1))
                self.span_discourse_attn = nn.MultiheadAttention(
                    embed_dim=self.model_config.d_model,
                    num_heads=n_heads,
                    dropout=dropout,
                    batch_first=True,
                )
                self.span_discourse_dropout = nn.Dropout(dropout)
                self.span_discourse_ln = nn.LayerNorm(self.model_config.d_model)
                self.span_discourse_fuse = nn.Linear(self.model_config.d_model * 2, self.model_config.d_model)
                self.span_discourse_gate = nn.Linear(self.model_config.d_model * 2, self.model_config.d_model)

            if bool(getattr(config, "use_span_label_features", False)):
                num_span_label_types = int(getattr(config, "num_span_label_types", 3))
                span_label_emb_dim = int(getattr(config, "span_label_emb_dim", 64))
                # +1 slot is reserved for unknown/padded span labels.
                self.span_label_embedding = nn.Embedding(num_span_label_types + 1, span_label_emb_dim)
                self.span_label_fuse = nn.Linear(self.model_config.d_model + span_label_emb_dim, self.model_config.d_model)

    def save_model(self, save_path):
        self.model.save_pretrained(os.path.join(save_path, "checkpoint-t5"))
        torch.save(self.wte.state_dict(), os.path.join(save_path, "wte.mdl"))
        torch.save(self.EDU_model.state_dict(), os.path.join(save_path, "edumodel.mdl"))
        if self.model_config.use_prefix:
            self.enc_prefix_projector.save(os.path.join(save_path, "enc_prefix_projector.mdl"))
            self.cross_prefix_projector.save(os.path.join(save_path, "cross_prefix_projector.mdl"))
            self.dec_prefix_projector.save(os.path.join(save_path, "dec_prefix_projector.mdl"))

    def load_model(self, load_path):
        self.model = T5WithPrefix.from_pretrained(os.path.join(load_path, "checkpoint-t5"), config=self.model_config)
        self.wte.load_state_dict(torch.load(os.path.join(load_path, "wte.mdl"), map_location=f'cuda:{self.config.gpu_device}'))
        self.EDU_model.load_state_dict(torch.load(os.path.join(load_path, "edumodel.mdl"), map_location=f'cuda:{self.config.gpu_device}'))
        if self.model_config.use_prefix:
            self.enc_prefix_projector.load(os.path.join(load_path, "enc_prefix_projector.mdl"))
            self.cross_prefix_projector.load(os.path.join(load_path, "cross_prefix_projector.mdl"))
            self.dec_prefix_projector.load(os.path.join(load_path, "dec_prefix_projector.mdl"))


class EDUPrefixGenCopyReg(EDUPrefixGenBase):
    def __init__(self, config, tokenizer):
        # logger.info(">> Entering EDUPrefixGenCopyReg.__init__")
        super().__init__(config, tokenizer)
        self.checkpoint_name = "checkpoint-bart"
        self.config = config
        self.tokenizer = tokenizer
        self.vocab_size = len(self.tokenizer)
        # logger.info(f'Using model {self.__class__.__name__}')
        # logger.info(f'Loading pre-trained model {config.model_name}')

        if config.model_name.endswith('bart-base'):
            # main model
            hf_config = BartConfig.from_pretrained(config.model_name_or_path)
            hf_config.use_prefix = getattr(config, "use_prefix", True)
            hf_config.use_encoder_prefix = getattr(config, "use_encoder_prefix", True)
            hf_config.use_cross_prefix = getattr(config, "use_cross_prefix", False)
            hf_config.use_decoder_prefix = getattr(config, "use_decoder_prefix", False)
            hf_config.prefix_length = getattr(config, "prefix_length", 29)  # or your default
            self.model_config = hf_config
            self.model = BartWithPointer.from_pretrained(
                config.model_name_or_path,
                config=hf_config,  # Your HuggingFace config with custom fields added
            )
            self.EDU_model = EDURoberta(self.config, self.model)
        
            ## Prefix Generator
            self.wte = nn.Embedding(config.prefix_length, config.latent_dim)

            if self.model_config.use_prefix:
                self.enc_prefix_projector =  Projector(self.config, self.model_config, "AttIndep")
                self.cross_prefix_projector =  Projector(self.config, self.model_config, "AttIndep")
                self.dec_prefix_projector =  Projector(self.config, self.model_config, "AttIndep")

            self.init_embedding()

        else:
            raise ValueError("Model does not support yet.")
        # logger.info("<< Exiting EDUPrefixGenCopyReg.__init__")

    def generate(self, *args, **kwargs):
        return self.model.generate(*args, **kwargs)

class prompt_Embedding(nn.Module):
    def __init__(self, config, embedding, label_embedding, prompt_embedding, tokenizer=None):
        super(prompt_Embedding, self).__init__()
        
        self.padding_idx = tokenizer.pad_token_id
        self.original_embedding = embedding
        new_embedding = torch.cat(
            [torch.zeros(1, label_embedding.size(-1), device=label_embedding.device, dtype=label_embedding.dtype),
             label_embedding, prompt_embedding], dim=0)
        self.new_embedding = nn.Embedding.from_pretrained(new_embedding, False, 0)
        self.size = self.original_embedding.num_embeddings + self.new_embedding.num_embeddings - 1
        self.prompt_idx = self.original_embedding.num_embeddings + label_embedding.size(0)


    @property
    def weight(self):
        def foo():
            return torch.cat([self.original_embedding.weight, self.new_embedding.weight[1:, :]], dim=0)

        return foo

    def forward(self, x, adjs=None, span_num=None, context_rep=None):
        # print("self.weight()[-1]", self.weight()[-1])  # see whether the parameters have been updated or not

        if adjs == None and span_num == None:
            y = F.embedding(x.long(), self.weight(), self.padding_idx)

        return y

class OutputEmbedding(nn.Module):
    def __init__(self, bias):
        super(OutputEmbedding, self).__init__()
        self.weight = None
        self.bias = bias

    def forward(self, x):
        return F.linear(x, self.weight(), self.bias)