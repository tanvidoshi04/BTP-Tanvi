import ast
import json, logging
import torch
from torch.utils.data import Dataset
from collections import namedtuple
import numpy as np
import random
from transformers import BartTokenizerFast

from models.dataset_specs import get_dataset_spec, normalize_dataset_name

logger = logging.getLogger(__name__)

gen_batch_fields = ['enc_idxs', 'enc_attn', 'dec_idxs', 'dec_attn', 'lbl_idxs', 'EDU_graph', 'EDU_text_cat_idxs', 'EDU_text_cat_attn', 'EDU_attn', 'EDU_index']
GenBatch = namedtuple('GenBatch', field_names=gen_batch_fields, defaults=[None] * len(gen_batch_fields))
sample_log_file = open("sample_debug_log.txt", "w")


def _config_get(config, key, default=None):
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)
#NEW
# def generate_tanl_target(sample, tokenizer):
#     import ast
#     import ast
#     para_words = sample["para_text"].split()
#     adu_spans = ast.literal_eval(sample["adu_spans"])
#     AC_types = ast.literal_eval(sample["AC_types"])
#     AR_pairs = ast.literal_eval(sample["AR_pairs"])
#     AR_types = ast.literal_eval(sample["AR_types"])

#     # Use adu_spans indices directly on para_words, just remove 'Ġ' for display
#     def clean_token(token):
#         return token.replace("Ġ", "")

#     # Build components and their spans
#     components = []
#     for (span, ctype) in zip(adu_spans, AC_types):
#         start, end = span
#         span_words = para_words[start:end+1]
#         span_text = " ".join([clean_token(w) for w in span_words]).strip()
#         components.append((start, end, span_text, ctype))

#     idx_to_text = {i: comp[2] for i, comp in enumerate(components)}
#     idx_to_type = {i: comp[3] for i, comp in enumerate(components)}

#     # Reconstruct the full paragraph, wrapping components
#     para_out = []
#     last_idx = 0
#     for i, (start, end, span_text, ctype) in enumerate(components):
#         # Add non-component words before this component
#         if start > last_idx:
#             noncomp = para_words[last_idx:start]
#             para_out.extend([clean_token(w) for w in noncomp])
#         # Add the component with tags
#         comp_words = para_words[start:end+1]
#         comp_text = " ".join([clean_token(w) for w in comp_words]).strip()
#         para_out.append(f"[ {comp_text} | {ctype} ]")
#         last_idx = end+1
#     # Add any trailing non-component words
#     if last_idx < len(para_words):
#         para_out.extend([clean_token(w) for w in para_words[last_idx:]])

#     # Compose the paragraph string
#     para_str = " ".join(para_out).replace("  ", " ").strip()

#     # Relations as before
#     rel_lines = []
#     for (from_idx, to_idx), rtype in zip(AR_pairs, AR_types):
#         rel_word = rtype.lower() + 's' if not rtype.lower().endswith('s') else rtype.lower()
#         rel_lines.append((from_idx, to_idx, rel_word))

#     rel_parts = []
#     for from_idx, to_idx, rel_word in rel_lines:
#         from_type = idx_to_type[from_idx]
#         rel_parts.append(f"[ {idx_to_text[from_idx]} | {from_type} {rel_word} | {idx_to_text[to_idx]} ]")

#     # Combine paragraph and relations
#     tanl_str = para_str
#     if rel_parts:
#         tanl_str += " " + " ".join(rel_parts)
#     return tanl_str
def generate_tanl_target(sample, tokenizer, use_full_tanl_target=True, dataset_name="AAEC"):
    import ast
    spec = get_dataset_spec(dataset_name)
    para_words = sample["para_text"].split()
    adu_spans = ast.literal_eval(sample["adu_spans"])
    AC_types = ast.literal_eval(sample["AC_types"])

    def span_to_text(start, end):
        """Convert a span of para_words to clean text."""
        tokens = para_words[start:end + 1]
        parts = []
        for t in tokens:
            if t.startswith("Ġ"):
                parts.append(" " + t[1:])   # replace Ġ with space
            else:
                parts.append(t)             # sub-word, no space
        return "".join(parts).strip()

    # Build component texts
    comp_texts = []
    for span, ac_type in zip(adu_spans, AC_types):
        start, end = span
        comp_texts.append(span_to_text(start, end))

    if use_full_tanl_target:
        AR_pairs = ast.literal_eval(sample["AR_pairs"])
        AR_types = ast.literal_eval(sample["AR_types"])

        # Build mapping: source_component_index -> list of (target_component_index, relation_word)
        # AR_pairs[i] = [tgt, src] means src --relation--> tgt
        src_to_relations = {}
        for (tgt_idx, src_idx), rtype in zip(AR_pairs, AR_types):
            if src_idx not in src_to_relations:
                src_to_relations[src_idx] = []
            normalized_rel = normalize_relation_label(rtype, dataset_name)
            rel_word = spec["relation_label_display"].get(normalized_rel, normalized_rel)
            src_to_relations[src_idx].append((tgt_idx, rel_word))
    else:
        src_to_relations = {}

    # Reconstruct the full paragraph with inline TANL annotations
    para_out = []
    last_idx = 0

    for i, (span, ctype) in enumerate(zip(adu_spans, AC_types)):
        start, end = span
        normalized_type = normalize_span_label(ctype, dataset_name)
        ctype_display = spec["span_label_display"].get(normalized_type, ctype)

        # Add non-component words before this component
        if start > last_idx:
            non_comp_text = span_to_text(last_idx, start - 1)
            if non_comp_text:
                para_out.append(non_comp_text)

        # Build the component's TANL tag
        comp_text = comp_texts[i]

        if use_full_tanl_target and i in src_to_relations:
            # This component has outgoing relations — produce one tag per relation
            for tgt_idx, rel_word in src_to_relations[i]:
                tgt_text = comp_texts[tgt_idx]
                para_out.append(f"[ {comp_text} | {ctype_display} {rel_word} | {tgt_text} ]")
        else:
            # Component-only target: span boundaries and span label only.
            para_out.append(f"[ {comp_text} | {ctype_display} ]")

        last_idx = end + 1

    # Add any trailing non-component words
    if last_idx < len(para_words):
        trailing = span_to_text(last_idx, len(para_words) - 1)
        if trailing:
            para_out.append(trailing)

    # Join all parts, clean up double spaces
    tanl_str = " ".join(para_out)
    while "  " in tanl_str:
        tanl_str = tanl_str.replace("  ", " ")
    return tanl_str.strip()


def bpe_token_to_piece(token):
    if token == "Ċ":
        return "\n"
    if token.startswith("Ġ"):
        return " " + token[1:]
    return token


def build_bpe_char_offsets(bpe_tokens):
    offsets = []
    cursor = 0
    for tok in bpe_tokens:
        piece = bpe_token_to_piece(tok)
        start = cursor
        end = start + len(piece)
        offsets.append((start, end))
        cursor = end
    return offsets


def find_overlapping_token_indices(offset_mapping, char_start, char_end):
    token_indices = []
    for i, (s, e) in enumerate(offset_mapping):
        if e <= s:
            continue
        if not (e <= char_start or s >= char_end):
            token_indices.append(i)
    return token_indices


def build_legacy_bpe_char_offsets(tokens):
    """
    Build character offsets over a text reconstructed from legacy BPE-like tokens
    (e.g., BART-style tokens with "Ġ").
    """
    offsets = []
    cursor = 0
    for tok in tokens:
        piece = bpe_token_to_piece(tok)
        start = cursor
        end = start + len(piece)
        offsets.append((start, end))
        cursor = end
    return offsets


def retokenize_edu_tokens_and_realign(edu_tokens, edu_index, edu_tokenizer):
    """
    Convert legacy EDU token sequences into tokenizer-native IDs and realign EDU spans
    from old token indices to new token indices via char offsets.
    """
    legacy_offsets = build_legacy_bpe_char_offsets(edu_tokens)
    reconstructed = "".join(bpe_token_to_piece(t) for t in edu_tokens)

    enc = edu_tokenizer(
        reconstructed,
        add_special_tokens=False,
        return_attention_mask=False,
        return_offsets_mapping=True,
    )

    new_ids = enc["input_ids"]
    new_offsets = enc["offset_mapping"]

    # Fall back safely if tokenizer produced no tokens.
    if len(new_ids) == 0:
        pad_id = edu_tokenizer.pad_token_id if edu_tokenizer.pad_token_id is not None else 0
        return [pad_id], [[0, 0]]

    new_edu_index = []
    max_new_idx = len(new_ids) - 1

    # IMPORTANT: preserve EDU node count to stay aligned with EDU_graph shape.
    # If a span cannot be mapped cleanly, fall back to a one-token span.
    for span in edu_index:
        fallback = [0, 0]
        if new_edu_index:
            fallback = [new_edu_index[-1][1], new_edu_index[-1][1]]

        if not span or len(span) != 2:
            new_edu_index.append(fallback)
            continue

        old_s = int(span[0])
        old_e = int(span[1])

        if len(legacy_offsets) == 0:
            new_edu_index.append(fallback)
            continue

        old_s = max(0, min(old_s, len(legacy_offsets) - 1))
        old_e = max(0, min(old_e, len(legacy_offsets) - 1))
        if old_e < old_s:
            old_s, old_e = old_e, old_s

        char_s = legacy_offsets[old_s][0]
        char_e = legacy_offsets[old_e][1]
        token_idxs = find_overlapping_token_indices(new_offsets, char_s, char_e)
        if token_idxs:
            s_new = max(0, min(token_idxs[0], max_new_idx))
            e_new = max(0, min(token_idxs[-1], max_new_idx))
            if e_new < s_new:
                s_new, e_new = e_new, s_new
            new_edu_index.append([s_new, e_new])
        else:
            new_edu_index.append(fallback)

    # Keep at least one valid span to avoid downstream empty-shape failures.
    if len(new_edu_index) == 0:
        new_edu_index = [[0, 0]]

    return new_ids, new_edu_index


def normalize_relation_label(rel_type, dataset_name=None):
    spec = get_dataset_spec(dataset_name)
    t = rel_type.strip().lower().replace("_", "-")
    t = t.replace("-", " ")
    t = " ".join(t.split())
    return spec["relation_label_aliases"].get(t, t)


def normalize_span_label(span_type, dataset_name=None):
    spec = get_dataset_spec(dataset_name)
    t = span_type.strip().lower().replace("_", " ").replace("-", " ")
    t = " ".join(t.split())
    t = t.replace(" ", "") if t in ["majorclaim", "commonground", "hypotheticalinstance", "realexample"] else t
    return spec["span_label_aliases"].get(t, t)



def get_meaningful_ARs_token(AC_num, dataset):
    # 给定AC数量，返回有意义的AR索引
    list_meaningful_index = []
    
    if dataset=="AAEC":
        if AC_num < 1:
            return list_meaningful_index
        else:
            index = 0
            for i in range(int(AC_num - 1)):
                for j in range(int(AC_num - 1 - i)):
                    list_meaningful_index.append(int(index))
                    index += 1
                index += (12 - AC_num)
    elif dataset=="AbstRCT":
        if AC_num < 1:
            return list_meaningful_index
        else:
            index = 0
            for i in range(int(AC_num - 1)):
                for j in range(int(AC_num - 1 - i)):
                    list_meaningful_index.append(int(index))
                    index += 1
                index += (11 - AC_num)
    else:
        raise ValueError
    
    return list_meaningful_index

def mapping_ARs_token_index(relation_tuple, dataset):
    
    # 以AAEC为例，把AR[0,1]看做索引0， AR[10,11]是最后一个索引
    
    relation_tgt = relation_tuple[0]
    relation_src = relation_tuple[1]
        
    if dataset == "AAEC":
        if relation_tgt < 0 or relation_tgt > 11 or relation_src < 0 or relation_src > 11:
            print("ar pair idx error")
            raise ValueError
    elif dataset == "AbstRCT":
        if relation_tgt < 0 or relation_tgt > 10 or relation_src < 0 or relation_src > 10:
            print("ar pair idx error")
            raise ValueError
    else:
        raise ValueError
        
    # 例如传入的是 (0,3)或者(3,0)，即 3 -> 0  或 0 -> 3的关系
    if relation_tgt < relation_src:
        flag_sm2big = False  # 表示(0,3)在AR[0,3]那个token，关系方向是0 <- 3
        smaller_index = relation_tgt
        bigger_index = relation_src
    elif relation_tgt > relation_src:
        flag_sm2big = True  # 表示(3,0)在AR[0,3]那个token，关系方向是0 -> 3
        smaller_index = relation_src
        bigger_index = relation_tgt
    else:
        print("ar pair idx equal")
        raise ValueError

    if bigger_index - smaller_index > 12:
        print(bigger_index)
        print(smaller_index)
        print("ar pair distance error")
        raise ValueError

    
    if dataset == "AAEC":
        ARs_token_index = (11 + 11-smaller_index+1) * smaller_index / 2 + (bigger_index - smaller_index) - 1
    elif dataset == "AbstRCT":
        ARs_token_index = (10 + 10-smaller_index+1) * smaller_index / 2 + (bigger_index - smaller_index) - 1
    else:
        raise ValueError
    
    return int(ARs_token_index), flag_sm2big

class PEDataset(Dataset):
    def __init__(self, config, tokenizer, data_name, data_list, unseen_types=[], no_bos=False):
        self.config = config
        self.tokenizer = tokenizer
        self.data_name = data_name
        self.data_list = data_list
        self.no_bos = no_bos # if you use bart, then this should be False; if you use t5, then this should be True
        self.data = []

        self.dataset = 'AAEC'
        self.num_prompt_token = 12 + 12 + 66
        self.num_span_token = 12
        self.num_AC_token = 12
        self.num_ARs_token = 66
        self.num_AC_type = 3
        self.num_ARs_type = 3

        self.load_data(unseen_types)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return self.data[item]

    def load_data(self, unseen_types):
  
        
        for sample in self.data_list:
            input = sample['para_text'].split()
            para_length = len(input)
            input.insert(0, '<s>')
            input.append('</s>')
            
            # 处理label
            label_list = []

            # 第一部分是span的
            span_begin = []
            span_end = []

            num_AC = len(eval(sample['adu_spans']))
            meaningless_cnt = 0
            meaningless_num = 1
            for i in range(self.num_span_token):
                
                if i < num_AC:
                    tuple = eval(sample['adu_spans'])[i]
                    span_begin.append(tuple[0])
                    span_end.append(tuple[1])
                    
                else:
                    if meaningless_cnt < meaningless_num:
                        meaningless_cnt += 1
                        span_begin.append(para_length)
                        span_end.append(para_length)
                        
                    else:
                        span_begin.append(-1)
                        span_end.append(-1)

            # 这里是为了后面一个span标签分成两个头拼接的时候方便标签对齐
            label_list.extend(span_begin)
            label_list.extend(span_end)


        
            # 第二部分是ACs的
            mapping = {'Premise': 0, 'Claim': 1, 'MajorClaim': 2, "Support": 0, "Attack": 1, "no relation":2}
            
            ACs_label = eval(sample['AC_types'])
            
            ACs_label_mapping = [mapping[item] for item in ACs_label]
            label_list.extend(ACs_label_mapping)
            label_list.extend([-1] * (self.num_AC_token - len(ACs_label)))
            
            # 第三部分是ARs的
            ARs_types = eval(sample['AR_types'])
            ARs_pairs = eval(sample['AR_pairs'])
            ARs_index_list = []
            for pair in ARs_pairs:
                ARs_index, __ = mapping_ARs_token_index(pair, _config_get(self.config, "dataset", "AAEC"))
                ARs_index_list.append(ARs_index)
            
            list_meaningful_ARs_index = get_meaningful_ARs_token(len(ACs_label), self.dataset)
            ARs_label = [-1] * int(self.num_ARs_token)  
            for i in list_meaningful_ARs_index:
                if 0 <= i < len(ARs_label):
                    ARs_label[i] = 2
            label_list.extend(ARs_label)
            for index, type in zip(ARs_index_list, ARs_types):
                if index in list_meaningful_ARs_index:
                    label_list[int(self.num_span_token*2 + self.num_AC_token + index)] = mapping[type]
                else:
                    print("error in ARs")
                    exit()
                
            # EDU的部分
            EDU_graph = sample['EDU_graph']
            EDU_text_cat = sample['EDU_text_cat']
            EDU_index = sample['EDU_index']

            self.data.append({
                'input': input,
                'target': label_list,
                'EDU_graph':EDU_graph,
                'EDU_text_cat':EDU_text_cat,
                'EDU_index':EDU_index
            })
            
        logger.info(f'Loaded {len(self)} instances from {self.data_name}')
        

    def collate_fn(self, batch):
        
        batch_size = len(batch)
        targets = [x['target'] for x in batch]
        vocab_size = self.tokenizer.vocab_size

        prompt_token = torch.arange(vocab_size + self.num_AC_type + self.num_ARs_type, vocab_size + self.num_AC_type + self.num_ARs_type + self.num_prompt_token)
        dec_attn = torch.tensor([1]).repeat(batch_size, int(self.num_prompt_token))
        dec_idxs = prompt_token.repeat(batch_size, 1)
        

        input_text = [x['input'] for x in batch]
        max_length_input = max(len(word_list) for word_list in input_text)
        pad_token = self.tokenizer.pad_token
        enc_word_list = [word_list + [pad_token] * (max_length_input - len(word_list)) for word_list in input_text]
        
                
        enc_idxs = []
        for word_list in enc_word_list:
            word_tokenized = self.tokenizer.convert_tokens_to_ids(word_list)
            enc_idxs.append(word_tokenized)

        enc_idxs = torch.tensor(enc_idxs)
        
        enc_attn = torch.zeros(enc_idxs.size(0), enc_idxs.size(1), dtype=torch.long)

        for i in range(enc_idxs.size(0)):
            for j in range(enc_idxs.size(1)):
                if enc_idxs[i][j] != 1:
                    enc_attn[i][j] = 1
        
        batch_size = enc_idxs.size(0)
        
        try:
            labels = torch.tensor(targets)
            
        except ValueError:
            print("{} : {} ".format(i, len(targets[6])))
            print(targets[6])
            print(batch[6]["input"])
            exit()
        
        
        # EDU的部分
        EDU_graph = [x['EDU_graph'] for x in batch]
        EDU_index = [x['EDU_index'] for x in batch]

        # 给连接的EDU碎片加pad和掩码
        EDU_text_cat = [x['EDU_text_cat'] for x in batch]
        max_length_EDU_text_cat = max(len(EDU_text_) for EDU_text_ in EDU_text_cat)
        enc_EDU_text_cat = [EDU_text_ + [pad_token] * (max_length_EDU_text_cat - len(EDU_text_)) for EDU_text_ in EDU_text_cat]
        EDU_text_cat_idxs = []
        for EDU_text_ in enc_EDU_text_cat:
            word_tokenized = self.tokenizer.convert_tokens_to_ids(EDU_text_)
            EDU_text_cat_idxs.append(word_tokenized)

        EDU_text_cat_idxs = torch.tensor(EDU_text_cat_idxs)
        EDU_text_cat_attn = torch.zeros(EDU_text_cat_idxs.size(0), EDU_text_cat_idxs.size(1), dtype=torch.long)

        for i in range(EDU_text_cat_idxs.size(0)):
            for j in range(EDU_text_cat_idxs.size(1)):
                if EDU_text_cat_idxs[i][j] != 1:
                    EDU_text_cat_attn[i][j] = 1


        max_batch_EDU_length = max(len(x) for x in EDU_index)
        max_batch_EDU_length_ = max(len(x[0]) for x in EDU_graph)
        assert max_batch_EDU_length == max_batch_EDU_length_
        batch_graph = []
        batch_EDU_attn = []
        for i, graph in enumerate(EDU_graph):
            graph_size = len(graph[0])
            graph = np.pad(graph, ((0, 0), (0, max_batch_EDU_length - graph_size),\
                            (0, max_batch_EDU_length - graph_size)), 'constant')
            
            EDU_attn = np.ones((graph_size))
            EDU_attn = np.pad(EDU_attn, (0, max_batch_EDU_length-graph_size), mode='constant')
            
            batch_graph.append(graph)
            batch_EDU_attn.append(EDU_attn)
        
        
        
        enc_idxs = enc_idxs.cuda()
        enc_attn = enc_attn.cuda()
        dec_idxs = dec_idxs.cuda()
        dec_attn = dec_attn.cuda()
        labels = labels.cuda()
        
        EDU_text_cat_idxs = EDU_text_cat_idxs.cuda()
        EDU_text_cat_attn = EDU_text_cat_attn.cuda()
        batch_graph = torch.tensor(batch_graph).cuda()
        batch_EDU_attn = torch.tensor(batch_EDU_attn).cuda()


        return GenBatch(
            enc_idxs=enc_idxs,
            enc_attn=enc_attn,
            dec_idxs=dec_idxs,
            dec_attn=dec_attn,
            lbl_idxs=labels,
            EDU_graph=batch_graph,
            EDU_text_cat_idxs=EDU_text_cat_idxs,
            EDU_text_cat_attn=EDU_text_cat_attn,
            EDU_attn=batch_EDU_attn,
            EDU_index=EDU_index
        )
        
class AbstRCTDataset(Dataset):
    def __init__(self, config, tokenizer, data_name, data_list, unseen_types=[], no_bos=False):
        self.config = config
        self.tokenizer = tokenizer
        self.data_name = data_name
        self.data_list = data_list
        self.no_bos = no_bos # if you use bart, then this should be False; if you use t5, then this should be True
        self.data = []
        
        self.dataset = 'AbstRCT'
        self.num_prompt_token = 11 + 11 + 55
        self.num_span_token = 11
        self.num_AC_token = 11
        self.num_ARs_token = 55
        self.num_AC_type = 3
        self.num_ARs_type = 4
        
        self.load_data(unseen_types)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return self.data[item]

    def load_data(self, unseen_types):
        
        for sample in self.data_list:
            input = sample['para_text'].split()
            para_length = len(input)
            input.insert(0, '<s>')
            input.append('</s>')
            
            # 处理label
            label_list = []

            # 第一部分是span的
            span_begin = []
            span_end = []

            num_AC = len(eval(sample['adu_spans']))
            meaningless_cnt = 0
            meaningless_num = 1
            for i in range(self.num_span_token):
                
                if i < num_AC:
                    tuple = eval(sample['adu_spans'])[i]
                    span_begin.append(tuple[0])
                    span_end.append(tuple[1])
                    
                else:
                    if meaningless_cnt < meaningless_num:
                        meaningless_cnt += 1
                        span_begin.append(para_length)
                        span_end.append(para_length)
                        
                    else:
                        span_begin.append(-1)
                        span_end.append(-1)

            # 这里是为了后面一个span标签分成两个头拼接的时候方便标签对齐
            label_list.extend(span_begin)
            label_list.extend(span_end)


        
            # 第二部分是ACs的
            mapping = {'Evidence': 0, 'Claim': 1, 'MajorClaim': 2, "Support": 0, "Partial-Attack": 1, "no relation":2, "Attack":3}
            
            ACs_label = eval(sample['AC_types'])
            
            ACs_label_mapping = [mapping[item] for item in ACs_label]
            label_list.extend(ACs_label_mapping)
            label_list.extend([-1] * (self.num_AC_token - len(ACs_label)))
            
            # 第三部分是ARs的
            ARs_types = eval(sample['AR_types'])
            ARs_pairs = eval(sample['AR_pairs'])
            ARs_index_list = []
            for pair in ARs_pairs:
                ARs_index, __ = mapping_ARs_token_index(pair, _config_get(self.config, "dataset", "AAEC"))
                ARs_index_list.append(ARs_index)
            
            list_meaningful_ARs_index = get_meaningful_ARs_token(len(ACs_label), self.dataset)
            ARs_label = [-1] * int(self.num_ARs_token)  
            for i in list_meaningful_ARs_index:
                if 0 <= i < len(ARs_label):
                    ARs_label[i] = 2
            label_list.extend(ARs_label)
            for index, type in zip(ARs_index_list, ARs_types):
                if index in list_meaningful_ARs_index:
                    label_list[int(self.num_span_token*2 + self.num_AC_token + index)] = mapping[type]
                else:
                    print("error in ARs")
                    exit()
                
            # EDU的部分
            EDU_graph = sample['EDU_graph']
            EDU_text_cat = sample['EDU_text_cat']
            EDU_index = sample['EDU_index']

            self.data.append({
                'input': input,
                'target': label_list,
                'EDU_graph':EDU_graph,
                'EDU_text_cat':EDU_text_cat,
                'EDU_index':EDU_index
            })
            
        logger.info(f'Loaded {len(self)} instances from {self.data_name}')
        

    def collate_fn(self, batch):
        
        batch_size = len(batch)
        targets = [x['target'] for x in batch]
        vocab_size = self.tokenizer.vocab_size

        prompt_token = torch.arange(vocab_size + self.num_AC_type+self.num_ARs_type, vocab_size + self.num_AC_type+self.num_ARs_type + self.num_prompt_token)
        dec_attn = torch.tensor([1]).repeat(batch_size, int(self.num_prompt_token))
        dec_idxs = prompt_token.repeat(batch_size, 1)
        

        input_text = [x['input'] for x in batch]
        max_length_input = max(len(word_list) for word_list in input_text)
        pad_token = self.tokenizer.pad_token
        enc_word_list = [word_list + [pad_token] * (max_length_input - len(word_list)) for word_list in input_text]
        
                
        enc_idxs = []
        for word_list in enc_word_list:
            word_tokenized = self.tokenizer.convert_tokens_to_ids(word_list)
            enc_idxs.append(word_tokenized)

        enc_idxs = torch.tensor(enc_idxs)
        enc_attn = torch.zeros(enc_idxs.size(0), enc_idxs.size(1), dtype=torch.long)

        for i in range(enc_idxs.size(0)):
            for j in range(enc_idxs.size(1)):
                if enc_idxs[i][j] != 1:
                    enc_attn[i][j] = 1
        
        batch_size = enc_idxs.size(0)
        
        try:
            labels = torch.tensor(targets)
            
        except ValueError:
            pass

        
        # EDU的部分
        EDU_graph = [x['EDU_graph'] for x in batch]
        EDU_index = [x['EDU_index'] for x in batch]

        # 给连接的EDU碎片加pad和掩码
        EDU_text_cat = [x['EDU_text_cat'] for x in batch]
        max_length_EDU_text_cat = max(len(EDU_text_) for EDU_text_ in EDU_text_cat)
        enc_EDU_text_cat = [EDU_text_ + [pad_token] * (max_length_EDU_text_cat - len(EDU_text_)) for EDU_text_ in EDU_text_cat]
        EDU_text_cat_idxs = []
        for EDU_text_ in enc_EDU_text_cat:
            word_tokenized = self.tokenizer.convert_tokens_to_ids(EDU_text_)
            EDU_text_cat_idxs.append(word_tokenized)

        EDU_text_cat_idxs = torch.tensor(EDU_text_cat_idxs)
        EDU_text_cat_attn = torch.zeros(EDU_text_cat_idxs.size(0), EDU_text_cat_idxs.size(1), dtype=torch.long)

        for i in range(EDU_text_cat_idxs.size(0)):
            for j in range(EDU_text_cat_idxs.size(1)):
                if EDU_text_cat_idxs[i][j] != 1:
                    # print(enc_word_list[i][j])
                    EDU_text_cat_attn[i][j] = 1


        max_batch_EDU_length = max(len(x) for x in EDU_index)
        max_batch_EDU_length_ = max(len(x[0]) for x in EDU_graph)
        assert max_batch_EDU_length == max_batch_EDU_length_
        batch_graph = []
        batch_EDU_attn = []
        for i, graph in enumerate(EDU_graph):
            graph_size = len(graph[0])
            graph = np.pad(graph, ((0, 0), (0, max_batch_EDU_length - graph_size),\
                            (0, max_batch_EDU_length - graph_size)), 'constant')
            
            EDU_attn = np.ones((graph_size))
            EDU_attn = np.pad(EDU_attn, (0, max_batch_EDU_length-graph_size), mode='constant')
            
            batch_graph.append(graph)
            batch_EDU_attn.append(EDU_attn)
        
        
        
        enc_idxs = enc_idxs.cuda()
        enc_attn = enc_attn.cuda()
        dec_idxs = dec_idxs.cuda()
        dec_attn = dec_attn.cuda()
        labels = labels.cuda()
        
        EDU_text_cat_idxs = EDU_text_cat_idxs.cuda()
        EDU_text_cat_attn = EDU_text_cat_attn.cuda()
        batch_graph = torch.tensor(batch_graph).cuda()
        batch_EDU_attn = torch.tensor(batch_EDU_attn).cuda()


        return GenBatch(
            enc_idxs=enc_idxs,
            enc_attn=enc_attn,
            dec_idxs=dec_idxs,
            dec_attn=dec_attn,
            lbl_idxs=labels,
            EDU_graph=batch_graph,
            EDU_text_cat_idxs=EDU_text_cat_idxs,
            EDU_text_cat_attn=EDU_text_cat_attn,
            EDU_attn=batch_EDU_attn,
            EDU_index=EDU_index
        )
    
#New
class _BiaffineDatasetBase(Dataset):
    def __init__(self, config, tokenizer, data_name, data_list, unseen_types=[], no_bos=False, edu_tokenizer=None):
        self.config = config
        self.tokenizer = tokenizer
        self.data_name = data_name
        self.data_list = data_list
        self.no_bos = no_bos # if you use bart, then this should be False; if you use t5, then this should be True
        self.edu_tokenizer = edu_tokenizer
        self.data = []
        self.component_use_full_tanl_target = bool(_config_get(config, "component_use_full_tanl_target", True))

        self.dataset = normalize_dataset_name(_config_get(config, "dataset", _config_get(config, "dataset_name", "AAEC")))
        self.spec = get_dataset_spec(self.dataset)
        self.num_prompt_token = self.spec["prompt_token_size"]
        self.num_span_token = self.spec["num_span_tokens"]
        self.num_AC_token = self.spec["num_ac_tokens"]
        self.num_ARs_token = self.spec["num_ar_tokens"]
        self.num_AC_type = 3
        self.num_ARs_type = 3

        self.load_data(unseen_types)
        # self.has_logged_first_batch = False

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return self.data[item]

    def load_data(self, unseen_types):
        for i, sample in enumerate(self.data_list):
            # Store raw text for tokenizer, and BPE tokens for EDU alignment
            raw_text = sample['para_text'].replace('Ġ', ' ').strip()
            # Reconstruct clean text from BPE tokens
            bpe_tokens = sample['para_text'].split()
            parts = []
            for t in bpe_tokens:
                if t.startswith('Ġ'):
                    parts.append(' ' + t[1:])
                else:
                    parts.append(t)
            clean_text = ''.join(parts).strip()

            gold_adu_spans = ast.literal_eval(sample['adu_spans'])
            gold_adu_types = ast.literal_eval(sample['AC_types'])
            gold_ar_pairs = ast.literal_eval(sample['AR_pairs'])
            gold_ar_types = ast.literal_eval(sample['AR_types'])

            # --- NEW: Generate TANL target string ---
            tanl_target = generate_tanl_target(
                sample,
                self.tokenizer,
                use_full_tanl_target=self.component_use_full_tanl_target,
                dataset_name=self.dataset,
            )

            # --- Prefix fields remain the same ---
            EDU_graph = sample['EDU_graph']
            EDU_text_cat = sample['EDU_text_cat']
            EDU_index = sample['EDU_index']

            # --- Add this to inspect each constructed sample ---
            # if i < 3:  # Only print first 3 for brevity
            #     print(f"\n[SAMPLE {i}]", file=sample_log_file, flush=True)
            #     print("Input tokens:", input, file=sample_log_file, flush=True)
            #     print("TANL target:", tanl_target, file=sample_log_file, flush=True)
            #     print("EDU_graph:", EDU_graph, file=sample_log_file, flush=True)
            #     print("EDU_text_cat:", EDU_text_cat, file=sample_log_file, flush=True)
            #     print("EDU_index:", EDU_index, file=sample_log_file, flush=True)

            self.data.append({
                'input': clean_text,
                'bpe_tokens': bpe_tokens,
                'tanl_target': tanl_target,
                'gold_adu_spans': gold_adu_spans,
                'gold_adu_types': gold_adu_types,
                'gold_ar_pairs': gold_ar_pairs,
                'gold_ar_types': gold_ar_types,
                'EDU_graph': EDU_graph,
                'EDU_text_cat': EDU_text_cat,
                'EDU_index': EDU_index
            })
        logger.info(f'Loaded {len(self)} instances from {self.data_name}')
            

    def collate_fn(self, batch):
        # print("\n[COLLATE_FN] Raw batch sample:")
        # if not self.has_logged_first_batch:
        #     print("\n[COLLATE_FN] First batch, first sample:", file=sample_log_file, flush=True)
        #     item = batch[0]
        #     print("    Input:", item['input'], file=sample_log_file, flush=True)
        #     print("    TANL target:", item['tanl_target'], file=sample_log_file, flush=True)
        #     print("    EDU_graph:", item['EDU_graph'], file=sample_log_file, flush=True)
        #     print("    EDU_text_cat:", item['EDU_text_cat'], file=sample_log_file, flush=True)
        #     print("    EDU_index:", item['EDU_index'], file=sample_log_file, flush=True)
        #     self.has_logged_first_batch = True
        input_text = [x['input'] for x in batch]  # already a string, don't join
        target_text = [x['tanl_target'] for x in batch]

        input_max_length = int(_config_get(self.config, "max_seq_length", 512))
        target_max_length = int(_config_get(self.config, "component_max_gen_length", input_max_length))

        # Tokenize input and target
        input_encodings = self.tokenizer(
            input_text,
            padding=True,
            truncation=True,
            max_length=input_max_length,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
        target_encodings = self.tokenizer(
            target_text,
            padding=True,
            truncation=True,
            max_length=target_max_length,
            return_tensors="pt",
        )

        offset_mapping = input_encodings.pop("offset_mapping")

        rel_num_classes = int(_config_get(self.config, "rel_num_classes", 2))
        loss_on_gold_arcs_only = bool(_config_get(self.config, "loss_on_gold_arcs_only", True))
        rel_label_map = dict(self.spec.get("relation_label_ids", {"support": 0, "attack": 1}))
        span_label_map = {
            "major claim": 0,
            "claim": 1,
            "premise": 2,
            "evidence": 0,
            "policy": 0,
            "value": 1,
            "testimony": 2,
            "fact": 3,
            "common ground": 4,
            "hypothetical instance": 5,
            "statistics": 6,
            "real example": 7,
            "other": 8,
        }

        batch_span_token_ranges = []
        batch_span_label_ids = []
        max_spans = 0
        for sample_i, sample in enumerate(batch):
            sample_offsets = offset_mapping[sample_i].tolist()
            bpe_offsets = build_bpe_char_offsets(sample['bpe_tokens'])
            span_token_ranges = []
            span_label_ids = []
            for (bpe_start, bpe_end), ac_type in zip(sample['gold_adu_spans'], sample['gold_adu_types']):
                if bpe_start < 0 or bpe_end >= len(bpe_offsets) or bpe_start > bpe_end:
                    continue
                char_start = bpe_offsets[bpe_start][0]
                char_end = bpe_offsets[bpe_end][1]
                tok_idxs = find_overlapping_token_indices(sample_offsets, char_start, char_end)
                if not tok_idxs:
                    continue
                span_token_ranges.append((tok_idxs[0], tok_idxs[-1]))
                norm_ac = normalize_span_label(ac_type, self.dataset)
                span_label_ids.append(span_label_map.get(norm_ac, span_label_map["claim"]))
            batch_span_token_ranges.append(span_token_ranges)
            batch_span_label_ids.append(span_label_ids)
            max_spans = max(max_spans, len(span_token_ranges))

        batch_size = len(batch)
        biaffine_span_token_ranges = torch.full((batch_size, max_spans, 2), -1, dtype=torch.long)
        biaffine_span_mask = torch.zeros((batch_size, max_spans), dtype=torch.bool)
        biaffine_span_label_ids = torch.full((batch_size, max_spans), -1, dtype=torch.long)
        biaffine_pair_mask = torch.zeros((batch_size, max_spans, max_spans), dtype=torch.bool)
        biaffine_arc_target = torch.zeros((batch_size, max_spans, max_spans), dtype=torch.float)
        biaffine_rel_target = torch.full((batch_size, max_spans, max_spans), -100, dtype=torch.long)

        for sample_i, sample in enumerate(batch):
            span_ranges = batch_span_token_ranges[sample_i]
            n_spans = len(span_ranges)
            if n_spans == 0:
                continue

            span_idx_map = {orig_idx: mapped_idx for mapped_idx, orig_idx in enumerate(range(n_spans))}

            for span_i, (tok_s, tok_e) in enumerate(span_ranges):
                biaffine_span_token_ranges[sample_i, span_i, 0] = tok_s
                biaffine_span_token_ranges[sample_i, span_i, 1] = tok_e
                biaffine_span_mask[sample_i, span_i] = True
                if span_i < len(batch_span_label_ids[sample_i]):
                    biaffine_span_label_ids[sample_i, span_i] = batch_span_label_ids[sample_i][span_i]

            for src in range(n_spans):
                for tgt in range(n_spans):
                    if src == tgt:
                        continue
                    biaffine_pair_mask[sample_i, src, tgt] = True

            for (tgt_orig, src_orig), rel_type in zip(sample['gold_ar_pairs'], sample['gold_ar_types']):
                if src_orig not in span_idx_map or tgt_orig not in span_idx_map:
                    continue
                src = span_idx_map[src_orig]
                tgt = span_idx_map[tgt_orig]
                if src == tgt:
                    continue
                biaffine_arc_target[sample_i, src, tgt] = 1.0
                norm_label = normalize_relation_label(rel_type, self.dataset)
                rel_id = rel_label_map.get(norm_label, -100)
                if rel_id < 0:
                    continue
                biaffine_rel_target[sample_i, src, tgt] = rel_id

        if loss_on_gold_arcs_only:
            biaffine_rel_mask = (biaffine_arc_target > 0) & biaffine_pair_mask
        else:
            biaffine_rel_mask = biaffine_pair_mask

        # Prefix fields (unchanged)
        EDU_graph = [x['EDU_graph'] for x in batch]
        legacy_EDU_index = [x['EDU_index'] for x in batch]
        EDU_text_cat = [x['EDU_text_cat'] for x in batch]

        # Retokenize legacy EDU text with the prefix tokenizer and realign EDU spans.
        retok_ids = []
        EDU_index = []
        for tokens_i, spans_i in zip(EDU_text_cat, legacy_EDU_index):
            ids_i, idx_i = retokenize_edu_tokens_and_realign(tokens_i, spans_i, self.edu_tokenizer)
            retok_ids.append(ids_i)
            EDU_index.append(idx_i)

        max_length_EDU_text_cat = max(len(ids) for ids in retok_ids)
        edu_pad_id = self.edu_tokenizer.pad_token_id
        if edu_pad_id is None:
            edu_pad_id = 0

        enc_EDU_text_cat = [ids + [edu_pad_id] * (max_length_EDU_text_cat - len(ids)) for ids in retok_ids]
        EDU_text_cat_idxs = torch.tensor(enc_EDU_text_cat, dtype=torch.long)
        EDU_text_cat_attn = (EDU_text_cat_idxs != edu_pad_id).long()

        max_batch_EDU_length = max(len(x) for x in EDU_index)
        max_batch_EDU_length_ = max(len(x[0]) for x in EDU_graph)
        assert max_batch_EDU_length == max_batch_EDU_length_
        batch_graph = []
        batch_EDU_attn = []
        for i, graph in enumerate(EDU_graph):
            graph_size = len(graph[0])
            graph = np.pad(graph, ((0, 0), (0, max_batch_EDU_length - graph_size),\
                            (0, max_batch_EDU_length - graph_size)), 'constant')
            EDU_attn = np.ones((graph_size))
            EDU_attn = np.pad(EDU_attn, (0, max_batch_EDU_length-graph_size), mode='constant')
            batch_graph.append(graph)
            batch_EDU_attn.append(EDU_attn)

        # Move to cuda if needed
        input_ids = input_encodings["input_ids"]
        attention_mask = input_encodings["attention_mask"]
        labels = target_encodings["input_ids"]
        EDU_text_cat_idxs = EDU_text_cat_idxs
        EDU_text_cat_attn = EDU_text_cat_attn
        batch_graph = torch.tensor(batch_graph, dtype=torch.float32)
        batch_EDU_attn = torch.tensor(batch_EDU_attn, dtype=torch.float32)


        # print("[COLLATE_FN] Collated batch shapes:")
        # print("  input_ids:", input_ids.shape)
        # print("  attention_mask:", attention_mask.shape)
        # print("  labels:", labels.shape)
        # print("  EDU_graph:", batch_graph.shape)
        # print("  EDU_text_cat_idxs:", EDU_text_cat_idxs.shape)
        # print("  EDU_text_cat_attn:", EDU_text_cat_attn.shape)
        # print("  EDU_attn:", batch_EDU_attn.shape)
        # print("  EDU_index: (list of length)", len(EDU_index))
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "EDU_graph": batch_graph,
            "EDU_text_cat_idxs": EDU_text_cat_idxs,
            "EDU_text_cat_attn": EDU_text_cat_attn,
            "EDU_attn": batch_EDU_attn,
            "EDU_index": EDU_index,
            "biaffine_span_token_ranges": biaffine_span_token_ranges,
            "biaffine_span_mask": biaffine_span_mask,
            "biaffine_span_label_ids": biaffine_span_label_ids,
            "biaffine_pair_mask": biaffine_pair_mask,
            "biaffine_arc_target": biaffine_arc_target,
            "biaffine_rel_target": biaffine_rel_target,
            "biaffine_rel_mask": biaffine_rel_mask,
        }


class AAECNew(_BiaffineDatasetBase):
    def __init__(self, config, tokenizer, data_name, data_list, unseen_types=[], no_bos=False, edu_tokenizer=None):
        if isinstance(config, dict):
            config = dict(config)
            config["dataset"] = "AAEC"
            config["dataset_name"] = "AAEC"
        else:
            setattr(config, "dataset", "AAEC")
            setattr(config, "dataset_name", "AAEC")
        super().__init__(config, tokenizer, data_name, data_list, unseen_types=unseen_types, no_bos=no_bos, edu_tokenizer=edu_tokenizer)


class AAECV2New(_BiaffineDatasetBase):
    def __init__(self, config, tokenizer, data_name, data_list, unseen_types=[], no_bos=False, edu_tokenizer=None):
        if isinstance(config, dict):
            config = dict(config)
            config.setdefault("dataset", "AAEC_v2")
            config.setdefault("dataset_name", "AAEC_v2")
        else:
            if getattr(config, "dataset", None) is None:
                setattr(config, "dataset", "AAEC_v2")
            if getattr(config, "dataset_name", None) is None:
                setattr(config, "dataset_name", "AAEC_v2")
        super().__init__(config, tokenizer, data_name, data_list, unseen_types=unseen_types, no_bos=no_bos, edu_tokenizer=edu_tokenizer)
class AbstRCTNew(_BiaffineDatasetBase):
    def __init__(self, config, tokenizer, data_name, data_list, unseen_types=[], no_bos=False, edu_tokenizer=None):
        if isinstance(config, dict):
            config = dict(config)
            config.setdefault("dataset", "AbstRCT")
            config.setdefault("dataset_name", "AbstRCT")
        else:
            if getattr(config, "dataset", None) is None:
                setattr(config, "dataset", "AbstRCT")
            if getattr(config, "dataset_name", None) is None:
                setattr(config, "dataset_name", "AbstRCT")
        super().__init__(config, tokenizer, data_name, data_list, unseen_types=unseen_types, no_bos=no_bos, edu_tokenizer=edu_tokenizer)
    
