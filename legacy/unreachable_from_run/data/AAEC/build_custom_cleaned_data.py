#!/usr/bin/env python3
import argparse
import copy
import json
import re
from pathlib import Path

import numpy as np
from transformers import BartTokenizer


RST_LABELS = [
    "Attribution",
    "Background",
    "Cause",
    "Comparison",
    "Condition",
    "Contrast",
    "Elaboration",
    "Enablement",
    "Evaluation",
    "Explanation",
    "Joint",
    "Manner-Means",
    "Same-Unit",
    "Summary",
    "Temporal",
    "TextualOrganization",
    "Topic-Change",
    "Topic-Comment",
]


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_relation_mapping(bins_config):
    relation_mapping = {}
    for bin_name, spec in bins_config.items():
        if not isinstance(spec, list):
            raise ValueError(f"Bin '{bin_name}' must be a list of relation names or indices.")

        resolved = []
        for item in spec:
            if isinstance(item, int):
                if item < 0 or item >= len(RST_LABELS):
                    raise ValueError(f"Index {item} in bin '{bin_name}' is out of range [0, {len(RST_LABELS)-1}].")
                resolved.append(item)
                continue

            if isinstance(item, str):
                if item not in RST_LABELS:
                    raise ValueError(
                        f"Unknown relation '{item}' in bin '{bin_name}'. Valid labels: {RST_LABELS}"
                    )
                resolved.append(RST_LABELS.index(item))
                continue

            raise ValueError(
                f"Invalid entry in bin '{bin_name}': {item} (type {type(item).__name__}). "
                "Use either integer index or exact relation name."
            )

        relation_mapping[bin_name] = sorted(set(resolved))

    return relation_mapping


def get_rst_category(chip1, chip2):
    centrality1 = chip1[1]
    centrality2 = chip2[1]
    if centrality1 == "Nucleus" and centrality2 == "Nucleus":
        category = chip1[2]
        if chip1[2] != chip2[2]:
            raise ValueError("Nucleus-Nucleus pair has mismatched relation labels.")
    elif centrality1 == "Nucleus" and centrality2 == "Satellite":
        category = chip2[2]
        if chip1[2] != "span":
            raise ValueError("Expected 'span' in Nucleus-Satellite case.")
    elif centrality1 == "Satellite" and centrality2 == "Nucleus":
        category = chip1[2]
        if chip2[2] != "span":
            raise ValueError("Expected 'span' in Satellite-Nucleus case.")
    else:
        raise ValueError("Unsupported centrality combination in RST tree.")
    return category


def update_rst_tree_span(to_update_index, merged_index):
    if to_update_index >= merged_index:
        return to_update_index - 1
    return to_update_index


def category_in_any_bin(category, bins_config):
    category_idx = RST_LABELS.index(category) if category in RST_LABELS else None
    for labels in bins_config.values():
        if category in labels:
            return True
        if category_idx is not None and category_idx in labels:
            return True
    return False


def process_split(
    split,
    data_root,
    relation_mapping,
    bins_config_by_name,
    tokenizer,
    merge_unmapped,
):
    data_pe = load_json(data_root / f"aaec_{split}.json")
    rst_data = load_json(data_root / f"aaec_RST_logits_{split}.json")

    output = []
    max_num = 0

    for sample_id, paragraph in enumerate(rst_data):
        a_pe_data = copy.deepcopy(data_pe[sample_id])

        sentence_tokens = paragraph["input_sentences"]
        segmentation_pred = paragraph["all_segmentation_pred"]
        all_tree = paragraph["all_tree_parsing_pred"]
        if len(all_tree) != 1:
            raise ValueError(f"Expected one tree string for sample {sample_id}, got {len(all_tree)}")

        tree_parsing_pred = all_tree[0]
        logits = [list(x) for x in paragraph["all_relation_logits"]]

        start = 0
        edu_text = []
        for end in segmentation_pred:
            sentence = sentence_tokens[start : end + 1]
            edu_text.append("".join(sentence).replace("▁", " ").strip())
            start = end + 1
        if start < len(sentence_tokens):
            edu_text.append("".join(sentence_tokens[start:]).replace("▁", " ").strip())

        contents = re.findall(r"\(([^)]+)\)", tree_parsing_pred)
        rst_tree = []
        for item in contents:
            sub_items = item.split(",")
            sub_result = []
            for sub_item in sub_items:
                sub_parts = re.split(r"[:=]", sub_item)
                sub_result.append(tuple(sub_parts))
            rst_tree.append(tuple(sub_result))

        if rst_tree:
            flag_update_over = False
            while not flag_update_over:
                if not rst_tree:
                    break

                for idx, relation in enumerate(rst_tree):
                    flag_update_over = True
                    chip1 = relation[0]
                    chip2 = relation[1]

                    if chip1[0] != chip1[3] or chip2[0] != chip2[3]:
                        continue

                    category = get_rst_category(chip1, chip2)
                    keep_category = category_in_any_bin(category, bins_config_by_name)

                    if (not keep_category) and merge_unmapped:
                        rst_tree.pop(idx)
                        logits.pop(idx)
                        flag_update_over = False

                        text1 = edu_text.pop(int(chip1[0]) - 1)
                        text2 = edu_text.pop(int(chip1[0]) - 1)
                        text_merged = text1 + " " + text2
                        edu_text.insert(int(chip1[0]) - 1, text_merged)

                        new_rst_tree = []
                        new_logits = []
                        for rel_i, to_update_relation in enumerate(rst_tree):
                            to_update_chip1 = to_update_relation[0]
                            to_update_chip2 = to_update_relation[1]

                            to_update_chip1_start = str(
                                update_rst_tree_span(int(to_update_chip1[0]), int(chip2[0]))
                            )
                            to_update_chip1_end = str(
                                update_rst_tree_span(int(to_update_chip1[3]), int(chip2[0]))
                            )
                            new_chip1 = (
                                to_update_chip1_start,
                                to_update_chip1[1],
                                to_update_chip1[2],
                                to_update_chip1_end,
                            )

                            to_update_chip2_start = str(
                                update_rst_tree_span(int(to_update_chip2[0]), int(chip2[0]))
                            )
                            to_update_chip2_end = str(
                                update_rst_tree_span(int(to_update_chip2[3]), int(chip2[0]))
                            )
                            new_chip2 = (
                                to_update_chip2_start,
                                to_update_chip2[1],
                                to_update_chip2[2],
                                to_update_chip2_end,
                            )
                            new_rst_tree.append((new_chip1, new_chip2))
                            new_logits.append(logits[rel_i])

                        rst_tree = new_rst_tree
                        logits = new_logits
                        break

        logits = np.array(logits) if len(logits) > 0 else np.zeros((0, len(RST_LABELS)), dtype=float)

        edu_graph = np.zeros((len(relation_mapping), len(edu_text), len(edu_text))).astype(float)
        if len(relation_mapping) > 0:
            for i in range(len(edu_text)):
                edu_graph[0, i, i] = 1.0

        for k, relation in enumerate(rst_tree):
            chip1 = relation[0]
            chip2 = relation[1]
            for i in range(int(chip1[0]) - 1, int(chip1[3])):
                for j in range(int(chip2[0]) - 1, int(chip2[3])):
                    for rel_i, rel_list in enumerate(relation_mapping.values()):
                        val = float(np.sum(logits[k, rel_list])) if logits.shape[0] > 0 else 0.0
                        edu_graph[rel_i, i, j] = val
                        edu_graph[rel_i, j, i] = val

        text_tokens_all = ["<s>"]
        text_index_all = []
        index_pointer = 1
        flag = False
        num_edu_valid = 0

        for text in edu_text:
            text_tokens = tokenizer.tokenize(text.replace("\\n", "\n"))
            new_text_tokens = []
            for token in text_tokens:
                if token == "ĊĊ":
                    new_text_tokens.extend(["Ċ", "Ċ"])
                else:
                    new_text_tokens.append(token)
            text_tokens = new_text_tokens

            text_len = len(text_tokens)
            if len(text_tokens_all) + text_len >= 1024:
                text_tokens = text_tokens[: -(len(text_tokens_all) + text_len - 1023)]
                flag = True

            text_len = len(text_tokens)
            text_tokens_all.extend(text_tokens)
            text_tokens_all.append("</s>")
            text_index_all.append([index_pointer, index_pointer + text_len - 1])
            index_pointer += text_len + 1
            num_edu_valid += 1
            if flag:
                break

        edu_graph = edu_graph[:, :num_edu_valid, :num_edu_valid]
        a_pe_data["EDU_graph"] = edu_graph.tolist()
        a_pe_data["EDU_text_cat"] = text_tokens_all
        a_pe_data["EDU_index"] = text_index_all

        output.append(a_pe_data)
        max_num = max(max_num, len(edu_text))

    return output, max_num


def main():
    parser = argparse.ArgumentParser(description="Build custom cleaned_data with user-defined EDU relation bins.")
    parser.add_argument(
        "--data-root",
        type=str,
        default="./data/AAEC",
        help="Directory containing aaec_{split}.json and aaec_RST_logits_{split}.json",
    )
    parser.add_argument(
        "--bin-config",
        type=str,
        required=True,
        help="JSON file defining relation bins, e.g. {\"bins\": {\"A\": [\"Joint\", \"Contrast\"]}}",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output folder where data.train.json / data.dev.json / data.test.json are written",
    )
    parser.add_argument(
        "--pretrained-tokenizer-path",
        type=str,
        default="./pretrained_model/bart-base",
        help="Tokenizer path used for EDU_text_cat tokenization",
    )
    parser.add_argument(
        "--no-merge-unmapped",
        action="store_true",
        help="Do not merge/drop unsupported singleton RST categories; keep current EDU segmentation.",
    )

    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = load_json(Path(args.bin_config))
    if "bins" not in config or not isinstance(config["bins"], dict) or len(config["bins"]) == 0:
        raise ValueError("bin-config JSON must contain non-empty object field 'bins'.")

    relation_mapping = normalize_relation_mapping(config["bins"])
    tokenizer = BartTokenizer.from_pretrained(args.pretrained_tokenizer_path, add_prefix_space=True)

    summary = {
        "relation_labels": RST_LABELS,
        "bins_by_name": config["bins"],
        "bins_by_index": relation_mapping,
        "num_channels": len(relation_mapping),
        "merge_unmapped": not args.no_merge_unmapped,
        "splits": {},
    }

    for split in ["train", "dev", "test"]:
        processed, max_num = process_split(
            split=split,
            data_root=data_root,
            relation_mapping=relation_mapping,
            bins_config_by_name=config["bins"],
            tokenizer=tokenizer,
            merge_unmapped=(not args.no_merge_unmapped),
        )
        with (output_dir / f"data.{split}.json").open("w", encoding="utf-8") as file:
            json.dump(processed, file, indent=4, ensure_ascii=False)

        summary["splits"][split] = {
            "num_samples": len(processed),
            "max_edu_count_before_truncation": max_num,
        }
        print(f"[{split}] wrote {len(processed)} samples -> {output_dir / f'data.{split}.json'}")

    with (output_dir / "binning_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("Done. Saved binning summary to", output_dir / "binning_summary.json")


if __name__ == "__main__":
    main()
