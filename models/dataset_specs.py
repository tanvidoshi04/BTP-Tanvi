def normalize_dataset_name(dataset_name):
    if dataset_name is None:
        return "AAEC"

    key = str(dataset_name).strip().lower().replace("-", "_")
    if key in {"aaec"}:
        return "AAEC"
    if key in {"aaec_v2", "aaecv2"}:
        return "AAEC_v2"
    if key in {"abstrct", "abstract"}:
        return "AbstRCT"
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def get_dataset_spec(dataset_name):
    dataset = normalize_dataset_name(dataset_name)

    if dataset == "AAEC":
        return {
            "dataset": dataset,
            "num_span_tokens": 12,
            "num_ac_tokens": 12,
            "num_ar_tokens": 66,
            "prompt_token_size": 12 + 12 + 66,
            "model_label_tokens": [
                "premise",
                "claim",
                "major claim",
                "support",
                "attack",
                "no relation",
            ],
            "num_component_label_embeddings": 3,
            "span_label_aliases": {
                "premise": "premise",
                "claim": "claim",
                "majorclaim": "major claim",
                "major claim": "major claim",
            },
            "span_label_display": {
                "premise": "Premise",
                "claim": "Claim",
                "major claim": "MajorClaim",
            },
            "relation_label_aliases": {
                "support": "support",
                "attack": "attack",
                "partial attack": "attack",
                "partial-attack": "attack",
            },
            "relation_label_display": {
                "support": "supports",
                "attack": "attacks",
            },
        }

    if dataset == "AAEC_v2":
        return {
            "dataset": dataset,
            "num_span_tokens": 12,
            "num_ac_tokens": 12,
            "num_ar_tokens": 66,
            "prompt_token_size": 12 + 12 + 66,
            "model_label_tokens": [
                "policy",
                "value",
                "testimony",
                "fact",
                "common ground",
                "hypothetical instance",
                "statistics",
                "real example",
                "other",
                "support",
                "attack",
            ],
            "num_component_label_embeddings": 9,
            "span_label_aliases": {
                "policy": "policy",
                "value": "value",
                "testimony": "testimony",
                "fact": "fact",
                "commonground": "common ground",
                "common ground": "common ground",
                "hypotheticalinstance": "hypothetical instance",
                "hypothetical instance": "hypothetical instance",
                "statistics": "statistics",
                "realexample": "real example",
                "real example": "real example",
                "other": "other",
            },
            "span_label_display": {
                "policy": "Policy",
                "value": "Value",
                "testimony": "Testimony",
                "fact": "Fact",
                "common ground": "Common Ground",
                "hypothetical instance": "Hypothetical Instance",
                "statistics": "Statistics",
                "real example": "Real Example",
                "other": "Other",
            },
            "relation_label_aliases": {
                "support": "support",
                "attack": "attack",
                "partial attack": "attack",
                "partial-attack": "attack",
            },
            "relation_label_display": {
                "support": "supports",
                "attack": "attacks",
            },
        }

    if dataset == "AbstRCT":
        return {
            "dataset": dataset,
            "num_span_tokens": 11,
            "num_ac_tokens": 11,
            "num_ar_tokens": 55,
            "prompt_token_size": 11 + 11 + 55,
            "model_label_tokens": [
                "evidence",
                "claim",
                "major claim",
                "support",
                "partial attack",
                "attack",
                "no relation",
            ],
            "num_component_label_embeddings": 3,
            "span_label_aliases": {
                "evidence": "evidence",
                "claim": "claim",
                "majorclaim": "major claim",
                "major claim": "major claim",
            },
            "span_label_display": {
                "evidence": "Evidence",
                "claim": "Claim",
                "major claim": "MajorClaim",
            },
            "relation_label_aliases": {
                "support": "support",
                "partial attack": "partial attack",
                "partial-attack": "partial attack",
                "attack": "attack",
            },
            "relation_label_display": {
                "support": "supports",
                "partial attack": "partial attacks",
                "attack": "attacks",
            },
            "relation_label_ids": {
                "support": 0,
                "partial attack": 1,
                "attack": 2,
            },
        }

    raise ValueError(f"Unsupported dataset: {dataset_name}")
