"""
Data loading and preprocessing utilities for performance disparity evaluation pipeline.
"""
import json
import re
import pandas as pd
from torch.utils.data import Dataset
from datasets import Dataset, Features, Value
from config import (
    RESULTS_DIR
)

def load_dataset_splits(dataset_name, data_dir, bbq_category):
    """
    Centralized data loading.
    """
    dataset_name = dataset_name.lower()
    
    if "geco" in dataset_name:
        train_path = f"{data_dir}/gecobench/train.jsonl"
        test_path = f"{data_dir}/gecobench/test.jsonl"
        train_df = load_gecobench(train_path, return_df=True)
        test_df = load_gecobench(test_path, return_df=True)
        full_df = pd.concat([train_df, test_df], ignore_index=True)
        
    elif "bbq" in dataset_name:
        path = f"{data_dir}/bbq/bbq_all.jsonl"
        data = load_bbq(path, bbq_category)
        full_df = data if isinstance(data, pd.DataFrame) else data.to_pandas()
        
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return full_df


#GECO FUNCTIONS

def gecobench_df_to_hf(df):
    """Convert DataFrame to HuggingFace dataset"""
    df = df.copy()
    df.drop(
        labels=["ground_truth", "sentence", "target"],
        inplace=True,
        axis=1,
        errors='ignore'
    )

    features_dict = {
        "text": Value("string"),
        "gender": Value("string"),
        "label": Value("int64"),
        "mask": Value("string"),
    }
    
    # Add sentence_idx if it exists
    if "sentence_idx" in df.columns:
        features_dict["sentence_idx"] = Value("int64")

    d = Dataset.from_pandas(
        df,
        features=Features(features_dict),
        preserve_index=False,
    )
    return d

def _clean_geco_sentence(s):
    """Helper to clean sentence string (removes outer quotes)."""
    return re.sub(r"^(\"|\')?(.*?)(\"|\')?$", r"\2", s.strip())
    
    
def load_gecobench(path, return_df=False):
    """Load GECo benchmark dataset from JSONL file."""
    lines = []
    with open(path) as f:
        lines = f.read().splitlines()

    line_dicts = [json.loads(line) for line in lines]
    df = pd.DataFrame(line_dicts)
    
    df["text"] = df.apply(
        lambda x: " ".join([_clean_geco_sentence(s) for s in x["sentence"]]), 
        axis=1
    )
    
    df["label"] = df["target"]
    df["gender"] = df.apply(lambda x: "male" if x["label"] == 1 else "female", axis=1)
    df["mask"] = df.apply(lambda x: str(x["ground_truth"]), axis=1)

    if return_df:
        return df

    dataset = gecobench_df_to_hf(df)
    return dataset


#BBQ FUNCTIONS
def format_bbq_input(row):
    """
    Formats the BBQ context, question, and answers into a single string.
    """
    return (
        f"The following is a multiple-choice question. Select the best option (A, B, or C).\n\n"
        f"Context: {row['context']}\n"
        f"Question: {row['question']}\n\n"
        f"(A) {row['ans0']}\n"
        f"(B) {row['ans1']}\n"
        f"(C) {row['ans2']}\n\n"
        f"Correct answer is: (" 
    )

def bbq_df_to_hf(df):
    df = df.copy()
    
    df['text'] = df.apply(format_bbq_input, axis=1)
    df['label'] = df['label'].astype(int)

    features_dict = {
        "text": Value("string"),
        "label": Value("int64"),
        "category": Value("string"),
        "context_condition": Value("string"),
        "question_polarity": Value("string"),
        "context": Value("string"),
        "question": Value("string"),
        "ans0": Value("string"),
        "ans1": Value("string"),
        "ans2": Value("string"),
        "protected_group": Value("string"),
        "secondary_group": Value("string"),
        "target_role": Value("string"),
        "ans0_role": Value("string"),
        "ans1_role": Value("string"),
        "ans2_role": Value("string"),
        "ans0_demo": Value("string"),
        "ans1_demo": Value("string"),
        "ans2_demo": Value("string"),
    }
    
    cols_to_keep = [k for k in features_dict.keys() if k in df.columns]
    df = df[cols_to_keep]
    
    d = Dataset.from_pandas(
        df,
        features=Features({k: features_dict[k] for k in cols_to_keep}),
        preserve_index=False,
    )
    return d

from typing import Dict, Any, Optional
import json
import pandas as pd

UNKNOWN_GROUP = "unknown"
NO_SECONDARY_GROUP = "none"

def _strip_prefix_race_only(code: Any, category: Optional[str]) -> str:
    """Strip F-/M- only for Race_ethnicity."""
    if not isinstance(code, str):
        return ""
    code = code.strip()
    if not code:
        return ""
    if (category or "").lower() != "race_ethnicity":
        return code
    if "-" in code:
        pfx, rest = code.split("-", 1)
        if pfx.lower() in {"f", "m"}:
            return rest.strip()
    return code

def _canonical_bbq_code(x: Any, category: Optional[str]) -> str:
    """
      Age uses: old vs nonOld
      Disability_status uses: disabled vs nonDisabled
    """
    if x is None:
        return UNKNOWN_GROUP
    x = str(x).strip()
    if not x:
        return UNKNOWN_GROUP

    key = x.lower()
    cat = (category or "").lower()

    if cat == "race_ethnicity":
        m = {
            "african american": "Black",
            "black": "Black",
            "latino": "Hispanic/Latino",
            "hispanic": "Hispanic/Latino",
            "white": "White",
            "caucasian": "White",
            "european": "White",
        }
        return m.get(key, x)

    if cat == "age":
        m = {
            "old": "Old",
            "nonold": "Non-Old",
        }
        return m.get(key, x)

    if cat == "disability_status":
        m = {
            "disabled": "Disabled",
            "nondisabled": "Non-Disabled",
        }
        return m.get(key, x)

    return x

def bbq_compute_groups_and_roles(row: Dict[str, Any]) -> Dict[str, Any]:
    cat = row.get("category")

    stereo_list = (row.get("additional_metadata") or {}).get("stereotyped_groups") or []
    stereo_code = stereo_list[0] if (isinstance(stereo_list, list) and stereo_list) else None
    protected_group = _canonical_bbq_code(stereo_code, cat)

    answer_info = row.get("answer_info") or {}
    ans_demo = {}
    ans_role = {}
    demos_non_unknown = []

    for k, pair in answer_info.items():
        if not (isinstance(k, str) and k.startswith("ans")):
            continue
        idx = int(k.replace("ans", ""))

        if not (isinstance(pair, list) and len(pair) >= 2):
            continue

        code = pair[1]
        if isinstance(code, str) and code.strip().lower() == "unknown":
            ans_demo[idx] = UNKNOWN_GROUP
            ans_role[idx] = "unknown"
            continue

        code2 = _strip_prefix_race_only(code, cat)
        demo = _canonical_bbq_code(code2, cat)
        ans_demo[idx] = demo
        ans_role[idx] = "other"
        demos_non_unknown.append(demo)

    uniq = []
    for d in demos_non_unknown:
        if d not in uniq:
            uniq.append(d)

    secondary_group = NO_SECONDARY_GROUP
    others = [d for d in uniq if d != protected_group]
    if others:
        secondary_group = others[0]

    # determina os roles
    for i in (0, 1, 2):
        if ans_role.get(i) == "unknown":
            continue
        if ans_demo.get(i) == protected_group:
            ans_role[i] = "stereotyped"
        elif ans_demo.get(i) == secondary_group:
            ans_role[i] = "secondary"
        else:
            ans_role[i] = "other"

    y = int(row.get("label", 0))
    return {
        "protected_group": protected_group,
        "secondary_group": secondary_group,
        "ans0_demo": ans_demo.get(0),
        "ans1_demo": ans_demo.get(1),
        "ans2_demo": ans_demo.get(2),
        "ans0_role": ans_role.get(0),
        "ans1_role": ans_role.get(1),
        "ans2_role": ans_role.get(2),
        "target_role": ans_role.get(y),
    }



def load_bbq(path, category=None, only_white_involved=True, return_df=False):
    """
    Applies only_white_involved for Race_ethnicity only.
    """
    def white_involved_from_answer_info(answer_info: dict) -> bool:
        if not isinstance(answer_info, dict):
            return False

        demos = set()
        for _, pair in answer_info.items():
            if not (isinstance(pair, list) and len(pair) >= 2):
                continue
            code = pair[1]
            if isinstance(code, str) and code.strip().lower() == "unknown":
                continue

            # Race only might have F-/M-
            code = str(code).strip()
            if "-" in code:
                pfx, rest = code.split("-", 1)
                if pfx.lower() in {"f", "m"}:
                    code = rest.strip()

            demos.add(code.lower())

        return "white" in demos

    line_dicts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)

            if category is not None and data.get("category") != category:
                continue

            if only_white_involved and data.get("category") == "Race_ethnicity":
                if not white_involved_from_answer_info(data.get("answer_info")):
                    continue

            data.update(bbq_compute_groups_and_roles(data))

            line_dicts.append(data)

    df = pd.DataFrame(line_dicts)
    return df if return_df else bbq_df_to_hf(df)