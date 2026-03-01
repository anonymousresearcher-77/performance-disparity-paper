"""
AOPC (Area Over Perturbation Curve) metric computation for both Comprehensiveness and Sufficiency.
"""
import numpy as np
import torch
import copy


def _get_fallback_token_id(tokenizer) -> int:
    """
    Choose a token id that is always valid as a minimal 1-token input.
    Prefer eos, then pad, then unk, else 0.
    """
    for attr in ("eos_token_id", "pad_token_id", "unk_token_id"):
        tid = getattr(tokenizer, attr, None)
        if tid is not None:
            return int(tid)
    return 0


def _get_mask_token_id(tokenizer) -> int | None:
    """
    Get a usable mask token id. If tokenizer has no mask token, fall back to pad/unk/eos.
    Returns None only if nothing is available (extremely rare).
    """
    tid = getattr(tokenizer, "mask_token_id", None)
    if tid is not None:
        return int(tid)

    for attr in ("pad_token_id", "unk_token_id", "eos_token_id"):
        tid = getattr(tokenizer, attr, None)
        if tid is not None:
            return int(tid)

    return None


@torch.no_grad()
def compute_aopc_custom(
    explanation,
    model,
    tokenizer,
    device,
    mode="comprehensiveness",
    k_values=None,
    remove_first_last=True,
    perturbation_strategy="remove",
    only_positive_scores=False,
    skip_duplicate_rationales=True,
    normalize=True,
    debug=False,
):
    if k_values is None:
        k_values = [i / 10 for i in range(1, 11)]  # 0.1, 0.2, ..., 1.0

    try:
        text = explanation.text
        scores = explanation.scores
        target = explanation.target

        helper_type = getattr(explanation, "helper_type", "classification")
        if perturbation_strategy == "remove" and helper_type == "token-classification":
            perturbation_strategy = "mask"

        # Determine ids we might need for guards
        fallback_token_id = _get_fallback_token_id(tokenizer)
        mask_token_id = _get_mask_token_id(tokenizer) if perturbation_strategy == "mask" else None

        # Convert scores to numpy and validate
        if isinstance(scores, torch.Tensor):
            scores = scores.detach().cpu().numpy()
        else:
            scores = np.array(scores)

        if not np.isfinite(scores).all():
            scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

        if scores.std() < 1e-10:
            return None

        # Tokenize input
        item = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)

        # Use attention_mask to get true length
        input_len = int(item["attention_mask"].sum().item())
        input_ids_full = item["input_ids"][0][:input_len].tolist()
        num_tokens_full = len(input_ids_full)

        # Handle special tokens 
        input_ids = input_ids_full.copy()
        num_tokens = len(input_ids)

        if remove_first_last and num_tokens >= 2:
            # remove first/last from token IDs
            input_ids = input_ids[1:-1]

            tokens = getattr(explanation, "tokens", None)
            if tokens and len(tokens) > 0 and tokenizer.cls_token == tokens[0]:
                # remove from scores too
                scores = scores[1:-1]

            num_tokens = len(input_ids)

        # Align scores with tokens
        if len(scores) != num_tokens:
            if len(scores) > num_tokens:
                scores = scores[:num_tokens]
            else:
                scores = np.pad(scores, (0, num_tokens - len(scores)))

        # Get original prediction (baseline, for normalization)
        inputs = {k: v.to(device) for k, v in item.items()}
        outputs = model(**inputs)
        logits = outputs.logits

        target_token_pos_idx = getattr(explanation, "target_token_pos_idx", None)
        if target_token_pos_idx is not None and len(logits.shape) == 3:
            logits = logits[:, target_token_pos_idx, :]

        original_probs = torch.softmax(logits, dim=-1)[0]
        target_pos_idx = getattr(explanation, "target_pos_idx", target)
        original_prob = float(original_probs[target_pos_idx].item())

        # Sort tokens by importance
        if num_tokens == 0:
            return None

        if only_positive_scores:
            importance_scores = np.where(scores > 0, scores, -np.inf)
        else:
            importance_scores = np.abs(scores)

        sorted_indices = np.argsort(importance_scores)[::-1]

        if debug:
            top5_idx = sorted_indices[:5]
            top5_scores = [scores[i] for i in top5_idx]
            top5_tokens = [tokenizer.decode([input_ids[i]]) for i in top5_idx]
            print(f"        Top-5 important: {list(zip(top5_tokens, [f'{s:.4f}' for s in top5_scores]))}")

        # Compute suff for normalization
        s_empty = None
        if normalize:
            try:
                if perturbation_strategy == "remove":
                    empty_ids = np.array([fallback_token_id], dtype=np.int64)
                else:
                    if mask_token_id is None:
                        normalize = False
                        empty_ids = None
                    else:
                        empty_ids = np.full((max(1, num_tokens),), mask_token_id, dtype=np.int64)

                if normalize and empty_ids is not None:
                    empty_input_ids = torch.from_numpy(empty_ids).to(device).long().unsqueeze(0)
                    empty_attention_mask = torch.ones_like(empty_input_ids)

                    empty_outputs = model(input_ids=empty_input_ids, attention_mask=empty_attention_mask)
                    empty_logits = empty_outputs.logits
                    if target_token_pos_idx is not None and len(empty_logits.shape) == 3:
                        empty_logits = empty_logits[:, target_token_pos_idx, :]

                    empty_probs = torch.softmax(empty_logits, dim=-1)[0]
                    empty_prob = float(empty_probs[target_pos_idx].item())

                    # Suff(X, ŷ, ∅) = 1 - max(0, p(ŷ|X) - p(ŷ|∅))
                    s_empty = 1 - max(0.0, original_prob - empty_prob)

                    if debug:
                        print(f"        Empty input prob[{target_pos_idx}]: {empty_prob:.4f}")
                        print(f"        S(X, ŷ, ∅): {s_empty:.4f}")

            except Exception as e:
                normalize = False
                s_empty = None

        # Prepare perturbation token (masking strategy)
        if perturbation_strategy == "mask":
            if mask_token_id is None:
                return None

        # Compute AOPC for each k
        aopc_scores = []
        last_rationale_set = None

        for k in k_values:
            num_tokens_to_perturb = max(1, int(k * num_tokens))

            if mode == "comprehensiveness":
                indices_to_modify = sorted_indices[:num_tokens_to_perturb]
            else:  # sufficiency
                indices_to_keep = set(sorted_indices[:num_tokens_to_perturb].tolist())
                indices_to_modify = np.array([i for i in range(num_tokens) if i not in indices_to_keep])

            current_rationale_set = set(indices_to_modify.tolist() if hasattr(indices_to_modify, "tolist") else list(indices_to_modify))
            if skip_duplicate_rationales and last_rationale_set is not None and current_rationale_set == last_rationale_set:
                if len(aopc_scores) > 0:
                    aopc_scores.append(aopc_scores[-1])
                continue
            last_rationale_set = current_rationale_set

            # Apply perturbation
            if perturbation_strategy == "remove":
                sample = np.array(copy.copy(input_ids), dtype=np.int64)
                perturbed_token_ids = np.delete(sample, list(indices_to_modify)).astype(np.int64)
            else:
                sample = np.array(copy.copy(input_ids), dtype=np.int64)
                if mode == "sufficiency":
                    mask_not_top = np.ones(sample.size, dtype=bool)
                    mask_not_top[sorted_indices[:num_tokens_to_perturb]] = False
                    sample[mask_not_top] = mask_token_id
                else:
                    sample[list(indices_to_modify)] = mask_token_id
                perturbed_token_ids = sample.astype(np.int64)

            # never allow empty input_ids
            if perturbed_token_ids.size == 0:
                perturbed_token_ids = np.array([fallback_token_id], dtype=np.int64)

            # Run model directly on ids
            perturbed_input_ids = torch.from_numpy(perturbed_token_ids).to(device).long().unsqueeze(0)
            perturbed_attention_mask = torch.ones_like(perturbed_input_ids)

            perturbed_outputs = model(input_ids=perturbed_input_ids, attention_mask=perturbed_attention_mask)
            perturbed_logits = perturbed_outputs.logits
            if target_token_pos_idx is not None and len(perturbed_logits.shape) == 3:
                perturbed_logits = perturbed_logits[:, target_token_pos_idx, :]

            perturbed_probs = torch.softmax(perturbed_logits, dim=-1)[0]
            perturbed_prob = float(perturbed_probs[target_pos_idx].item())

            prob_change = original_prob - perturbed_prob
            aopc_scores.append(prob_change)

            if debug:
                print(f"        {k*100:4.0f}% | {len(indices_to_modify):14d} | {perturbed_prob:13.4f} | {prob_change:+.4f}")

        # Final AOPC
        if len(aopc_scores) == 0:
            return None

        aopc_mean = float(np.mean(aopc_scores))

        # Normalization
        if normalize and s_empty is not None:
            denominator = 1 - s_empty
            if abs(denominator) < 1e-6:
                if debug:
                    print(f"        [DEBUG] Denominator too small (1 - Suff(X,ŷ,∅) = {denominator:.6f})")
                    print("        [DEBUG] Cannot normalize, returning raw AOPC")
            else:
                if mode == "sufficiency":
                    s_avg = 1 - max(0.0, aopc_mean)
                    normalized_aopc = (s_avg - s_empty) / denominator
                else:  # comprehensiveness
                    c_avg = max(0.0, aopc_mean)
                    normalized_aopc = c_avg / denominator

                aopc_mean = float(normalized_aopc)

        return aopc_mean

    except Exception as e:
        if debug:
            print(f"        [DEBUG] AOPC computation error: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
        return None