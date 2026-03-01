"""
Sensitivity metric computation using PGD attack.
"""
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel

from config import PGD_NUM_STEPS, MODEL_NAME
from model_utils import load_model_with_retry


def _get_id_tokens_top_k(soft_score_explanation, k, only_pos=True):
    if only_pos:
        id_top_k = [
            i
            for i in np.array(soft_score_explanation).argsort()[-k:][::-1]
            if soft_score_explanation[i] > 0
        ]
    else:
        soft_score_explanation = np.abs(np.array(soft_score_explanation))
        id_top_k = np.array(soft_score_explanation).argsort()[-k:][::-1]

    if len(id_top_k) == 0:
        return None

    return id_top_k


def get_discrete_explanation_topK(score_explanation, topK, only_pos=False):
    """Get discrete explanation with top-K tokens."""
    topk_indices = _get_id_tokens_top_k(score_explanation, topK, only_pos=only_pos)
    
    if topk_indices is None:
        return None
    
    return [1 if i in topk_indices else 0 for i in range(len(score_explanation))]


def compute_sensitivity(explanation, model, tokenizer, device, top_k=10, remove_first_last=True, base_model=None):
    """Compute sensitivity metric using PGD attack."""
    text = explanation.text 
    score_explanation = explanation.scores

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
    input_len = inputs["attention_mask"].sum().item()
    input_ids = inputs["input_ids"][0][:input_len].tolist()

    if len(score_explanation) > input_len:
        score_explanation = score_explanation[:input_len]
    elif len(score_explanation) < input_len:
        score_explanation = np.pad(score_explanation, (0, input_len - len(score_explanation)))

    if remove_first_last and len(input_ids) > 2:
        inputs = {
            "input_ids": inputs["input_ids"][:, 1:-1],
            "attention_mask": inputs["attention_mask"][:, 1:-1],
        }
        if len(score_explanation) == len(input_ids):
            score_explanation = score_explanation[1:-1]

    n = min(len(score_explanation) - 1, top_k)
    if n < 1:
        return None
    
    thresholds = list(range(1, n))
    epsilons = []

    should_cleanup = False
    if base_model is None:
        print("Warning: base_model not provided, loading new instance...")
        base_model = load_model_with_retry(AutoModel, MODEL_NAME, use_safetensors=True)
        base_model.to(device)
        base_model.eval()
        should_cleanup = True

    with torch.no_grad():
        try:
            if hasattr(base_model, 'transformer'):
                outputs = base_model.transformer(**inputs, output_hidden_states=True)
                token_embeddings = outputs.last_hidden_state
            elif hasattr(base_model, 'model'):
                outputs = base_model.model(**inputs, output_hidden_states=True)
                token_embeddings = outputs.last_hidden_state
            else:
                outputs = base_model(**inputs, output_hidden_states=True)
                token_embeddings = outputs.last_hidden_state
        except Exception as e:
            print(f"Error getting embeddings: {e}")
            if hasattr(base_model, 'get_input_embeddings'):
                token_embeddings = base_model.get_input_embeddings()(inputs["input_ids"])
            else:
                if should_cleanup:
                    del base_model
                    torch.cuda.empty_cache()
                return None

    with torch.no_grad():
        original_outputs = model(**inputs)
        y = torch.argmax(original_outputs.logits, dim=-1)

    def pgd_attack(embeddings, epsilon, alpha, num_steps, perturbation_vector, y):
        """PGD attack implementation."""
        perturbed_embeddings = embeddings.clone().detach().requires_grad_(True)
        
        for step in range(num_steps):
            if perturbed_embeddings.grad is not None:
                perturbed_embeddings.grad.zero_()            
            classificator_inputs = {
                "attention_mask": inputs["attention_mask"],
                "inputs_embeds": perturbed_embeddings,
            }
            logits = model(**classificator_inputs).logits
            loss = F.cross_entropy(logits, y)
            loss.backward()

            with torch.no_grad():
                grad = perturbed_embeddings.grad.clone()
                mask = (
                    torch.tensor(perturbation_vector, dtype=torch.float32)
                    .unsqueeze(0)
                    .unsqueeze(-1)
                    .to(device)
                )
                mask = mask.expand_as(grad)
                grad = grad * mask
                perturbed_embeddings = perturbed_embeddings + alpha * grad.sign()
                perturbation = torch.clamp(
                    perturbed_embeddings - embeddings, -epsilon, epsilon
                )
                perturbed_embeddings = (embeddings + perturbation).detach().requires_grad_(True)

                model.zero_grad()
                if perturbed_embeddings.grad is not None:
                    perturbed_embeddings.grad.zero_()

        return perturbed_embeddings

    def binary_search_epsilon(token_embeddings, perturbation_vector, alpha, num_steps, y,
                              tol=1e-3, max_iter=15):
        """Binary search for minimum epsilon that changes prediction."""
        low = 0.0
        high = 1.0
        best_epsilon = low

        for i in range(max_iter):
            mid = (low + high) / 2.0
            perturbed_embeddings = pgd_attack(
                token_embeddings, mid, alpha, num_steps, perturbation_vector, y
            )
            classificator_inputs = {
                "attention_mask": inputs["attention_mask"],
                "inputs_embeds": perturbed_embeddings,
            }

            with torch.no_grad():
                classification_outputs = model(**classificator_inputs)
                logits = classification_outputs.logits
                predictions = torch.argmax(logits, dim=-1)

            if predictions != y:
                best_epsilon = mid
                high = mid
            else:
                low = mid

            if high - low < tol:
                break

        return best_epsilon

    alpha = 0.1
    num_steps = PGD_NUM_STEPS

    for v in thresholds:
        perturbation_vector = get_discrete_explanation_topK(
            score_explanation, v, only_pos=False
        )
        try:
            epsilon = binary_search_epsilon(
                token_embeddings, perturbation_vector, alpha, num_steps, y
            )
            epsilons.append(epsilon)
        except Exception as e:
            print(f"Error computing epsilon for threshold {v}: {e}")
            continue

    if len(epsilons) > 0 and len(thresholds) > 0:
        thresholds = thresholds[:len(epsilons)]
        sens_auc = np.trapz(epsilons, thresholds)
    else:
        sens_auc = None

    if should_cleanup:
        del base_model
        torch.cuda.empty_cache()

    return sens_auc
