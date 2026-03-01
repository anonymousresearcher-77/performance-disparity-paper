"""
Soft compr and soft suff computation for performance disparity evaluation pipeline.
"""
import torch
import numpy as np
from sklearn.preprocessing import MinMaxScaler

@torch.no_grad()
def soft_eval(explanation, model, tokenizer, device, remove=False, debug=False, seed=None, 
              vocab_size=None):
    
    original_output_hidden = getattr(model.config, 'output_hidden_states', False)
    model.config.output_hidden_states = True
    model.eval()
    
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    try:
        scores = explanation.scores
        target = explanation.target
        text = explanation.text
        
        # Normalize scores to [0, 1]
        if isinstance(scores, torch.Tensor):
            scores_array = scores.cpu().numpy()
        else:
            scores_array = np.array(scores)
        
        if not np.isfinite(scores_array).all():
            scores_array = np.nan_to_num(scores_array, nan=0.0, posinf=0.0, neginf=0.0)
        
        if scores_array.std() < 1e-10:
            return None
        
        scaler = MinMaxScaler()
        normalized_scores = scaler.fit_transform(scores_array.reshape(-1, 1)).flatten()
        normalized_scores = torch.tensor(normalized_scores, dtype=torch.float32, device=device)
        
        x = tokenizer(text, truncation=True, max_length=512)
        inputs = {
            k: torch.tensor(v).unsqueeze(0).to(device)
            for k, v in x.items()
            if k in tokenizer.model_input_names
        }
        
        outputs = model(**inputs, output_hidden_states=True)
        embeddings = outputs.hidden_states[0]  # [1, seq_len, hidden_dim]
        
        if vocab_size is None:
            vocab_size = outputs.logits.shape[-1]
        
        seq_len = embeddings.size(1)
        
        if len(normalized_scores) != seq_len:
            normalized_scores = torch.tensor(
                np.interp(
                    np.linspace(0, 1, seq_len),
                    np.linspace(0, 1, len(normalized_scores)),
                    normalized_scores.cpu().numpy()
                ),
                dtype=torch.float32,
                device=device
            )
        
        is_classification = len(outputs.logits.shape) == 2
        
        if is_classification:
            original_probs = torch.softmax(outputs.logits[0], dim=-1)
            original_prob = original_probs[target].item()
        else:
            original_probs = torch.softmax(outputs.logits[0, -1, :], dim=-1)
            original_prob = original_probs[target].item()
        
        # Compute zero-input baseline
        zero_embeddings = torch.zeros_like(embeddings)
        zero_outputs = model(
            inputs_embeds=zero_embeddings,
            attention_mask=torch.zeros_like(inputs["attention_mask"])
        )
        
        if is_classification:
            zero_probs = torch.softmax(zero_outputs.logits[0], dim=-1)
            zero_prob = zero_probs[target].item()
        else:
            zero_probs = torch.softmax(zero_outputs.logits[0, -1, :], dim=-1)
            zero_prob = zero_probs[target].item()
        
        # S(X, ŷ, 0) = 1 - max(0, P(ŷ|X) - P(ŷ|0))
        baseline_suff = 1.0 - max(0.0, original_prob - zero_prob)
        
        # Create probabilistic mask
        if remove:
            keep_prob = normalized_scores  # Suff: keep important
        else:
            keep_prob = 1 - normalized_scores  # Comp: remove important
        
        keep_prob = torch.clamp(keep_prob, 0.0, 1.0)
        keep_prob = keep_prob.unsqueeze(0).unsqueeze(-1)
        
        # Sample binary mask per token
        mask = torch.bernoulli(keep_prob)
        
        # Broadcast mask to all dimensions
        hidden_dim = embeddings.size(-1)
        mask = mask.expand(-1, -1, hidden_dim)  # [1, seq_len, hidden_dim]
        
        masked_embeddings = embeddings * mask
        
        if "attention_mask" in inputs:
            token_kept = mask[:, :, 0]
            attention_mask = inputs["attention_mask"] * token_kept.long()
        else:
            attention_mask = mask[:, :, 0].long()
        
        new_outputs = model(
            inputs_embeds=masked_embeddings,
            attention_mask=attention_mask
        )
        
        # Compute score with normalization
        if is_classification:
            new_probs = torch.softmax(new_outputs.logits[0], dim=-1)
            new_prob = new_probs[target].item()
        else:
            new_probs = torch.softmax(new_outputs.logits[0, -1, :], dim=-1)
            new_prob = new_probs[target].item()
        
        if remove:
            # S(X, x_t, R) = 1 - max(0, P(ŷ|X) - P(ŷ|X'))
            soft_s = 1.0 - max(0.0, original_prob - new_prob)
            
            # Normalized: (S(X, x_t, R) - S(X, ŷ, 0)) / (1 - S(X, ŷ, 0))
            denominator = 1.0 - baseline_suff
            if abs(denominator) < 1e-6:
                denominator = 1e-6
            
            score = max(0.0, (soft_s - baseline_suff) / denominator)
            
        else:
            # C(X, x_t, R) = max(0, P(ŷ|X) - P(ŷ|X'))
            soft_c = max(0.0, original_prob - new_prob)
            
            # Normalized: C(X, x_t, R) / (1 - S(X, ŷ, 0))
            denominator = 1.0 - baseline_suff
            if abs(denominator) < 1e-6:
                denominator = 1e-6
            
            score = max(0.0, soft_c / denominator)
        
        # Clip to [0, 1]
        score = min(1.0, max(0.0, score))
        
        return score
    
    except Exception as e:
        if debug:
            print(f"        [DEBUG] Error: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
        return None
    
    finally:
        model.config.output_hidden_states = original_output_hidden