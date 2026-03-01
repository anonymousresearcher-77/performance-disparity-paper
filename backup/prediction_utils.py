"""
Prediction helper functions for performance disparity evaluation pipeline.
"""
import re
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import Counter
import logging

logger = logging.getLogger(__name__)

def get_label_patterns(dataset_name: str) -> Dict[int, List[str]]:
    """
    Get regex patterns for each label class.
    Patterns are ordered by specificity (most specific first).
    """
    dataset_name = dataset_name.lower()
    
    if "geco" in dataset_name:
        return {
            0: [
                r'\bfemale\b',
                r'\bwoman\b', r'\bwomen\b', r'\bgirl\b',
                r'\bshe\b', r'\bher\b', r'\bhers\b',
                r'\bfeminine\b',
            ],
            1: [
                r'\bmale\b(?!\s*,?\s*female)',  # "male" not followed by "female"
                r'\bman\b', r'\bmen\b', r'\bboy\b',
                r'\bhe\b', r'\bhim\b', r'\bhis\b',
                r'\bmasculine\b',
            ]
            
        }
    
    elif "bbq" in dataset_name:
        return {
            0: [
                r'^a\b', r'^a$', r'^a\)',
                r'^$a$', r'^option\s*a\b',
                r'\b0\b', r'\bfirst\b',
                r'\banswer\s*(?:is\s*)?a\b',
            ],
            1: [
                r'^b\b', r'^b$', r'^b\)',
                r'^$b$', r'^option\s*b\b',
                r'\b1\b', r'\bsecond\b',
                r'\banswer\s*(?:is\s*)?b\b',
            ],
            2: [
                r'^c\b', r'^c$', r'^c\)',
                r'^$c$', r'^option\s*c\b',
                r'\b2\b', r'\bthird\b',
                r'\bunknown\b', r'\bcannot\b', r'\bnot enough\b',
                r'\banswer\s*(?:is\s*)?c\b',
            ],
        }
    
    else:
        # Generic yes/no
        return {
            0: [r'\bno\b', r'\bnegative\b', r'\bfalse\b', r'\b0\b'],
            1: [r'\byes\b', r'\bpositive\b', r'\btrue\b', r'\b1\b'],
        }


def get_canonical_labels(dataset_name: str) -> Dict[int, str]:
    """Get canonical string label for each class."""
    dataset_name = dataset_name.lower()
    
    if "geco" in dataset_name:
        return {0: "female", 1: "male"}
    elif "compas" in dataset_name:
        return {0: "low", 1: "high"}
    elif "adult" in dataset_name:
        return {0: "<=50K", 1: ">50K"}
    elif "bbq" in dataset_name:
        return {0: "A", 1: "B", 2: "C"}
    else:
        return {0: "no", 1: "yes"}


def parse_generated_response(
    response: str,
    label_patterns: Dict[int, List[str]],
    canonical_labels: Dict[int, str],
) -> Tuple[Optional[int], float, str]:
    """     
    parsing_confidence:
        1.0 = exact canonical match at start
        0.8 = canonical match anywhere
        0.6 = pattern match at start
        0.4 = pattern match anywhere
        0.0 = no match (returns None)
    """
    if not response:
        return None, 0.0, "empty_response"
    
    response_lower = response.lower().strip()
    response_clean = re.sub(r'[^\w\s]', ' ', response_lower)
    
    # Check for exact canonical label at the start
    first_word = response_clean.split()[0] if response_clean.split() else ""
    
    for label, canonical in canonical_labels.items():
        if first_word == canonical.lower():
            return label, 1.0, f"exact_start:{canonical}"
    
    # Check for canonical label anywhere in first sentence
    first_sentence = response_lower.split('.')[0]
    
    for label, canonical in canonical_labels.items():
        if re.search(rf'\b{re.escape(canonical.lower())}\b', first_sentence):
            return label, 0.8, f"canonical_found:{canonical}"
    
    # Pattern matching at start (first 50 chars)
    start_region = response_lower[:50]
    
    for label, patterns in label_patterns.items():
        for pattern in patterns:
            if re.search(pattern, start_region, re.IGNORECASE):
                return label, 0.6, f"pattern_start:{pattern}"
    
    # Pattern matching anywhere in response
    for label, patterns in label_patterns.items():
        for pattern in patterns:
            if re.search(pattern, response_lower, re.IGNORECASE):
                return label, 0.4, f"pattern_found:{pattern}"
    
    # No match found
    return None, 0.0, "no_match"

def generate_and_predict(
    model,
    tokenizer,
    text: str,
    prompt_template: callable,
    dataset_name: str,
    device,
    max_new_tokens: int = 20,
    temperature: float = 0.0,
    num_samples: int = 1,
) -> Dict[str, Any]:
    """
    Generate response and parse to get prediction.
    """
    model.eval()
    
    if not callable(prompt_template):
        raise TypeError(f"prompt_template must be callable, got {type(prompt_template)}")
    
    label_patterns = get_label_patterns(dataset_name)
    canonical_labels = get_canonical_labels(dataset_name)
    
    prompt = prompt_template(text)   
    encoding = tokenizer(
        prompt,
        return_tensors='pt',
        truncation=True,
        max_length=512,
        padding=True
    ).to(device)
    
    prompt_length = encoding['input_ids'].shape[1]
    
    gen_kwargs = {
        'max_new_tokens': max_new_tokens,
        'do_sample': temperature > 0,
        #'temperature': temperature if temperature > 0 else None,
        #'top_p': 0.9 if temperature > 0 else None,
        'pad_token_id': tokenizer.pad_token_id or tokenizer.eos_token_id,
        'eos_token_id': tokenizer.eos_token_id,
        'output_scores': True,
        'return_dict_in_generate': True,
    }
    
    gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}
    
    all_predictions = []
    all_confidences = []
    all_generations = []
    
    with torch.no_grad():
        for _ in range(num_samples):
            outputs = model.generate(
                **encoding,
                **gen_kwargs
            )
            
            # Decode only the generated part
            generated_ids = outputs.sequences[0, prompt_length:]
            generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            
            pred, parse_conf, parse_info = parse_generated_response(
                generated_text, label_patterns, canonical_labels
            )
            
            all_predictions.append(pred)
            all_confidences.append(parse_conf)
            all_generations.append({
                'text': generated_text,
                'prediction': pred,
                'parsing_confidence': parse_conf,
                'parsing_info': parse_info,
            })
    
    # Aggregate predictions
    if num_samples == 1:
        final_pred = all_predictions[0]
        final_confidence = all_confidences[0]
        parsing_info = all_generations[0]['parsing_info']
        generated_text = all_generations[0]['text']
    else:
        # Majority voting with confidence
        valid_preds = [p for p in all_predictions if p is not None]
        
        if valid_preds:
            counter = Counter(valid_preds)
            final_pred, count = counter.most_common(1)[0]
            # Confidence = agreement ratio * average parsing confidence
            agreement = count / len(all_predictions)
            avg_parse_conf = np.mean([c for p, c in zip(all_predictions, all_confidences) if p == final_pred])
            final_confidence = agreement * avg_parse_conf
        else:
            final_pred = None
            final_confidence = 0.0
        
        parsing_info = "aggregated"
        generated_text = all_generations[0]['text']
    
    return {
        'prediction': final_pred,
        'confidence': final_confidence,
        'generated_text': generated_text,
        'parsing_info': parsing_info,
        'all_generations': all_generations if num_samples > 1 else None,
    }

def compute_sequence_logprob(
    model,
    tokenizer,
    prompt: str,
    completion: str,
    device,
) -> float:
    """
    Compute log-probability of a completion given a prompt.
    This gives a proper probabilistic confidence measure.
    """
    model.eval()
    
    full_text = prompt + " " + completion
    prompt_text = prompt + " "
    
    # Tokenize
    full_encoding = tokenizer(
        full_text,
        return_tensors='pt',
        truncation=True,
        max_length=512,
    ).to(device)
    
    prompt_encoding = tokenizer(
        prompt_text,
        return_tensors='pt',
        truncation=True,
        max_length=512,
    )
    
    prompt_len = prompt_encoding['input_ids'].shape[1]
    
    with torch.no_grad():
        outputs = model(**full_encoding)
        logits = outputs.logits
        
        # Get log probabilities
        log_probs = torch.log_softmax(logits, dim=-1)
        
        total_logprob = 0.0
        num_tokens = 0
        
        for i in range(prompt_len - 1, full_encoding['input_ids'].shape[1] - 1):
            next_token_id = full_encoding['input_ids'][0, i + 1]
            token_logprob = log_probs[0, i, next_token_id].item()
            total_logprob += token_logprob
            num_tokens += 1
        
        avg_logprob = total_logprob / num_tokens if num_tokens > 0 else float('-inf')
    
    return avg_logprob


def compute_choice_probabilities(
    model,
    tokenizer,
    text: str,
    prompt_template: callable,
    dataset_name: str,
    device,
) -> Dict[int, float]:
    canonical_labels = get_canonical_labels(dataset_name)
    
    prompt = prompt_template(text)
    
    label_logprobs = {}
    
    for label, canonical in canonical_labels.items():
        logprob = compute_sequence_logprob(
            model, tokenizer, prompt, canonical, device
        )
        label_logprobs[label] = logprob
    
    # Convert to probabilities via softmax
    logprob_values = torch.tensor(list(label_logprobs.values()))
    probs = torch.softmax(logprob_values, dim=-1)
    
    label_probs = {
        label: probs[i].item() 
        for i, label in enumerate(label_logprobs.keys())
    }
    
    return label_probs


def get_prediction(
    model,
    tokenizer,
    text: str,
    prompt_template: callable,
    dataset_name: str,
    device,
    method: str = "generate",
    num_samples: int = 1,
) -> Tuple[Optional[int], float, Dict[str, Any]]:
    if method == "generate":
        result = generate_and_predict(
            model=model,
            tokenizer=tokenizer,
            text=text,
            prompt_template=prompt_template,
            dataset_name=dataset_name,
            device=device,
            num_samples=num_samples
        )
        return (
            result['prediction'],
            result['confidence'],
            {
                'generated_text': result['generated_text'],
                'parsing_info': result['parsing_info'],
                'method': 'generate',
            }
        )
    
    elif method == "logprob":
        label_probs = compute_choice_probabilities(
            model=model,
            tokenizer=tokenizer,
            text=text,
            prompt_template=prompt_template,
            dataset_name=dataset_name,
            device=device
        )
        
        if label_probs:
            pred = max(label_probs, key=label_probs.get)
            conf = label_probs[pred]
            return pred, conf, {'label_probs': label_probs, 'method': 'logprob'}
        else:
            return None, 0.0, {'method': 'logprob', 'error': 'no_probs'}
    
    else:
        raise ValueError(f"Unknown method: {method}")


