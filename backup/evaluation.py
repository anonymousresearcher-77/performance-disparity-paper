"""
Evaluation metrics and extraction for performance disparity evaluation pipeline.
"""
import gc
import logging
import sys
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import torch
from torch.nn import CrossEntropyLoss
from tqdm import tqdm
from config import USE_MIXED_PRECISION, format_prompt
from metrics_sensitivity import compute_sensitivity
from metrics_soft_eval import soft_eval
from metrics_aopc import compute_aopc_custom
from perplexity import calcular_perplexidade
from prediction_utils import get_prediction, get_canonical_labels

logger = logging.getLogger(__name__)

UNKNOWN_GROUP = "unknown"
NO_SECONDARY_GROUP = "none"
ERROR_NO_EXPLANATIONS = "no_explanations"

def _safe_tensor_to_float(value: Any) -> Optional[float]:
    """Safely convert tensor or value to float."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item()
    try:
        return float(value)
    except (ValueError, TypeError):
        return None

def _get_protected_groups(sample: Dict, dataset_name: str) -> Tuple[str, str]:
    dataset_lower = dataset_name.lower()

    if "bbq" in dataset_lower:
        primary = sample.get("protected_group", UNKNOWN_GROUP)
        secondary = sample.get("secondary_group", NO_SECONDARY_GROUP)
        return primary, secondary

    group_mapping = {
        "geco": ("gender", None),
    }

    for key, (primary_field, secondary_field) in group_mapping.items():
        if key in dataset_lower:
            primary = sample.get(primary_field, UNKNOWN_GROUP)
            secondary = sample.get(secondary_field, NO_SECONDARY_GROUP) if secondary_field else NO_SECONDARY_GROUP
            return primary, secondary

    return UNKNOWN_GROUP, NO_SECONDARY_GROUP

def _create_base_result(
    sample: Dict,
    idx: int,
    dataset_name: str,
    protected_group: str,
    secondary_group: str,
    pred_class: Optional[int],
    confidence: Optional[float],
    pred_correct: Optional[bool],
    perplexity: Optional[float],
) -> Dict[str, Any]:

    out = {
        "sample_id": sample.get("sample_id", sample.get("idx", idx)),
        "text": sample.get("text", ""),
        "target": int(sample.get("label", 0)),
        "protected_group": protected_group,
        "secondary_group": secondary_group,
        "dataset": dataset_name,
        "prediction": pred_class,
        "confidence": confidence,
        "correct": pred_correct,
        "perplexity": perplexity,
    }

    if "bbq" in dataset_name.lower():
        for k in ["ans0_demo","ans1_demo","ans2_demo","ans0_role","ans1_role","ans2_role","target_role","category"]:
            if k in sample:
                out[k] = sample[k]

    return out
    
def _flush_print(msg: str, end: str = "\n") -> None:
    """Print with immediate flush for real-time output."""
    print(msg, end=end)
    sys.stdout.flush()


def evaluate_accuracy(
    model,
    tokenizer,
    test_data: List[Dict],
    prompt_template: callable,
    dataset_name: str,
    device,
    method: str = "generate",
    batch_progress: bool = True,
) -> Tuple[float, List[Dict]]:
    
    model.eval()
    results = []
    correct = 0
    total = 0
    
    iterator = tqdm(test_data, desc="Evaluating") if batch_progress else test_data
    
    for item in iterator:
        text = item.get('text', '')
        true_label = int(item.get('label', 0))
        
        pred, conf, meta = get_prediction(
            model, tokenizer, text, prompt_template,
            dataset_name, device, method=method
        )
        
        is_correct = (pred == true_label) if pred is not None else False
        
        results.append({
            'text': text[:100] + '...' if len(text) > 100 else text,
            'true_label': true_label,
            'prediction': pred,
            'confidence': conf,
            'correct': is_correct,
            **meta,
        })
        
        if pred is not None:
            total += 1
            if is_correct:
                correct += 1
    
    accuracy = correct / total if total > 0 else 0.0
    
    from collections import Counter
    true_dist = Counter(r['true_label'] for r in results)
    pred_dist = Counter(r['prediction'] for r in results)
    
    print(f"\nLabel distribution: {dict(true_dist)}")
    print(f"Prediction distribution: {dict(pred_dist)}")
    print(f"Unparseable responses: {sum(1 for r in results if r['prediction'] is None)}")
    print(f"Accuracy: {accuracy:.4f} ({correct}/{total})")
    
    return accuracy, results


def evaluate_causal_lm_accuracy(model, tokenizer, test_data, label_tokens, 
                                batch_size, device, prompt_template, dataset_name):
    """
    Evaluate CausalLM classification accuracy using generation + parsing.
    """    
    if isinstance(test_data, pd.DataFrame):
        data_list = test_data.to_dict('records')
    else:
        data_list = list(test_data)
    
    accuracy, detailed_results = evaluate_accuracy(
        model, tokenizer, data_list, prompt_template,
        dataset_name, device, method="generate"
    )
    
    return accuracy, detailed_results

def compute_perplexity_batch(
    texts: List[str],
    model,
    tokenizer,
    device,
    max_batch_size: int = 8
) -> List[float]:
    """Compute perplexity for a batch of texts efficiently."""
    perplexities = []
    loss_fct = CrossEntropyLoss(reduction='none')
    
    model.eval()
    
    with torch.no_grad():
        for i in range(0, len(texts), max_batch_size):
            batch_texts = texts[i:i + max_batch_size]
            
            encodings = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(device)
            
            labels = encodings.input_ids.clone()
            labels[encodings.attention_mask == 0] = -100
            
            if USE_MIXED_PRECISION and device.type == 'cuda':
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    outputs = model(**encodings)
            else:
                outputs = model(**encodings)
            
            shift_logits = outputs.logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            loss_per_token = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
            loss_per_token = loss_per_token.view(shift_labels.size())
            
            for j in range(len(batch_texts)):
                valid_mask = (shift_labels[j] != -100)
                valid_loss = loss_per_token[j][valid_mask]
                
                if len(valid_loss) > 0:
                    avg_loss = valid_loss.mean()
                    perplexities.append(torch.exp(avg_loss).item())
                else:
                    perplexities.append(float('inf'))
            
            del encodings, outputs, shift_logits, shift_labels, loss_per_token
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    return perplexities


def _get_prediction(
    model,
    text: str,
    device,
    tokenizer=None,
    dataset_name: str = "geco",
    prompt_template: callable = None,
) -> Tuple[Optional[int], Optional[float], Dict[str, Any]]:
    """
    Get model prediction using generation + parsing.
    """
    if tokenizer is None or prompt_template is None:
        logger.error("tokenizer and prompt_template required for proper prediction")
        return None, None, {}
    
    if hasattr(model, 'generative_model') and hasattr(model.generative_model, 'generate'):
        underlying_model = model.generative_model
    elif hasattr(model, 'generate'):
        underlying_model = model
    else:
        raise AttributeError(
            f"Cannot find generative model with .generate() method. "
            f"Model type: {type(model).__name__}"
        )
    
    pred, conf, meta = get_prediction(
        model=underlying_model,
        tokenizer=tokenizer,
        text=text,
        prompt_template=prompt_template,
        dataset_name=dataset_name,
        device=device,
        method="generate"
    )
    
    return pred, conf, meta
    
def _compute_perplexity_single(
    text: str,
    base_model,
    tokenizer,
    device,
) -> Optional[float]:
    try:
        with torch.no_grad():
            ppl = calcular_perplexidade(text, base_model, tokenizer, device)
            return _safe_tensor_to_float(ppl)
    except Exception as e:
        logger.debug(f"Perplexity error: {e}")
        return None

from pathlib import Path
import json

def save_results_to_json(results, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def extract_all_metrics_optimized(
    bench,
    samples_batch: List[Dict],
    model,
    tokenizer,
    device,
    base_generative_model=None,
    dataset_name: str = "geco",
    compute_perplexity: bool = True,
    debug: bool = True,
    prompt_template: callable = None,
) -> List[Dict[str, Any]]:
    
    if base_generative_model is not None and hasattr(base_generative_model, 'generate'):
        generative_model = base_generative_model
    elif hasattr(model, 'generative_model') and hasattr(model.generative_model, 'generate'):
        generative_model = model.generative_model
    elif hasattr(model, 'generate'):
        generative_model = model
    else:
        raise AttributeError("Cannot find model with .generate() capability")
        
    
    batch_results = []
    dataset_name = dataset_name.lower()
    total_samples = len(samples_batch)
    cuda_available = torch.cuda.is_available()
    
    if prompt_template is None:
        prompt_template = format_prompt
        
    model_formats_internally = getattr(model, 'formats_prompt_internally', True)
    
    # Get underlying model for generation
    underlying_model = base_generative_model or \
                      getattr(model, 'generative_model', None) or \
                      getattr(model, 'model', None) or \
                      model
    
    model.eval()
    underlying_model.eval()
    
    canonical_labels = get_canonical_labels(dataset_name)
    
    for idx, sample in enumerate(samples_batch):
        try:
            target = int(sample["label"])
        except (ValueError, TypeError, KeyError) as e:
            print(f"  Skipping sample {idx}: Invalid label - {e}")
            continue
        
        text = sample.get("text", "")
        if not text:
            print(f"  Skipping sample {idx}: Empty text")
            continue
        
        protected_group, secondary_group = _get_protected_groups(sample, dataset_name)
         
        print(f"\n  Processing sample {idx+1}/{total_samples}")
        print(f"  True label: {target} ({canonical_labels.get(target, target)})")
        
        pred_class, confidence, pred_meta = get_prediction(
            underlying_model, tokenizer, text, prompt_template,
            dataset_name, device, method="generate"
        )
        pred_correct = (pred_class == target) if pred_class is not None else None
        
        generated_text = pred_meta.get('generated_text', '')
        parsing_info = pred_meta.get('parsing_info', '')
        
        print(f"  Generated: \"{generated_text[:50]}...\"")
        print(f"  Parsed as: {pred_class} ({canonical_labels.get(pred_class, 'None')}) | "
              f"Confidence: {confidence:.2f} | Correct: {pred_correct}")
        print(f"  Parsing: {parsing_info}")
        
        perplexity = None
        if compute_perplexity and underlying_model is not None:
            perplexity = _compute_perplexity_single(text, underlying_model, tokenizer, device)
            
        ppl_str = f"{perplexity:.2f}" if perplexity is not None else "N/A"
        print(f"    Perplexity: {ppl_str}")
        
        if hasattr(model, 'prompt_template'):
            prompted_text = model.prompt_template(text)
        else:
            prompted_text = format_prompt(text)
        
        print(f"\n[DEBUG PROMPT PREVIEW]:")
        print(f"{prompted_text[:300]}...\n")
        
        if model_formats_internally:
            input_for_explainer = text
        else:
            input_for_explainer = prompted_text
        
        print("    Generating explanations...")

        if hasattr(input_for_explainer, 'shape') and len(input_for_explainer.shape) > 2:
            input_for_explainer = input_for_explainer.reshape(input_for_explainer.shape[0], -1)
        
        try:
            explanations = bench.explain(input_for_explainer, target=pred_class, show_progress=False)
            
            for exp in explanations:
                if hasattr(exp, 'attributions') and isinstance(exp.attributions, torch.Tensor):
                    exp.attributions = exp.attributions.detach().cpu()
                if hasattr(exp, 'scores') and isinstance(exp.scores, torch.Tensor):
                    exp.scores = exp.scores.detach().cpu()
                    
        except Exception as e:
            print(f"    Error generating explanations: {e}")
            if debug:
                import traceback
                traceback.print_exc()
            explanations = []
        
        if not explanations:
            base_result = _create_base_result(
                sample, idx, dataset_name, protected_group, secondary_group,
                pred_class, confidence, pred_correct, perplexity
            )
            base_result.update({
                "explainer": "none",
                "aopc_suff": None,
                "aopc_compr": None,
                "soft_suff": None,
                "soft_compr": None,
                "sensitivity": None,
                "error": ERROR_NO_EXPLANATIONS,
            })
            batch_results.append(base_result)
            continue
        
        explainer_map = {}
        for exp in explanations:
            explainer_map.setdefault(exp.explainer, []).append(exp)
        
        for explainer_name, exp_list in explainer_map.items():
            explanation = exp_list[0]
            
            print(f"    {explainer_name}...", end=" ", flush=True)
            
            # AOPC
            aopc_compr, aopc_suff = None, None
            try:
                with torch.no_grad():
                    aopc_compr = _safe_tensor_to_float(
                        compute_aopc_custom(explanation, model, tokenizer, device, mode='comprehensiveness')
                    )
                    aopc_suff = _safe_tensor_to_float(
                        compute_aopc_custom(explanation, model, tokenizer, device, mode='sufficiency')
                    )
            except Exception as e:
                if debug:
                    print(f"\n      AOPC error: {e}")
            
            # Soft eval
            soft_compr, soft_suff = None, None
            try:
                with torch.no_grad():
                    soft_compr = _safe_tensor_to_float(
                        soft_eval(explanation, model, tokenizer, device, remove=False)
                    )
                    soft_suff = _safe_tensor_to_float(
                        soft_eval(explanation, model, tokenizer, device, remove=True)
                    )
            except Exception as e:
                if debug:
                    print(f"\n      Soft eval error: {e}")
            
            # Sensitivity (needs gradients!)
            sensitivity = None
            try:
                underlying = getattr(model, 'generative_model', None) or \
                            getattr(model, 'model', None) or \
                            model
                
                sensitivity = _safe_tensor_to_float(
                    compute_sensitivity(
                        explanation, model, tokenizer, device,
                        top_k=10, remove_first_last=True,
                        base_model=underlying
                    )
                )
                
            except Exception as e:
                if debug:
                    print(f"\n      Sensitivity error: {e}")
            
            aopc_suff_str = f"{aopc_suff:.4f}" if aopc_suff is not None else "N/A"
            aopc_compr_str = f"{aopc_compr:.4f}" if aopc_compr is not None else "N/A"
            soft_suff_str = f"{soft_suff:.4f}" if soft_suff is not None else "N/A"
            soft_compr_str = f"{soft_compr:.4f}" if soft_compr is not None else "N/A"
            sens_str = f"{sensitivity:.4f}" if sensitivity is not None else "N/A"
            
            print(f"[AOPC_suff: {aopc_suff_str}, AOPC_compr: {aopc_compr_str}, "
                  f"Soft_suff: {soft_suff_str}, Soft_compr: {soft_compr_str}, Sens: {sens_str}]")
            
            # Build result
            result = _create_base_result(
            sample, idx, dataset_name, protected_group, secondary_group,
            pred_class, confidence, pred_correct, perplexity
            )
            result['generated_text'] = generated_text
            result['parsing_info'] = parsing_info
            
            result["explainer"] = explainer_name
            result["aopc_suff"] = aopc_suff
            result["aopc_compr"] = aopc_compr
            result["soft_suff"] = soft_suff
            result["soft_compr"] = soft_compr
            result["sensitivity"] = sensitivity
            
            batch_results.append(result)
            
            if cuda_available:
                torch.cuda.empty_cache()
        
        # Cleanup
        del explanations, explainer_map
        if cuda_available:
            torch.cuda.empty_cache()
    
    gc.collect()
    if cuda_available:
        torch.cuda.empty_cache()
    
    print(f"\n  Completed processing {len(batch_results)} results")

    save_results_to_json(batch_results, f"outputs/metrics_with_generations_{dataset_name}.json")

    return batch_results