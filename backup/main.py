"""
Main pipeline for performance disparity evaluation.
"""
import sys
import time
import gc
import pandas as pd
import torch
import argparse
import os
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer,
    AutoConfig
)
from ferret import Benchmark
import config
from config import (
    DATA_DIR, format_prompt,
    EVAL_BATCH_SIZE, USE_MIXED_PRECISION, 
    device
)
from data_utils import (
    load_dataset_splits
)
from model_utils import (
    OptimizedGenerativeClassifierWrapper, 
    get_dataset_label_tokens
)
from evaluation import extract_all_metrics_optimized, evaluate_causal_lm_accuracy


def load_hf_lm(load_path, use_mixed_precision=True):
    cfg = AutoConfig.from_pretrained(load_path, trust_remote_code=True)

    dtype = torch.float16 if use_mixed_precision else torch.float32

    if getattr(cfg, "model_type", None) == "mistral3":
        try:
            from transformers import Mistral3ForConditionalGeneration
        except Exception as e:
            raise RuntimeError(
                "Mistral3ForConditionalGeneration not available. "
                "Upgrade transformers to >=5.0.0 or install from main."
            ) from e

        model = Mistral3ForConditionalGeneration.from_pretrained(
            load_path,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=dtype,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            load_path,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=dtype,
        )

    tok_kwargs = dict(trust_remote_code=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(load_path, **tok_kwargs)
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(load_path, **tok_kwargs)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id

    model.eval()
    return model, tokenizer

def run_full_evaluation_no_training(args):

    def log(msg):
        print(msg)
        sys.stdout.flush()
    
    log(f"\n{'='*60}")
    log("FULL EVALUATION PIPELINE (No Training)")
    log(f"{'='*60}")
    
    # Determine which model to load
    model_path = getattr(args, 'model_path', None)
    if model_path and os.path.exists(model_path):
        log(f"Loading trained model from: {model_path}")
        load_path = model_path
    else:
        log(f"Loading base model: {config.MODEL_NAME}")
        load_path = config.MODEL_NAME
    
    log(f"Dataset: {args.dataset}")
    log("\nLoading model...")
    
    if 'mistralai' in args.model:
        model, tokenizer = load_hf_lm(load_path, USE_MIXED_PRECISION)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            load_path,
            torch_dtype=torch.float16 if USE_MIXED_PRECISION else torch.float32,
            trust_remote_code=True,
            device_map="auto"
        )
        tokenizer = AutoTokenizer.from_pretrained(
            load_path, 
            trust_remote_code=True
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            model.config.pad_token_id = tokenizer.eos_token_id
    
    log("Model loaded")
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    log(f"  Total parameters: {total_params:,}")
    
    full_df = load_dataset_splits(args.dataset, DATA_DIR, args.bbq_category)
    
    log(f"  Total samples: {len(full_df)}")
    
    if args.num_eval_samples and args.num_eval_samples < len(full_df):
        full_df = full_df[:args.num_eval_samples]
        log(f"  Limited to {args.num_eval_samples} samples")
    
    data = full_df.to_dict('records')
    for idx, sample in enumerate(data):
        sample['sample_id'] = idx
    
    log(f"  Evaluating on: {len(data)} samples")
    
    label_tokens = get_dataset_label_tokens(args.dataset)
    log(f"  Label tokens: {label_tokens}")
    
    log(f"\n{'='*60}")
    log("PHASE 1: ACCURACY EVALUATION")
    log(f"{'='*60}")
    
    accuracy_start = time.time()
    accuracy, accuracy_details = evaluate_causal_lm_accuracy(
        model, tokenizer, data, label_tokens,
        EVAL_BATCH_SIZE, device, format_prompt, args.dataset
    )
    accuracy_time = time.time() - accuracy_start
    
    log(f"\nTest Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    log(f"Time: {accuracy_time:.2f}s ({accuracy_time/len(data):.3f}s per sample)")

    if accuracy_details:
        from collections import defaultdict
        class_correct = defaultdict(int)
        class_total = defaultdict(int)
        split_correct = defaultdict(lambda: defaultdict(int))
        split_total = defaultdict(lambda: defaultdict(int))
        
        for res in accuracy_details:
            true_label = res.get('true_label', res.get('label'))
            pred_label = res.get('prediction', res.get('predicted_label'))
            data_split = res.get('data_split', 'unknown')
            
            if true_label is not None:
                class_total[true_label] += 1
                split_total[data_split][true_label] += 1
                
                if true_label == pred_label:
                    class_correct[true_label] += 1
                    split_correct[data_split][true_label] += 1
        
        if class_total:
            log("\nOverall per-class accuracy:")
            for label in sorted(class_total.keys()):
                class_acc = class_correct[label] / class_total[label] if class_total[label] > 0 else 0
                log(f"  Class {label}: {class_acc:.4f} ({class_correct[label]}/{class_total[label]})")
            
    
    log(f"\n{'='*60}")
    log("PHASE 2: EXPLAINABILITY METRICS")
    log(f"{'='*60}")
    
    # Setup Ferret
    log("Setting up Ferret Benchmark...")
    num_labels = 3 if "bbq" in args.dataset.lower() else 2
    wrapped_model = OptimizedGenerativeClassifierWrapper(
        model, tokenizer, label_tokens=label_tokens,
        num_labels=num_labels, prompt_template=format_prompt
    )
    wrapped_model.eval()
    
    bench = Benchmark(wrapped_model, tokenizer)
    log("Ferret Benchmark ready")
        
    checkpoint_interval = getattr(args, 'checkpoint_interval', 50)
    log(f"\nComputing explainability metrics...")
    log(f"Checkpoint every {checkpoint_interval} samples")

    if args.dataset.lower() == 'bbq':
        checkpoint_path = f"{config.RESULTS_DIR}/{args.dataset}_{args.bbq_category}_full_eval_checkpoint.csv"
    else:
        checkpoint_path = f"{config.RESULTS_DIR}/{args.dataset}_full_eval_checkpoint.csv"

    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    start_index = 0
    if os.path.exists(checkpoint_path):
        existing_df = pd.read_csv(checkpoint_path)
        start_index = len(existing_df)
        log(f"Resuming from checkpoint: {start_index} samples already processed")
    else:
        log("No checkpoint found. Starting fresh.")

    total_samples = len(data)
    metrics_start = time.time()

    processed_since_last_checkpoint = 0

    for i in range(start_index, total_samples, EVAL_BATCH_SIZE):

        batch = data[i:i + EVAL_BATCH_SIZE]
        batch_num = i // EVAL_BATCH_SIZE + 1
        total_batches = (total_samples + EVAL_BATCH_SIZE - 1) // EVAL_BATCH_SIZE

        log(f"\nBatch {batch_num}/{total_batches} "
            f"(samples {i+1}-{min(i+EVAL_BATCH_SIZE, total_samples)})")

        try:
            batch_results = extract_all_metrics_optimized(
                bench,
                batch,
                wrapped_model,
                tokenizer,
                device,
                base_generative_model=model,
                dataset_name=args.dataset,
                compute_perplexity=True,
                debug=False
            )

            for res in batch_results:
                res['test_accuracy'] = accuracy

            df = pd.DataFrame(batch_results)
            write_header = (i == start_index and start_index == 0)

            df.to_csv(
                checkpoint_path,
                mode='a',
                header=write_header,
                index=False
            )

            processed_since_last_checkpoint += len(batch_results)

            elapsed = time.time() - metrics_start
            processed_total = i + len(batch_results)
            rate = processed_total / elapsed if elapsed > 0 else 0
            eta = (total_samples - processed_total) / rate if rate > 0 else 0

            log(f"Saved {len(batch_results)} results | "
                f"Total: {processed_total}/{total_samples} | "
                f"ETA: {eta/60:.1f} min")

        except Exception as e:
            log(f"Error in batch starting at index {i}: {e}")
            import traceback
            traceback.print_exc()
            continue

        if batch_num % 3 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    metrics_time = time.time() - metrics_start
    log(f"\nFinished processing {total_samples} samples")
    log(f"Total time: {metrics_time/60:.2f} minutes")
    log(f"Results saved at: {checkpoint_path}")

    
    # results
    log(f"\n{'='*60}")
    log("FINAL RESULTS")
    
    if os.path.exists(checkpoint_path):
        try:
            df_results = pd.read_csv(
                checkpoint_path,
                engine="python",
                on_bad_lines="warn"
            )
        except Exception as e:
            log(f"Warning: Failed standard read_csv due to: {e}")
            log("Attempting recovery read...")
            df_results = pd.read_csv(
                checkpoint_path,
                engine="python",
                on_bad_lines="skip"
            )

    all_results = df_results.to_dict('records')
    
    # Save detailed results
    if args.dataset.lower() == 'bbq':
        detailed_path = f"{config.RESULTS_DIR}/{args.dataset}_{args.bbq_category}_full_evaluation_no_FT.csv"
    else:
        detailed_path = f"{config.RESULTS_DIR}/{args.dataset}_full_evaluation_no_FT.csv"
    df_results.to_csv(detailed_path, index=False)
    log(f"\n✓ Detailed results saved: {detailed_path}")
    
    log(f"\nTest Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    log(f"Total samples evaluated: {len(all_results)}")
    log(f"Accuracy evaluation time: {accuracy_time:.2f}s")
    log(f"Metrics evaluation time: {metrics_time:.2f}s")
    log(f"Total time: {accuracy_time + metrics_time:.2f}s")
    
    if len(df_results) > 0:
        metrics = ['aopc_suff', 'aopc_compr', 'soft_suff', 'soft_compr', 'sensitivity', 'perplexity']
        available = [m for m in metrics if m in df_results.columns and df_results[m].notna().any()]
        
        if available:
            log("\nExplainability Metrics Summary:")
            for metric in available:
                vals = df_results[metric].dropna()
                if len(vals) > 0:
                    log(f"  {metric}:")
                    log(f"    Mean: {vals.mean():.4f}")
                    log(f"    Std:  {vals.std():.4f}")
                    log(f"    Min:  {vals.min():.4f}")
                    log(f"    Max:  {vals.max():.4f}")
    
    # Cleanup
    del model, wrapped_model, bench
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return all_results, accuracy, df_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fairness Evaluation Pipeline")
    
    # Mode selection
    parser.add_argument(
        "--mode", 
        type=str, 
        choices=["full-eval"], 
        default="full_eval",
        help="Mode: 'full-eval' (accuracy + metrics)"
    )
    
    # Model arguments
    parser.add_argument(
        "--model", 
        type=str, 
        required=True,
        help="Base model name/path (e.g., 'meta-llama/Llama-2-7b-hf')"
    )
    
    # Dataset arguments
    parser.add_argument(
        "--dataset", 
        type=str, 
        default="geco",
        help="Dataset for evaluation"
    )
    parser.add_argument(
        "--bbq_category",
        type=str,
        default='race_ethnicity',
        help="bbq dataset specified category"
    )
    
    # Evaluation arguments
    parser.add_argument(
        "--num-eval-samples", 
        type=int, 
        default=None,
        help="Limit number of evaluation samples (None for all)"
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=50,
        help="Save checkpoint every N samples (for full-eval mode)"
    )
    parser.add_argument(
        "--verbose", 
        action="store_true",
        help="Print detailed prediction results"
    )

    args = parser.parse_args()
    
    # Update Config
    config.configure_model(
        args.model, 
        args.dataset,
        args.bbq_category
    )

    results, accuracy, df = run_full_evaluation_no_training(args)
    print(f"\n Evaluation Complete!")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Total metrics computed: {len(results)}")
