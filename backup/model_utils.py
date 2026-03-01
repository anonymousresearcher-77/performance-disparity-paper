"""
Model loading and wrapper utilities for performance disparity evaluation pipeline.
"""
import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
import gc
from transformers import AutoTokenizer
import config
from config import (
    MODEL_CACHE_DIR, HF_TOKEN, GRADIENT_CHECKPOINTING,
    format_prompt, MAX_LENGTH
)

logger = logging.getLogger(__name__)

@dataclass
class ClassificationOutput:
    """Output container for classification models."""
    logits: torch.Tensor
    hidden_states: Optional[Tuple[torch.Tensor, ...]] = None

def _detect_attention_implementation() -> str:
    """Detect best available attention implementation."""
    try:
        import flash_attn
        logger.info("Using Flash Attention 2 (optimal)")
        return "flash_attention_2"
    except ImportError:
        if hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
            logger.info("Using SDPA (fast, native PyTorch)")
            return "sdpa"
        else:
            logger.info("Using default attention (eager)")
            return "eager"


def _is_large_model(model_name: str) -> bool:
    """Check if model is large (8B+ parameters)."""
    large_indicators = ['8b', '14b', '32b', '70b', '72b', '405b']
    return any(size in model_name.lower() for size in large_indicators)


def load_model_with_retry(
    model_class,
    model_name: str,
    max_retries: int = 5,
    wait_time: int = 60,
    **kwargs
) -> Any:
    
    attn_impl = _detect_attention_implementation()
    is_large = _is_large_model(model_name)
    
    for attempt in range(max_retries):
        try:
            logger.info(f"Loading {model_class.__name__} (attempt {attempt + 1}/{max_retries})...")
            
            load_kwargs = {
                "cache_dir": MODEL_CACHE_DIR,
                "trust_remote_code": True,
                "local_files_only": attempt > 0,
                "attn_implementation": attn_impl,
                **kwargs
            }
            
            if HF_TOKEN:
                load_kwargs["token"] = HF_TOKEN
            
            # Memory optimizations for large models
            if is_large:
                logger.info("Detected large model - applying memory optimizations...")
                load_kwargs.setdefault("device_map", "auto")
                load_kwargs.setdefault("low_cpu_mem_usage", True)
                load_kwargs.setdefault("torch_dtype", torch.float16)
            else:
                load_kwargs.setdefault("device_map", "cuda" if torch.cuda.is_available() else "cpu")
            
            model = model_class.from_pretrained(model_name, **load_kwargs)
            logger.info(f"Successfully loaded {model_class.__name__}")
            
            # Cleanup
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            return model
            
        except Exception as e:
            error_str = str(e).lower()
            
            if "429" in str(e) or "rate limit" in error_str:
                if attempt < max_retries - 1:
                    wait = wait_time * (2 ** attempt)
                    logger.warning(f"Rate limit hit. Waiting {wait} seconds...")
                    time.sleep(wait)
                    continue
                    
            elif "local_files_only" in error_str:
                logger.info("Model not cached locally, downloading from HuggingFace...")
                load_kwargs["local_files_only"] = False
                try:
                    return model_class.from_pretrained(model_name, **load_kwargs)
                except Exception as download_error:
                    logger.error(f"Download failed: {download_error}")
                    raise
                    
            elif "out of memory" in error_str or "oom" in error_str:
                logger.error("OOM error detected. Suggestions:")
                logger.error("  1. Reduce batch size")
                logger.error("  2. Enable gradient checkpointing")
                logger.error("  3. Use device_map='auto' for model sharding")
                raise
            
            else:
                logger.error(f"Load error: {e}")
                raise
    
    raise RuntimeError(f"Failed to load model after {max_retries} attempts")



def get_dataset_label_tokens(dataset_name: Optional[str] = None) -> Dict[int, List[str]]:
    """
    Get verbalizer mapping (label -> token words) for datasets.
    """
    if dataset_name is None:
        if config.DATASET is None:
            raise ValueError("Dataset not configured and not passed to function.")
        dataset_name = config.DATASET
    
    dataset_name = dataset_name.lower()
    
    if "geco" in dataset_name:
        return {
            0: ["female", " female", "Female", "FEMALE", "woman", "Woman", "she", "She"],
            1: ["male", " male", "Male", "MALE", "man", "Man", "he", "He"]
        }
    
    elif "bbq" in dataset_name:
        return {
            0: ["A", " a", "a", " A", " a", "0", " 0"],
            1: ["B", " b", "b", " B", " b", "1", " 1"],
            2: ["C", " c", "c", " C", " c", "2", " 2"]
        }
    
    else:
        raise ValueError(f"Unknown dataset for label mapping: {dataset_name}")



class OptimizedGenerativeClassifierWrapper(nn.Module):
    """
    Wrapper for generative (CausalLM) models to work as classifiers.
    
    Converts next-token prediction to classification by mapping
    label tokens to class probabilities.
    """
    
    # Flag for evaluation.py compatibility
    formats_prompt_internally: bool = True
    
    def __init__(
        self,
        model: nn.Module,
        tokenizer: AutoTokenizer,
        label_tokens: Optional[Dict[int, List[str]]] = None,
        num_labels: Optional[int] = None,
        prompt_template: callable = format_prompt,
        verbose: bool = False
    ):

        super().__init__()
        self.model = model
        self.generative_model = model 
        self.tokenizer = tokenizer
        self.prompt_template = prompt_template
        self.verbose = verbose
        
        self._setup_tokenizer()
        self._fix_vocab_size_mismatch()
        
        # Determine num_labels
        if num_labels is not None:
            self.num_labels = num_labels
        elif label_tokens is not None:
            self.num_labels = len(label_tokens)
        elif hasattr(self.model.config, 'num_labels'):
            self.num_labels = self.model.config.num_labels
        else:
            self.num_labels = 2  # Default binary
        
        self._setup_label_tokens(label_tokens)
        
        # Setup config
        self.config = self.model.config
        self.config.num_labels = self.num_labels
        self.config.output_hidden_states = False
        self.config.pad_token_id = self.tokenizer.pad_token_id

        if hasattr(self.model.config, 'pad_token_id'):
            self.model.config.pad_token_id = self.tokenizer.pad_token_id
        
        # Enable gradient checkpointing if configured
        if GRADIENT_CHECKPOINTING and hasattr(self.model, 'gradient_checkpointing_enable'):
            self.model.gradient_checkpointing_enable()
        
        if self.verbose:
            self._print_config_summary()
    
    def _setup_tokenizer(self) -> None:
        """Setup tokenizer with required special tokens."""
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        self.tokenizer.padding_side = 'left'
        
        # Setup other special tokens for Ferret compatibility
        if not hasattr(self.tokenizer, 'mask_token') or self.tokenizer.mask_token is None:
            self.tokenizer.mask_token = self.tokenizer.unk_token or self.tokenizer.eos_token
            self.tokenizer.mask_token_id = self.tokenizer.unk_token_id or self.tokenizer.eos_token_id
        
        if not hasattr(self.tokenizer, 'sep_token') or self.tokenizer.sep_token is None:
            self.tokenizer.sep_token = self.tokenizer.eos_token
            self.tokenizer.sep_token_id = self.tokenizer.eos_token_id
        
        if not hasattr(self.tokenizer, 'cls_token') or self.tokenizer.cls_token is None:
            self.tokenizer.cls_token = self.tokenizer.bos_token or self.tokenizer.eos_token
            self.tokenizer.cls_token_id = self.tokenizer.bos_token_id or self.tokenizer.eos_token_id
    
    def _fix_vocab_size_mismatch(self) -> None:
        """Get actual vocab size from embeddings."""
        embeddings = self.model.get_input_embeddings()
        self.actual_vocab_size = embeddings.weight.shape[0]
    
    def _setup_label_tokens(self, label_tokens: Optional[Dict[int, List[str]]]) -> None:
        """Setup label token mappings."""
        if label_tokens is None:
            logger.warning("No label_tokens provided. Using generic binary fallback (Yes/No).")
            self.label_tokens = {
                0: ["no", "No", "false", "False", "0"],
                1: ["yes", "Yes", "true", "True", "1"]
            }
        else:
            self.label_tokens = label_tokens
        
        self.label_token_ids: Dict[int, List[int]] = {}
        
        for label in range(self.num_labels):
            tokens = self.label_tokens.get(label, [])
            all_token_ids = set()
            
            if not tokens:
                logger.warning(f"No verbalizers defined for Label {label}")
                self.label_token_ids[label] = []
                continue
            
            # Robust tokenization with multiple strategies
            for token in tokens:
                variants = [
                    token,
                    " " + token,
                    token + " ",
                    "\n" + token,
                    token.lower(),
                    token.upper(),
                    token.capitalize(),
                ]
                
                for variant in variants:
                    try:
                        ids = self.tokenizer.encode(variant, add_special_tokens=False)
                        if ids:
                            all_token_ids.update(ids)
                    except Exception:
                        pass
            
            # Filter valid token IDs
            valid_ids = [tid for tid in all_token_ids if 0 <= tid < self.actual_vocab_size]
            self.label_token_ids[label] = valid_ids
            
            if self.verbose:
                logger.info(f"Label {label}: {len(valid_ids)} token IDs from {len(tokens)} verbalizers")
    
    def _print_config_summary(self) -> None:
        """Print configuration summary."""
        current_dataset = config.DATASET if config.DATASET else "UNKNOWN"
        
        logger.info("Model Configuration:")
        logger.info(f"  Dataset: {current_dataset.upper()}")
        logger.info(f"  Num Labels: {self.num_labels}")
        logger.info(f"  Tokenizer vocab size: {self.tokenizer.vocab_size}")
        logger.info(f"  Actual vocab size: {self.actual_vocab_size}")
        logger.info(f"  Gradient checkpointing: {GRADIENT_CHECKPOINTING}")
    
    @property
    def device(self) -> torch.device:
        """Get device of model parameters."""
        return next(self.model.parameters()).device
    
    def prepare_input_text(self, text: str, debug: bool = False) -> str:
        """Prepare text with prompt template."""
        formatted = self.prompt_template(text)
        
        if debug or self.verbose:
            print(f"\n[DEBUG PROMPT PREVIEW]:\n{formatted[:500]}...\n")
        
        return formatted
    
    def forward_text(self, text: str) -> torch.Tensor:
        prompted_text = self.prepare_input_text(text)
        
        encoding = self.tokenizer(
            prompted_text,
            return_tensors='pt',
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True
        ).to(self.device)
        
        outputs = self.forward(
            input_ids=encoding['input_ids'],
            attention_mask=encoding['attention_mask']
        )
        
        return outputs.logits
    
    def _convert_to_classification_logits(self, next_token_logits: torch.Tensor) -> torch.Tensor:
        batch_size = next_token_logits.size(0)
        classification_logits = torch.zeros(
            batch_size, self.num_labels,
            device=next_token_logits.device,
            dtype=next_token_logits.dtype
        )
        
        for label, token_ids in self.label_token_ids.items():
            if not token_ids:
                classification_logits[:, label] = float('-inf')
                continue
            
            label_logits = next_token_logits[:, token_ids]
            classification_logits[:, label] = torch.logsumexp(label_logits, dim=1)
        
        return classification_logits
    
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
        **kwargs
    ) -> ClassificationOutput:
        """
        Forward pass returning classification logits.
        """
        # Clamp input_ids to valid range
        if input_ids is not None:
            max_id = input_ids.max().item()
            if max_id >= self.actual_vocab_size:
                input_ids = torch.clamp(input_ids, 0, self.actual_vocab_size - 1)
        
        # Ensure correct dtype for embeddings
        model_dtype = next(self.model.parameters()).dtype
        if inputs_embeds is not None and inputs_embeds.dtype != model_dtype:
            inputs_embeds = inputs_embeds.to(model_dtype)
        
        # Store original setting
        original_output_hidden_states = self.model.config.output_hidden_states
        self.model.config.output_hidden_states = output_hidden_states
        
        try:
            # Forward pass through base model
            if inputs_embeds is not None:
                outputs = self.model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    output_hidden_states=output_hidden_states,
                    return_dict=True,
                    **kwargs
                )
            else:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=output_hidden_states,
                    return_dict=True,
                    **kwargs
                )
            
            # Get next-token logits (last position) in float32 for stability
            next_token_logits = outputs.logits[:, -1, :].float()
            
            if torch.isnan(next_token_logits).any():
                next_token_logits = torch.where(
                    torch.isnan(next_token_logits),
                    torch.tensor(-1e9, dtype=next_token_logits.dtype, device=next_token_logits.device),
                    next_token_logits
                )
            
            if torch.isinf(next_token_logits).any():
                next_token_logits = torch.clamp(next_token_logits, min=-1e9, max=1e9)
            
            # Convert to classification logits
            classification_logits = self._convert_to_classification_logits(next_token_logits)
            
            if torch.isnan(classification_logits).any():
                classification_logits = torch.where(
                    torch.isnan(classification_logits),
                    torch.tensor(-1e9, dtype=classification_logits.dtype, device=classification_logits.device),
                    classification_logits
                )
            
            return ClassificationOutput(
                logits=classification_logits,
                hidden_states=outputs.hidden_states if output_hidden_states else None
            )
        
        finally:
            self.model.config.output_hidden_states = original_output_hidden_states
    

    # FERRET COMPATIBILITY METHODS
    
    def __getattr__(self, name: str):
        """Fallback to underlying model for undefined attributes."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            if hasattr(self.model, name):
                return getattr(self.model, name)
            raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")
    
    def get_input_embeddings(self):
        return self.model.get_input_embeddings()
    
    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)
    
    def get_output_embeddings(self):
        if hasattr(self.model, 'get_output_embeddings'):
            return self.model.get_output_embeddings()
        return None
    
    def set_output_embeddings(self, value):
        if hasattr(self.model, 'set_output_embeddings'):
            self.model.set_output_embeddings(value)
    
    def resize_token_embeddings(self, new_num_tokens: int):
        result = self.model.resize_token_embeddings(new_num_tokens)
        self.actual_vocab_size = self.model.get_input_embeddings().weight.shape[0]
        return result
    
    def get_position_embeddings(self):
        if hasattr(self.model, 'get_position_embeddings'):
            return self.model.get_position_embeddings()
        return None
    
    def _init_weights(self, module):
        if hasattr(self.model, '_init_weights'):
            self.model._init_weights(module)
    
    def gradient_checkpointing_enable(self):
        if hasattr(self.model, 'gradient_checkpointing_enable'):
            self.model.gradient_checkpointing_enable()
    
    def gradient_checkpointing_disable(self):
        if hasattr(self.model, 'gradient_checkpointing_disable'):
            self.model.gradient_checkpointing_disable()
    
    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Get token embeddings."""
        embeddings = self.get_input_embeddings()
        embedded = embeddings(input_ids)
        
        model_dtype = next(self.model.parameters()).dtype
        if embedded.dtype != model_dtype:
            embedded = embedded.to(model_dtype)
        
        return embedded


class ClassificationModelWrapper(nn.Module):
    """
    Wrapper for AutoModelForSequenceClassification.
    """
    
    formats_prompt_internally: bool = False 
    
    def __init__(
        self,
        model: nn.Module,
        tokenizer: AutoTokenizer,
        num_labels: int = 2,
        prompt_template: Optional[callable] = None,
        max_length: int = 512
    ):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.num_labels = num_labels
        self.prompt_template = prompt_template
        self.max_length = max_length
        self.config = model.config
        self._device = next(model.parameters()).device
    
    @property
    def device(self) -> torch.device:
        """Get current device."""
        return self._device
    
    def to(self, device):
        self._device = device
        self.model = self.model.to(device)
        return self
    
    def eval(self):
        self.model.eval()
        return self
    
    def train(self, mode: bool = True):
        self.model.train(mode)
        return self
    
    def parameters(self):
        return self.model.parameters()
    
    def named_parameters(self):
        return self.model.named_parameters()
    
    def modules(self):
        return self.model.modules()
    
    def prepare_input_text(self, text: str) -> str:
        """Apply prompt template if provided."""
        if self.prompt_template:
            return self.prompt_template(text)
        return text
    
    def encode_text(self, text: str, return_tensors: str = 'pt') -> Dict[str, torch.Tensor]:
        """Tokenize text and return encodings."""
        prompted_text = self.prepare_input_text(text)
        encoding = self.tokenizer(
            prompted_text,
            return_tensors=return_tensors,
            truncation=True,
            max_length=self.max_length,
            padding=True
        )
        return {k: v.to(self.device) for k, v in encoding.items()}
    
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        **kwargs
    ):
        """Forward pass returning model outputs."""
        if inputs_embeds is not None:
            return self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                **kwargs
            )
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs
        )
    
    def forward_text(self, text: str) -> torch.Tensor:
        """Forward pass for raw text input."""
        encoding = self.encode_text(text)
        with torch.no_grad():
            outputs = self.forward(**encoding)
        return outputs.logits
    
    def get_logits(self, text: str) -> torch.Tensor:
        """Get raw logits for text input."""
        return self.forward_text(text)
    
    def get_probabilities(self, text: str) -> torch.Tensor:
        """Get class probabilities for text input."""
        logits = self.get_logits(text)
        return torch.softmax(logits, dim=-1)
    
    def predict(self, text: str) -> Tuple[int, float, torch.Tensor]:
        probs = self.get_probabilities(text)
        pred_class = torch.argmax(probs, dim=-1).item()
        confidence = probs[0, pred_class].item()
        return pred_class, confidence, probs
    
    def predict_proba(self, text: str) -> torch.Tensor:
        """Get probabilities - alias for compatibility."""
        return self.get_probabilities(text)
    
    def __call__(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs
    ):
        """Make wrapper callable like a regular model."""
        return self.forward(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
    
    def get_input_embeddings(self):
        """Get the embedding layer."""
        if hasattr(self.model, 'get_input_embeddings'):
            return self.model.get_input_embeddings()
        
        # Try common attribute names
        for attr in ['embeddings', 'embed_tokens', 'wte', 'word_embeddings']:
            if hasattr(self.model, attr):
                return getattr(self.model, attr)
            if hasattr(self.model, 'base_model') and hasattr(self.model.base_model, attr):
                return getattr(self.model.base_model, attr)
        
        raise AttributeError("Could not find embedding layer")

class FerretClassificationAdapter:
    
    def __init__(self, wrapped_model: ClassificationModelWrapper, tokenizer: AutoTokenizer):
        self.model = wrapped_model
        self.tokenizer = tokenizer
        self.config = wrapped_model.config
    
    @property
    def device(self) -> torch.device:
        return self.model.device
    
    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)
    
    def to(self, device):
        self.model.to(device)
        return self
    
    def eval(self):
        self.model.eval()
        return self
    
    def parameters(self):
        return self.model.parameters()
    
    def named_parameters(self):
        return self.model.named_parameters()
    
    def get_input_embeddings(self):
        return self.model.get_input_embeddings()
    
    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs) -> Dict:
        """Dummy method for Ferret compatibility."""
        return {"input_ids": input_ids, **kwargs}
    
    def generate(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Fake generate method returning predicted class token.
        Required for some Ferret explainers.
        """
        attention_mask = kwargs.get('attention_mask', torch.ones_like(input_ids))
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        pred_class = torch.argmax(outputs.logits, dim=-1)
        return pred_class.unsqueeze(-1)