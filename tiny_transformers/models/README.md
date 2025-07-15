# Tiny Transformers Models 🤖

This directory contains minimal implementations of various Transformer models with full HuggingFace alignment.

## 📋 Model Overview

| Model | Status | Configuration | Key Features |
|-------|--------|---------------|--------------|
| GPT2 | ✅ | `GPT2Config` | Absolute positional encoding, LayerNorm, GELU, weight sharing |
| LLaMA | ✅ | `LlamaConfig` | RoPE, RMSNorm, SiLU, no weight sharing |
| Qwen2 | ✅ | `Qwen2Config` | RoPE, RMSNorm, SiLU, sliding window, GQA |
| Qwen3 | ✅ | `Qwen3Config` | RoPE, RMSNorm, SiLU, QK LayerNorm, sliding window |
| Qwen3 MoE | ✅ | `Qwen3MoeConfig` | RoPE, RMSNorm, SiLU, QK LayerNorm, sliding window, MoE |

## 🏗️ Model Details

### GPT2

**Architecture**: Standard GPT2 architecture with traditional Transformer design.

**Key Features**:
- Absolute positional encoding
- LayerNorm normalization
- GELU activation function
- Weight sharing between embedding and output layers

**Components**:
- `GPT2Config`: Configuration dataclass
- `GPT2Model`: Base model without language modeling head
- `GPT2LMHeadModel`: Complete model with language modeling head

**Usage Example**:
```python
from tiny_transformers.models.gpt2 import GPT2Config, GPT2LMHeadModel

# Create configuration
config = GPT2Config(
    vocab_size=50257,
    n_embd=768,
    n_layer=12,
    n_head=12
)

# Create model
model = GPT2LMHeadModel(config)

# Forward pass
import torch
input_ids = torch.randint(0, config.vocab_size, (2, 10))
logits = model(input_ids)
print(f"Output shape: {logits.shape}")  # [2, 10, 50257]
```

---

### LLaMA

**Architecture**: Modern LLaMA architecture with improvements over traditional Transformers.

**Key Features**:
- RoPE (Rotary Positional Encoding)
- RMSNorm normalization
- SiLU activation function
- No weight sharing between layers

**Components**:
- `LlamaConfig`: Configuration dataclass
- `LlamaModel`: Base model without language modeling head
- `LlamaForCausalLM`: Complete model with language modeling head

**Usage Example**:
```python
from tiny_transformers.models.llama import LlamaConfig, LlamaForCausalLM

# Create configuration
config = LlamaConfig(
    vocab_size=32000,
    hidden_size=4096,
    num_hidden_layers=32,
    num_attention_heads=32
)

# Create model
model = LlamaForCausalLM(config)

# Forward pass
import torch
input_ids = torch.randint(0, config.vocab_size, (2, 10))
logits = model(input_ids)
print(f"Output shape: {logits.shape}")  # [2, 10, 32000]
```

---

### Qwen2

**Architecture**: Qwen2 architecture based on LLaMA with enhanced attention mechanisms.

**Key Features**:
- RoPE (Rotary Positional Encoding)
- RMSNorm normalization
- SiLU activation function
- Sliding window attention
- Grouped Query Attention (GQA)
- No weight sharing between layers

**Components**:
- `Qwen2Config`: Configuration dataclass
- `Qwen2Model`: Base model without language modeling head
- `Qwen2ForCausalLM`: Complete model with language modeling head

**Usage Example**:
```python
from tiny_transformers.models.qwen2 import Qwen2Config, Qwen2ForCausalLM

# Create configuration
config = Qwen2Config(
    vocab_size=151936,
    hidden_size=4096,
    num_hidden_layers=32,
    num_attention_heads=32,
    num_key_value_heads=32,
    use_sliding_window=True,
    sliding_window=4096
)

# Create model
model = Qwen2ForCausalLM(config)

# Forward pass
import torch
input_ids = torch.randint(0, config.vocab_size, (2, 10))
logits = model(input_ids)
print(f"Output shape: {logits.shape}")  # [2, 10, 151936]
```

---

### Qwen3

**Architecture**: Advanced Qwen3 architecture with additional normalization improvements.

**Key Features**:
- RoPE (Rotary Positional Encoding)
- RMSNorm normalization
- SiLU activation function
- QK LayerNorm (Qwen3-specific feature)
- Sliding window attention
- No weight sharing between layers

**Components**:
- `Qwen3Config`: Configuration dataclass
- `Qwen3Model`: Base model without language modeling head
- `Qwen3ForCausalLM`: Complete model with language modeling head

**Usage Example**:
```python
from tiny_transformers.models.qwen3 import Qwen3Config, Qwen3ForCausalLM

# Create configuration
config = Qwen3Config(
    vocab_size=151936,
    hidden_size=4096,
    num_hidden_layers=32,
    num_attention_heads=32,
    use_sliding_window=True,
    sliding_window=4096
)

# Create model
model = Qwen3ForCausalLM(config)

# Forward pass
import torch
input_ids = torch.randint(0, config.vocab_size, (2, 10))
logits = model(input_ids)
print(f"Output shape: {logits.shape}")  # [2, 10, 151936]
```

---

### Qwen3 MoE

**Architecture**: Qwen3 Mixture of Experts architecture with sparse routing and multiple expert networks.

**Key Features**:
- RoPE (Rotary Positional Encoding)
- RMSNorm normalization
- SiLU activation function
- QK LayerNorm (Qwen3-specific feature)
- Sliding window attention
- **Mixture of Experts (MoE)** with sparse routing
- Router-based expert selection
- Auxiliary loss for load balancing
- No weight sharing between layers

**MoE-Specific Features**:
- Configurable number of experts (default: 128)
- Top-k expert selection per token (default: 8)
- Router auxiliary loss for balanced expert utilization
- Flexible MLP-only layers configuration
- Sparse activation for efficiency

**Components**:
- `Qwen3MoeConfig`: Configuration dataclass with MoE parameters
- `Qwen3MoeModel`: Base MoE model without language modeling head
- `Qwen3MoeForCausalLM`: Complete MoE model with language modeling head
- `Qwen3MoeRouter`: Expert routing mechanism
- `Qwen3MoeExpert`: Individual expert network
- `Qwen3MoeSparseMoeBlock`: Sparse MoE block with routing logic

**Usage Example**:
```python
from tiny_transformers.models.qwen3_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM

# Create configuration
config = Qwen3MoeConfig(
    vocab_size=151936,
    hidden_size=2048,
    num_hidden_layers=24,
    num_attention_heads=32,
    num_key_value_heads=4,
    # MoE specific parameters
    num_experts=128,
    num_experts_per_tok=8,
    moe_intermediate_size=768,
    router_aux_loss_coef=0.001,
    use_sliding_window=True,
    sliding_window=4096
)

# Create model
model = Qwen3MoeForCausalLM(config)

# Forward pass
import torch
input_ids = torch.randint(0, config.vocab_size, (2, 10))
logits = model(input_ids)
print(f"Output shape: {logits.shape}")  # [2, 10, 151936]

# Training with auxiliary loss
labels = torch.randint(0, config.vocab_size, (2, 10))
loss, logits = model(input_ids, labels=labels)
print(f"Total loss (includes aux loss): {loss.item():.4f}")
```

## 🧪 Testing Models

### Run Tests for Specific Models

```bash
# Test GPT2
python -m test.models.test_gpt2

# Test LLaMA
python -m test.models.test_llama

# Test Qwen2
python -m test.models.test_qwen2

# Test Qwen3
python -m test.models.test_qwen3

# Test Qwen3 MoE
python -m test.models.test_qwen3_moe
```

### Run All Model Tests
```bash
python -m test.run_all_tests
```

## 🔧 Configuration Details

Each model supports extensive configuration options. Here are some key parameters:

### Common Parameters
- `vocab_size`: Vocabulary size
- `hidden_size` / `n_embd`: Hidden dimension size
- `num_hidden_layers` / `n_layer`: Number of transformer layers
- `num_attention_heads` / `n_head`: Number of attention heads

### Model-Specific Parameters
- **Qwen2/Qwen3/Qwen3 MoE**: `num_key_value_heads` for grouped query attention
- **Qwen2/Qwen3/Qwen3 MoE**: `use_sliding_window`, `sliding_window` for sliding window attention
- **Qwen3 MoE**: `num_experts`, `num_experts_per_tok` for MoE configuration
- **Qwen3 MoE**: `moe_intermediate_size` for expert network size
- **Qwen3 MoE**: `router_aux_loss_coef` for auxiliary loss weighting
- **Qwen3 MoE**: `decoder_sparse_step` for MoE layer frequency
- **Qwen3 MoE**: `mlp_only_layers` for non-MoE layer specification
- **GPT2**: `n_positions` for maximum sequence length with absolute positioning

## 🎯 HuggingFace Alignment

All models maintain full compatibility with HuggingFace Transformers:
- **Naming**: All class names, method names, and parameters match HuggingFace conventions
- **Structure**: Model hierarchies and component organization follow HuggingFace patterns
- **Interface**: Can be used as drop-in replacements for corresponding HuggingFace models
- **Configuration**: Support loading from HuggingFace configuration files

## 🚀 Performance Considerations

- **Minimal Dependencies**: Only requires PyTorch and basic Python libraries
- **Clean Implementation**: Easy to understand and modify for research purposes
- **Memory Efficient**: Optimized implementations without unnecessary overhead
- **Testing Coverage**: Comprehensive test suites ensure correctness

---

**Next Steps**: Check the main [README](../../README.md) for project overview and contribution guidelines! 