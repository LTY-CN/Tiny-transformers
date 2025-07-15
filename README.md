# Tiny Transformers 🤏

Minimal Transformer model implementations with full alignment to HuggingFace Transformers library.

## 🎯 Features

- **Minimal Design**: Complete Transformer models with minimal code
- **Full Alignment**: Consistent naming and structure with HuggingFace Transformers
- **Easy to Understand**: Clear code structure, perfect for learning and research
- **Comprehensive Testing**: Complete test suite ensuring implementation correctness

## 🏗️ Supported Models

We currently support **5 Transformer architectures** with full HuggingFace alignment:

- **GPT2** - Standard GPT2 with absolute positional encoding
- **LLaMA** - Modern architecture with RoPE and RMSNorm  
- **Qwen2** - Enhanced with sliding window attention and GQA
- **Qwen3** - Advanced with QK LayerNorm improvements
- **Qwen3 MoE** - Mixture of Experts with sparse routing and load balancing

📖 **For detailed model specifications, usage examples, and configuration options, see [Models Documentation](tiny_transformers/models/README.md)**

## 🚀 Quick Start

### Install Dependencies
```bash
pip install torch transformers
```

### Basic Usage Example (GPT2)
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

🔗 **For more examples with LLaMA, Qwen2, and Qwen3, see [Models Documentation](tiny_transformers/models/README.md)**

## 🧪 Running Tests

### Run All Tests
```bash
python -m test.run_all_tests
```

### Test Each Model Only (e.g. GPT2)
```bash
python -m test.models.test_gpt2
```

## 🔄 HuggingFace Alignment

### Naming Consistency
- All class names, method names, and parameter names are fully consistent with HuggingFace Transformers
- Can be used as a direct drop-in replacement without interface changes

### Configuration Compatibility
- Uses the same configuration parameter names and default values
- Supports direct loading from HuggingFace configuration files

### Weight Compatibility
- Model weight shapes and naming are consistent with HuggingFace
- Theoretically supports direct loading of pre-trained weights (with appropriate loading logic)

## 📈 Model Comparison

| Model | Position Encoding | Normalization | Activation Function | Weight Sharing | Attention | Special Features |
|-------|-------------------|---------------|---------------------|----------------|-----------|------------------|
| GPT2 | Absolute positional encoding | LayerNorm | GELU | wte ↔ lm_head | Standard multi-head attention | None |
| LLaMA | RoPE rotary positional encoding | RMSNorm | SiLU | No sharing | Multi-head attention + RoPE | None |
| Qwen2 | RoPE rotary positional encoding | RMSNorm | SiLU | No sharing | Multi-head attention + RoPE + GQA | Sliding window attention, Grouped Query Attention |
| Qwen3 | RoPE rotary positional encoding | RMSNorm | SiLU | No sharing | Multi-head attention + RoPE + QK LayerNorm | Sliding window attention, QK LayerNorm |
| Qwen3 MoE | RoPE rotary positional encoding | RMSNorm | SiLU | No sharing | Multi-head attention + RoPE + QK LayerNorm | Sliding window attention, QK LayerNorm, Mixture of Experts |

## 🎓 Educational Value

This project is particularly suitable for:
- **Learning Transformer Architecture**: Clear code structure for easy understanding
- **Studying Model Differences**: Direct comparison of different model implementations
- **Rapid Prototyping**: Minimal code for easy modification and experimentation
- **Algorithm Verification**: Complete test suite ensuring implementation correctness

## 📝 License

This project uses the same Apache 2.0 license as the original transformers library.

## 🤝 Contributing

Issues and Pull Requests are welcome to improve this project!

---

**Tiny Transformers** - Making Transformer architecture simple and understandable! 🚀