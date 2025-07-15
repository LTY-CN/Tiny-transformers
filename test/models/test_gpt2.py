import torch
import numpy as np
from transformers import GPT2Model, GPT2LMHeadModel, GPT2Config as HFConfig
from tiny_transformers.models.gpt2 import GPT2Model as TinyGPT2Model, GPT2LMHeadModel as TinyGPT2LMHeadModel, GPT2Config as TinyConfig


def test_config_alignment():
    """Test configuration alignment"""
    print("🔧 Testing GPT2 configuration alignment...")
    
    # HuggingFace GPT2 default configuration
    hf_config = HFConfig()
    
    # Our GPT2 default configuration
    tiny_config = TinyConfig()
    
    # Check key configuration parameters (only check attributes that exist in HF)
    config_mappings = [
        ('vocab_size', 'vocab_size'),
        ('n_positions', 'n_positions'),
        ('n_embd', 'n_embd'),
        ('n_layer', 'n_layer'),
        ('n_head', 'n_head'),
        ('activation_function', 'activation_function'),
        ('layer_norm_epsilon', 'layer_norm_epsilon'),
    ]
    
    print("Configuration comparison:")
    for hf_attr, tiny_attr in config_mappings:
        if hasattr(hf_config, hf_attr):
            hf_val = getattr(hf_config, hf_attr)
            tiny_val = getattr(tiny_config, tiny_attr)
            status = "✅" if hf_val == tiny_val else "❌"
            print(f"  {hf_attr}: HF={hf_val}, Tiny={tiny_val} {status}")
        else:
            print(f"  {hf_attr}: Only exists in Tiny ⚠️")
    
    print("✅ Configuration alignment test completed")


def test_model_structure():
    """Test model structure alignment"""
    print("\n🏗️  Testing GPT2 model structure alignment...")
    
    config = TinyConfig(
        vocab_size=50257,
        n_positions=512,
        n_ctx=512,
        n_embd=256,
        n_layer=2,
        n_head=8,
        n_inner=1024
    )
    
    # Create our model
    tiny_model = TinyGPT2LMHeadModel(config)
    
    # Calculate parameter count
    tiny_params = sum(p.numel() for p in tiny_model.parameters())
    
    print(f"Tiny-GPT2 parameter count: {tiny_params:,}")
    
    # Check model components
    components = [
        'transformer.wte',
        'transformer.wpe', 
        'transformer.h.0.ln_1',
        'transformer.h.0.attn.c_attn',
        'transformer.h.0.attn.c_proj',
        'transformer.h.0.ln_2',
        'transformer.h.0.mlp.c_fc',
        'transformer.h.0.mlp.c_proj',
        'transformer.ln_f',
        'lm_head'
    ]
    
    print("\nModel component check:")
    for comp in components:
        try:
            # Use eval to get nested attributes
            param = tiny_model
            for attr in comp.split('.'):
                param = getattr(param, attr)
            print(f"  {comp}: ✅")
        except AttributeError:
            print(f"  {comp}: ❌ Missing")
    
    print("✅ Model structure test completed")


def test_forward_pass():
    """Test forward pass"""
    print("\n⚡ Testing GPT2 forward pass...")
    
    config = TinyConfig(
        vocab_size=50257,
        n_embd=256,
        n_layer=2,
        n_head=8,
        n_ctx=128
    )
    
    model = TinyGPT2LMHeadModel(config)
    model.eval()
    
    # Test input
    batch_size = 2
    seq_len = 10
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    print(f"Input shape: {input_ids.shape}")
    
    # Inference mode
    with torch.no_grad():
        logits = model(input_ids)
        print(f"Output logits shape: {logits.shape}")
        print(f"Output range: [{logits.min().item():.2f}, {logits.max().item():.2f}]")
    
    # Training mode  
    labels = input_ids.clone()
    loss, logits_train = model(input_ids, labels=labels)
    print(f"Training loss: {loss.item():.4f}")
    print(f"Training logits shape: {logits_train.shape}")
    
    # Verify weight sharing
    wte_id = id(model.transformer.wte.weight)
    lm_head_id = id(model.lm_head.weight)
    print(f"Weight sharing: {wte_id == lm_head_id} ✅" if wte_id == lm_head_id else "Weight sharing: False ❌")
    
    print("✅ Forward pass test completed")


def test_output_consistency():
    """Test output consistency (reproducibility test)"""
    print("\n🎯 Testing GPT2 output consistency...")
    
    config = TinyConfig(
        vocab_size=50257,
        n_embd=128,
        n_layer=2,
        n_head=4,
        n_ctx=64
    )
    
    model = TinyGPT2LMHeadModel(config)
    model.eval()
    
    # Fixed input
    input_ids = torch.tensor([[1, 2, 3, 4, 5]])
    
    # Multiple forward passes
    outputs = []
    with torch.no_grad():
        for i in range(3):
            torch.manual_seed(42)  # Fix random seed
            output = model(input_ids)
            outputs.append(output)
    
    # Check consistency
    output1, output2, output3 = outputs
    consistency1 = torch.allclose(output1, output2, atol=1e-6)
    consistency2 = torch.allclose(output2, output3, atol=1e-6)
    
    print(f"Output consistency (run1 vs run2): {consistency1} {'✅' if consistency1 else '❌'}")
    print(f"Output consistency (run2 vs run3): {consistency2} {'✅' if consistency2 else '❌'}")
    
    if consistency1 and consistency2:
        print("✅ Output consistency test passed")
    else:
        print("❌ Output consistency test failed")


def test_parameter_initialization():
    """Test parameter initialization"""
    print("\n🎲 Testing GPT2 parameter initialization...")
    
    config = TinyConfig(n_embd=256, n_layer=2, n_head=8)
    model = TinyGPT2LMHeadModel(config)
    
    # Check parameter ranges
    param_stats = {}
    for name, param in model.named_parameters():
        param_stats[name] = {
            'mean': param.data.mean().item(),
            'std': param.data.std().item(),
            'min': param.data.min().item(),
            'max': param.data.max().item()
        }
    
    print("Key parameter statistics (first 5):")
    for i, (name, stats) in enumerate(list(param_stats.items())[:5]):
        print(f"  {name}:")
        print(f"    mean: {stats['mean']:.6f}, std: {stats['std']:.6f}")
        print(f"    range: [{stats['min']:.6f}, {stats['max']:.6f}]")
        if i < 4:  # Don't add newline after the last one
            print()
    
    print("✅ Parameter initialization test completed")


def run_all_tests():
    """Run all tests"""
    print("🚀 Starting GPT2 alignment tests...\n")
    
    test_config_alignment()
    test_model_structure()
    test_forward_pass()
    test_output_consistency()
    test_parameter_initialization()
    
    print("\n🎉 All GPT2 tests completed!")


if __name__ == "__main__":
    run_all_tests() 