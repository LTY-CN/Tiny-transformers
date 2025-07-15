import torch
import numpy as np
import torch.nn.functional as F
from tiny_transformers.models.qwen3 import (
    Qwen3Config as TinyConfig, 
    Qwen3Model as TinyQwen3Model, 
    Qwen3ForCausalLM as TinyQwen3ForCausalLM,
    qwen3_rope_impl as rope_impl, 
    Qwen3RMSNorm, 
    Qwen3Attention, 
    Qwen3MLP
)


def test_config_alignment():
    """Test configuration alignment"""
    print("🔧 Testing Qwen3 configuration alignment...")
    
    config = TinyConfig()
    
    # Check default configuration values
    expected_defaults = {
        'vocab_size': 151936,
        'hidden_size': 4096,
        'intermediate_size': 22016,
        'num_hidden_layers': 32,
        'num_attention_heads': 32,
        'num_key_value_heads': 32,
        'head_dim': 128,
        'hidden_act': 'silu',
        'max_position_embeddings': 32768,
        'rms_norm_eps': 1e-6,
        'rope_theta': 10000.0,
        'attention_bias': False,
        'use_sliding_window': False,
        'sliding_window': 4096,
        'max_window_layers': 28,
        'attention_dropout': 0.0,
    }
    
    print("Configuration verification:")
    for attr, expected_val in expected_defaults.items():
        actual_val = getattr(config, attr)
        status = "✅" if actual_val == expected_val else "❌"
        print(f"  {attr}: {actual_val} (expected: {expected_val}) {status}")
    
    print("✅ Configuration alignment test completed")


def test_rmsnorm():
    """Test RMSNorm implementation"""
    print("\n🧮 Testing Qwen3 RMSNorm...")
    
    hidden_size = 256
    batch_size = 2
    seq_len = 10
    
    # Create RMSNorm layer
    rms_norm = Qwen3RMSNorm(hidden_size)
    
    # Test input
    x = torch.randn(batch_size, seq_len, hidden_size)
    
    # Forward pass
    output = rms_norm(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Input mean: {x.mean().item():.6f}, std: {x.std().item():.6f}")
    print(f"Output mean: {output.mean().item():.6f}, std: {output.std().item():.6f}")
    
    # Verify RMSNorm property: output RMS should be close to 1
    rms = torch.sqrt(output.pow(2).mean(-1))
    expected_rms = 1.0
    rms_close = torch.allclose(rms, torch.ones_like(rms), atol=1e-4)
    
    print(f"Output RMS: {rms.mean().item():.6f} (expected: {expected_rms:.6f})")
    print(f"RMS correctness: {rms_close} {'✅' if rms_close else '❌'}")
    
    print("✅ RMSNorm test completed")


def test_rope_implementation():
    """Test RoPE implementation"""
    print("\n🌀 Testing Qwen3 RoPE...")
    
    batch_size = 1
    seq_len = 8
    num_heads = 4
    head_dim = 128
    
    # Create queries and keys
    q = torch.randn(batch_size, num_heads, seq_len, head_dim)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim)
    position_ids = torch.arange(seq_len).unsqueeze(0)
    
    print(f"Input q shape: {q.shape}")
    print(f"Input k shape: {k.shape}")
    print(f"position_ids: {position_ids}")
    
    # Apply RoPE
    q_rotated, k_rotated = rope_impl(q, k, position_ids)
    
    print(f"Rotated q shape: {q_rotated.shape}")
    print(f"Rotated k shape: {k_rotated.shape}")
    
    # Verify shapes remain unchanged
    shape_unchanged = (q.shape == q_rotated.shape) and (k.shape == k_rotated.shape)
    print(f"Shape unchanged: {shape_unchanged} {'✅' if shape_unchanged else '❌'}")
    
    # Verify rotation actually changes values
    q_changed = not torch.allclose(q, q_rotated, atol=1e-6)
    k_changed = not torch.allclose(k, k_rotated, atol=1e-6)
    print(f"q values changed: {q_changed} {'✅' if q_changed else '❌'}")
    print(f"k values changed: {k_changed} {'✅' if k_changed else '❌'}")
    
    print("✅ RoPE test completed")


def test_qk_layernorm():
    """Test QK LayerNorm (Qwen3 specific feature)"""
    print("\n🔄 Testing Qwen3 QK LayerNorm...")
    
    config = TinyConfig(
        hidden_size=256,
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=32,
        max_position_embeddings=512
    )
    
    attention = Qwen3Attention(config, layer_idx=0)
    
    batch_size = 2
    seq_len = 10
    x = torch.randn(batch_size, seq_len, config.hidden_size)
    
    print(f"Input shape: {x.shape}")
    
    # Test that QK LayerNorm layers exist
    has_q_layernorm = hasattr(attention, 'q_layernorm')
    has_k_layernorm = hasattr(attention, 'k_layernorm')
    print(f"Has Q LayerNorm: {has_q_layernorm} {'✅' if has_q_layernorm else '❌'}")
    print(f"Has K LayerNorm: {has_k_layernorm} {'✅' if has_k_layernorm else '❌'}")
    
    # Test forward pass
    output = attention(x)
    print(f"Output shape: {output.shape}")
    print(f"Input/output shape consistent: {x.shape == output.shape} {'✅' if x.shape == output.shape else '❌'}")
    
    # Check output is not zero tensor
    output_nonzero = not torch.allclose(output, torch.zeros_like(output))
    print(f"Output non-zero: {output_nonzero} {'✅' if output_nonzero else '❌'}")
    
    print("✅ QK LayerNorm test completed")


def test_sliding_window_attention():
    """Test sliding window attention"""
    print("\n🪟 Testing Qwen3 sliding window attention...")
    
    # Test with sliding window enabled
    config_swa = TinyConfig(
        hidden_size=128,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        use_sliding_window=True,
        sliding_window=4,
        max_window_layers=1,  # Only first layer uses full attention
        max_position_embeddings=16
    )
    
    # Create attention layers
    attention_layer0 = Qwen3Attention(config_swa, layer_idx=0)  # Full attention
    attention_layer1 = Qwen3Attention(config_swa, layer_idx=1)  # Sliding window
    
    batch_size = 1
    seq_len = 8
    x = torch.randn(batch_size, seq_len, config_swa.hidden_size)
    
    print(f"Input shape: {x.shape}")
    print(f"Sliding window size: {config_swa.sliding_window}")
    print(f"Max window layers: {config_swa.max_window_layers}")
    
    # Test layer 0 (should use full attention)
    output0 = attention_layer0(x)
    print(f"Layer 0 (full attention) - use_sliding_window: {attention_layer0.use_sliding_window}")
    
    # Test layer 1 (should use sliding window)
    output1 = attention_layer1(x)
    print(f"Layer 1 (sliding window) - use_sliding_window: {attention_layer1.use_sliding_window}")
    
    # Outputs should be different due to different attention patterns
    different_outputs = not torch.allclose(output0, output1, atol=1e-5)
    print(f"Different attention patterns: {different_outputs} {'✅' if different_outputs else '❌'}")
    
    print("✅ Sliding window attention test completed")


def test_attention_layer():
    """Test attention layer"""
    print("\n👁️  Testing Qwen3 Attention...")
    
    config = TinyConfig(
        hidden_size=256,
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=32,
        max_position_embeddings=512
    )
    
    attention = Qwen3Attention(config, layer_idx=0)
    
    batch_size = 2
    seq_len = 10
    x = torch.randn(batch_size, seq_len, config.hidden_size)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    
    print(f"Input shape: {x.shape}")
    print(f"position_ids shape: {position_ids.shape}")
    
    # Forward pass
    output = attention(x, position_ids)
    
    print(f"Output shape: {output.shape}")
    print(f"Input/output shape consistent: {x.shape == output.shape} {'✅' if x.shape == output.shape else '❌'}")
    
    # Check output is not zero tensor
    output_nonzero = not torch.allclose(output, torch.zeros_like(output))
    print(f"Output non-zero: {output_nonzero} {'✅' if output_nonzero else '❌'}")
    
    print("✅ Attention test completed")


def test_mlp_layer():
    """Test MLP layer"""
    print("\n🧠 Testing Qwen3 MLP...")
    
    config = TinyConfig(
        hidden_size=256,
        intermediate_size=1024
    )
    
    mlp = Qwen3MLP(config)
    
    batch_size = 2
    seq_len = 10
    x = torch.randn(batch_size, seq_len, config.hidden_size)
    
    print(f"Input shape: {x.shape}")
    
    # Forward pass
    output = mlp(x)
    
    print(f"Output shape: {output.shape}")
    print(f"Input/output shape consistent: {x.shape == output.shape} {'✅' if x.shape == output.shape else '❌'}")
    
    # Verify SiLU activation function properties
    # SiLU(x) = x * sigmoid(x), should be close to 0 for negative values, close to linear for positive values
    test_input = torch.tensor([[-2.0, -1.0, 0.0, 1.0, 2.0]])
    silu_output = F.silu(test_input)
    expected_silu = test_input * torch.sigmoid(test_input)
    silu_correct = torch.allclose(silu_output, expected_silu, atol=1e-6)
    
    print(f"SiLU activation correct: {silu_correct} {'✅' if silu_correct else '❌'}")
    
    print("✅ MLP test completed")


def test_model_structure():
    """Test model structure alignment"""
    print("\n🏗️  Testing Qwen3 model structure alignment...")
    
    config = TinyConfig(
        vocab_size=151936,
        hidden_size=256,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=32,
        max_position_embeddings=512
    )
    
    model = TinyQwen3ForCausalLM(config)
    
    # Calculate parameter count
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Check model components
    components = [
        'model.embed_tokens',
        'model.layers.0.self_attn.q_proj',
        'model.layers.0.self_attn.k_proj', 
        'model.layers.0.self_attn.v_proj',
        'model.layers.0.self_attn.o_proj',
        'model.layers.0.self_attn.q_layernorm',  # Qwen3 specific
        'model.layers.0.self_attn.k_layernorm',  # Qwen3 specific
        'model.layers.0.mlp.gate_proj',
        'model.layers.0.mlp.up_proj',
        'model.layers.0.mlp.down_proj',
        'model.layers.0.input_layernorm',
        'model.layers.0.post_attention_layernorm',
        'model.norm',
        'lm_head'
    ]
    
    print("\nModel component check:")
    for comp in components:
        try:
            param = model
            for attr in comp.split('.'):
                param = getattr(param, attr)
            print(f"  {comp}: ✅")
        except AttributeError:
            print(f"  {comp}: ❌ Missing")
    
    print("✅ Model structure test completed")


def test_forward_pass():
    """Test forward pass"""
    print("\n⚡ Testing Qwen3 forward pass...")
    
    config = TinyConfig(
        vocab_size=151936,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=32,
        max_position_embeddings=128
    )
    
    model = TinyQwen3ForCausalLM(config)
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
    
    # Verify Qwen3 has no weight sharing (like LLaMA)
    embed_id = id(model.model.embed_tokens.weight)
    lm_head_id = id(model.lm_head.weight)
    no_weight_sharing = embed_id != lm_head_id
    print(f"No weight sharing (correct): {no_weight_sharing} {'✅' if no_weight_sharing else '❌'}")
    
    print("✅ Forward pass test completed")


def test_output_consistency():
    """Test output consistency"""
    print("\n🎯 Testing Qwen3 output consistency...")
    
    config = TinyConfig(
        vocab_size=1000,  # Small vocabulary for testing
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        max_position_embeddings=64
    )
    
    model = TinyQwen3ForCausalLM(config)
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


def test_position_embeddings():
    """Test position embeddings"""
    print("\n📍 Testing Qwen3 position embeddings...")
    
    config = TinyConfig(
        hidden_size=128,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        max_position_embeddings=64
    )
    
    attention = Qwen3Attention(config, layer_idx=0)
    
    batch_size = 1
    seq_len = 8
    x = torch.randn(batch_size, seq_len, config.hidden_size)
    
    # Test different positions
    position_ids1 = torch.arange(seq_len).unsqueeze(0)
    position_ids2 = torch.arange(seq_len).unsqueeze(0) + 10  # Offset positions
    
    output1 = attention(x, position_ids1)
    output2 = attention(x, position_ids2)
    
    # Due to different position encoding, outputs should be different
    position_effect = not torch.allclose(output1, output2, atol=1e-5)
    print(f"Position encoding affects output: {position_effect} {'✅' if position_effect else '❌'}")
    
    # Test default position encoding
    output_default = attention(x)  # Use default position encoding
    default_works = output_default.shape == x.shape
    print(f"Default position encoding works: {default_works} {'✅' if default_works else '❌'}")
    
    print("✅ Position embedding test completed")


def run_all_tests():
    """Run all tests"""
    print("🚀 Starting Qwen3 alignment tests...\n")
    
    test_config_alignment()
    test_rmsnorm()
    test_rope_implementation()
    test_qk_layernorm()
    test_sliding_window_attention()
    test_attention_layer()
    test_mlp_layer()
    test_model_structure()
    test_forward_pass()
    test_output_consistency()
    test_position_embeddings()
    
    print("\n🎉 All Qwen3 tests completed!")


if __name__ == "__main__":
    run_all_tests() 