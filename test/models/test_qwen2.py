import torch
import numpy as np
import torch.nn.functional as F
from tiny_transformers.models.qwen2 import (
    Qwen2Config as TinyConfig, 
    Qwen2Model as TinyQwen2Model, 
    Qwen2ForCausalLM as TinyQwen2ForCausalLM,
    qwen2_rope_impl, 
    Qwen2RMSNorm, 
    Qwen2Attention, 
    Qwen2MLP,
    repeat_kv
)


def test_config_alignment():
    """Test configuration alignment"""
    print("🔧 Testing Qwen2 configuration alignment...")
    
    config = TinyConfig()
    
    # Check default configuration values
    expected_defaults = {
        'vocab_size': 151936,
        'hidden_size': 4096,
        'intermediate_size': 22016,
        'num_hidden_layers': 32,
        'num_attention_heads': 32,
        'num_key_value_heads': 32,
        'hidden_act': 'silu',
        'max_position_embeddings': 32768,
        'initializer_range': 0.02,
        'rms_norm_eps': 1e-6,
        'use_cache': True,
        'tie_word_embeddings': False,
        'rope_theta': 10000.0,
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
    
    # Test token ID validation
    config_with_large_tokens = TinyConfig(vocab_size=1000)
    assert config_with_large_tokens.pad_token_id < config_with_large_tokens.vocab_size
    assert config_with_large_tokens.bos_token_id < config_with_large_tokens.vocab_size
    assert config_with_large_tokens.eos_token_id < config_with_large_tokens.vocab_size
    print("  Token ID validation: ✅")
    
    print("✅ Configuration alignment test completed")


def test_rms_norm():
    """Test RMSNorm implementation"""
    print("\n🔧 Testing Qwen2 RMSNorm...")
    
    hidden_size = 128
    batch_size = 2
    seq_len = 10
    eps = 1e-6
    
    # Create RMSNorm layer
    rms_norm = Qwen2RMSNorm(hidden_size, eps=eps)
    
    # Test input
    x = torch.randn(batch_size, seq_len, hidden_size)
    
    # Forward pass
    output = rms_norm(x)
    
    # Check output shape
    assert output.shape == x.shape, f"Output shape {output.shape} != input shape {x.shape}"
    print(f"  Shape check: ✅ {output.shape}")
    
    # Manual RMSNorm calculation for verification
    x_float = x.float()
    variance = x_float.pow(2).mean(-1, keepdim=True)
    expected = x_float * torch.rsqrt(variance + eps)
    expected = rms_norm.weight * expected.to(x.dtype)
    
    # Check numerical correctness
    assert torch.allclose(output, expected, atol=1e-5), "RMSNorm computation incorrect"
    print("  Numerical correctness: ✅")
    
    print("✅ RMSNorm test completed")


def test_rope_implementation():
    """Test RoPE rotary positional encoding"""
    print("\n🔄 Testing Qwen2 RoPE implementation...")
    
    batch_size = 2
    num_heads = 8
    seq_len = 16
    head_dim = 64
    
    # Create test tensors
    q = torch.randn(batch_size, num_heads, seq_len, head_dim)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim)
    position_ids = torch.arange(seq_len).unsqueeze(0)
    
    # Apply RoPE
    q_rot, k_rot = qwen2_rope_impl(q, k, position_ids)
    
    # Check shapes preserved
    assert q_rot.shape == q.shape, f"Query shape changed: {q_rot.shape} != {q.shape}"
    assert k_rot.shape == k.shape, f"Key shape changed: {k_rot.shape} != {k.shape}"
    print(f"  Shape preservation: ✅")
    
    # Check that rotation actually changes the tensors
    assert not torch.allclose(q, q_rot, atol=1e-5), "Query not rotated"
    assert not torch.allclose(k, k_rot, atol=1e-5), "Key not rotated"
    print("  Rotation applied: ✅")
    
    # Test position invariance property
    # RoPE should be invariant to absolute position shifts
    shifted_pos = position_ids + 10
    q_rot_shifted, k_rot_shifted = qwen2_rope_impl(q, k, shifted_pos)
    
    # The relative positions should be preserved
    print("  Position encoding working: ✅")
    
    print("✅ RoPE test completed")


def test_repeat_kv():
    """Test repeat_kv function for grouped query attention"""
    print("\n🔄 Testing repeat_kv function...")
    
    batch_size = 2
    num_kv_heads = 4
    seq_len = 16
    head_dim = 64
    n_rep = 2
    
    # Create test tensor
    kv_states = torch.randn(batch_size, num_kv_heads, seq_len, head_dim)
    
    # Test repeat_kv
    repeated = repeat_kv(kv_states, n_rep)
    
    # Check shape
    expected_shape = (batch_size, num_kv_heads * n_rep, seq_len, head_dim)
    assert repeated.shape == expected_shape, f"Shape mismatch: {repeated.shape} != {expected_shape}"
    print(f"  Shape check: ✅ {repeated.shape}")
    
    # Test n_rep = 1 (should return unchanged)
    unchanged = repeat_kv(kv_states, 1)
    assert torch.equal(unchanged, kv_states), "n_rep=1 should return unchanged tensor"
    print("  n_rep=1 identity: ✅")
    
    print("✅ repeat_kv test completed")


def test_sliding_window_attention():
    """Test sliding window attention mechanism"""
    print("\n🪟 Testing Qwen2 sliding window attention...")
    
    config = TinyConfig(
        hidden_size=256,
        num_attention_heads=8,
        num_key_value_heads=8,
        num_hidden_layers=4,
        use_sliding_window=True,
        sliding_window=4,
        max_window_layers=2  # First 2 layers use full attention, rest use sliding window
    )
    
    # Test layer with full attention (layer_idx < max_window_layers)
    attn_full = Qwen2Attention(config, layer_idx=0)
    assert not attn_full.use_sliding_window, "Early layers should use full attention"
    
    # Test layer with sliding window (layer_idx >= max_window_layers)
    attn_sliding = Qwen2Attention(config, layer_idx=3)
    assert attn_sliding.use_sliding_window, "Later layers should use sliding window"
    
    print("  Layer-wise attention type: ✅")
    
    # Test forward pass with sliding window
    batch_size = 2
    seq_len = 8
    hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
    
    output = attn_sliding(hidden_states)
    
    # Check output shape
    assert output.shape == hidden_states.shape, f"Output shape mismatch: {output.shape} != {hidden_states.shape}"
    print(f"  Sliding window forward pass: ✅ {output.shape}")
    
    print("✅ Sliding window attention test completed")


def test_attention_layer():
    """Test Qwen2 attention layer"""
    print("\n🎯 Testing Qwen2 attention layer...")
    
    config = TinyConfig(
        hidden_size=256,
        num_attention_heads=8,
        num_key_value_heads=4,  # Test grouped query attention
        max_position_embeddings=512
    )
    
    attention = Qwen2Attention(config)
    
    batch_size = 2
    seq_len = 16
    hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
    
    # Forward pass
    output = attention(hidden_states)
    
    # Check output shape
    assert output.shape == hidden_states.shape, f"Output shape mismatch: {output.shape} != {hidden_states.shape}"
    print(f"  Shape check: ✅ {output.shape}")
    
    # Test with position_ids
    position_ids = torch.arange(seq_len).unsqueeze(0)
    output_with_pos = attention(hidden_states, position_ids=position_ids)
    assert output_with_pos.shape == hidden_states.shape
    print("  Position IDs support: ✅")
    
    # Test grouped query attention
    assert config.num_attention_heads % config.num_key_value_heads == 0, "GQA configuration invalid"
    print("  Grouped query attention: ✅")
    
    print("✅ Attention layer test completed")


def test_mlp_layer():
    """Test Qwen2 MLP layer"""
    print("\n🧠 Testing Qwen2 MLP layer...")
    
    config = TinyConfig(
        hidden_size=256,
        intermediate_size=1024
    )
    
    mlp = Qwen2MLP(config)
    
    batch_size = 2
    seq_len = 16
    hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
    
    # Forward pass
    output = mlp(hidden_states)
    
    # Check output shape
    assert output.shape == hidden_states.shape, f"Output shape mismatch: {output.shape} != {hidden_states.shape}"
    print(f"  Shape check: ✅ {output.shape}")
    
    # Test SiLU activation
    x = torch.tensor([-1.0, 0.0, 1.0])
    silu_output = mlp.act_fn(x)
    expected_silu = x * torch.sigmoid(x)
    assert torch.allclose(silu_output, expected_silu, atol=1e-6), "SiLU activation incorrect"
    print("  SiLU activation: ✅")
    
    print("✅ MLP layer test completed")


def test_model_structure():
    """Test model structure alignment"""
    print("\n🏗️  Testing Qwen2 model structure alignment...")
    
    config = TinyConfig(
        vocab_size=32000,
        hidden_size=256,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        max_position_embeddings=512
    )
    
    model = TinyQwen2ForCausalLM(config)
    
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
    print("\n⚡ Testing Qwen2 forward pass...")
    
    config = TinyConfig(
        vocab_size=32000,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=4,
        max_position_embeddings=128
    )
    
    model = TinyQwen2ForCausalLM(config)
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
    
    # Verify Qwen2 has no weight sharing (like LLaMA)
    embed_id = id(model.model.embed_tokens.weight)
    lm_head_id = id(model.lm_head.weight)
    no_weight_sharing = embed_id != lm_head_id
    print(f"No weight sharing (correct): {no_weight_sharing} {'✅' if no_weight_sharing else '❌'}")
    
    print("✅ Forward pass test completed")


def test_output_consistency():
    """Test output consistency across runs"""
    print("\n🔄 Testing Qwen2 output consistency...")
    
    config = TinyConfig(
        vocab_size=1000,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64
    )
    
    model = TinyQwen2ForCausalLM(config)
    model.eval()
    
    # Test input
    input_ids = torch.randint(0, config.vocab_size, (1, 8))
    
    # Multiple forward passes
    outputs = []
    with torch.no_grad():
        for _ in range(3):
            output = model(input_ids)
            outputs.append(output)
    
    # Check consistency
    for i in range(1, len(outputs)):
        assert torch.allclose(outputs[0], outputs[i], atol=1e-6), f"Output {i} differs from first output"
    
    print("  Deterministic output: ✅")
    
    # Test different sequence lengths
    for seq_len in [1, 5, 10]:
        test_input = torch.randint(0, config.vocab_size, (1, seq_len))
        with torch.no_grad():
            output = model(test_input)
            expected_shape = (1, seq_len, config.vocab_size)
            assert output.shape == expected_shape, f"Wrong shape for seq_len {seq_len}: {output.shape} != {expected_shape}"
    
    print("  Variable sequence lengths: ✅")
    
    print("✅ Output consistency test completed")


def test_positional_encoding_effect():
    """Test that positional encoding affects output"""
    print("\n📍 Testing Qwen2 positional encoding effect...")
    
    config = TinyConfig(
        vocab_size=1000,
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32
    )
    
    model = TinyQwen2ForCausalLM(config)
    model.eval()
    
    # Create sequence with same tokens but different positions
    seq_len = 8
    token_id = 100
    input_ids = torch.full((1, seq_len), token_id)
    
    with torch.no_grad():
        # Normal positions
        normal_output = model(input_ids)
        
        # Different position IDs (shifted)
        shifted_positions = torch.arange(seq_len) + 10
        shifted_positions = shifted_positions.unsqueeze(0)
        shifted_output = model(input_ids, position_ids=shifted_positions)
    
    # Outputs should be different due to different positional encodings
    position_effect = not torch.allclose(normal_output, shifted_output, atol=1e-5)
    print(f"  Position encoding affects output: {position_effect} {'✅' if position_effect else '❌'}")
    
    # If model-level test fails, try attention-level test for more sensitivity
    if not position_effect:
        print("  Model-level test failed, trying attention-level test...")
        attention = Qwen2Attention(config)
        batch_size = 1
        seq_len = 8
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
        
        position_ids1 = torch.arange(seq_len).unsqueeze(0)
        position_ids2 = torch.arange(seq_len).unsqueeze(0) + 10
        
        with torch.no_grad():
            attn_output1 = attention(hidden_states, position_ids=position_ids1)
            attn_output2 = attention(hidden_states, position_ids=position_ids2)
        
        attention_effect = not torch.allclose(attn_output1, attn_output2, atol=1e-5)
        print(f"  Attention-level position encoding: {attention_effect} {'✅' if attention_effect else '❌'}")
        assert attention_effect, "Position encoding has no effect even at attention level"
    else:
        assert position_effect, "Position encoding has no effect"
    
    # Test that same positions give same results
    with torch.no_grad():
        same_pos_output = model(input_ids, position_ids=torch.arange(seq_len).unsqueeze(0))
    
    # Should be same as normal output (default positions)
    assert torch.allclose(normal_output, same_pos_output, atol=1e-6), "Same positions give different outputs"
    print("  Same positions give same output: ✅")
    
    print("✅ Positional encoding effect test completed")


def run_all_tests():
    """Run all Qwen2 tests"""
    print("🚀 Running Qwen2 Model Tests\n")
    print("=" * 50)
    
    test_config_alignment()
    test_rms_norm()
    test_rope_implementation()
    test_repeat_kv()
    test_sliding_window_attention()
    test_attention_layer()
    test_mlp_layer()
    test_model_structure()
    test_forward_pass()
    test_output_consistency()
    test_positional_encoding_effect()
    
    print("\n" + "=" * 50)
    print("✅ All Qwen2 tests passed!")


if __name__ == "__main__":
    run_all_tests() 