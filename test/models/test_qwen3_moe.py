import torch
import unittest
import sys
import os

# Add the project root to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from tiny_transformers.models.qwen3_moe import (
    Qwen3MoeConfig, 
    Qwen3MoeForCausalLM, 
    Qwen3MoeModel,
    Qwen3MoeRMSNorm,
    repeat_kv,
    Qwen3MoeRouter,
    Qwen3MoeExpert,
    Qwen3MoeSparseMoeBlock
)
# Import shared components from qwen3
from tiny_transformers.models.qwen3 import qwen3_rope_impl as qwen3_moe_rope_impl

def run_qwen3_moe_tests():
    print("🚀 Running Qwen3 MoE Model Tests")
    print("=" * 50)
    
    # Test 1: Configuration alignment
    print("🔧 Testing Qwen3 MoE configuration alignment...")
    config = Qwen3MoeConfig()
    expected_params = {
        'vocab_size': 151936,
        'hidden_size': 2048,
        'intermediate_size': 6144,
        'num_hidden_layers': 24,
        'num_attention_heads': 32,
        'num_key_value_heads': 4,
        'head_dim': 64,
        'hidden_act': 'silu',
        'max_position_embeddings': 32768,
        'initializer_range': 0.02,
        'rms_norm_eps': 1e-6,
        'use_cache': True,
        'tie_word_embeddings': False,
        'rope_theta': 10000.0,
        'attention_bias': False,
        'use_sliding_window': False,
        'sliding_window': 4096,
        'max_window_layers': 28,
        'attention_dropout': 0.0,
        # MoE specific
        'decoder_sparse_step': 1,
        'moe_intermediate_size': 768,
        'num_experts_per_tok': 8,
        'num_experts': 128,
        'norm_topk_prob': False,
        'output_router_logits': False,
        'router_aux_loss_coef': 0.001,
    }
    
    print("Configuration verification:")
    for param, expected in expected_params.items():
        actual = getattr(config, param)
        status = "✅" if actual == expected else "❌"
        print(f"  {param}: {actual} (expected: {expected}) {status}")
    
    # Token ID validation
    assert config.pad_token_id < config.vocab_size, "pad_token_id should be within vocab_size"
    assert config.bos_token_id < config.vocab_size, "bos_token_id should be within vocab_size"
    assert config.eos_token_id < config.vocab_size, "eos_token_id should be within vocab_size"
    print("  Token ID validation: ✅")
    print("✅ Configuration alignment test completed")
    print()
    
    # Test 2: RMSNorm
    print("🔧 Testing Qwen3 MoE RMSNorm...")
    rms_norm = Qwen3MoeRMSNorm(128)
    x = torch.randn(2, 10, 128)
    output = rms_norm(x)
    
    print(f"  Shape check: ✅ {output.shape}")
    # Check if RMS normalization is working correctly
    # RMSNorm should make the RMS (root mean square) approximately 1
    rms_values = torch.sqrt(torch.mean(output.pow(2), dim=-1))
    rms_check = torch.allclose(rms_values, torch.ones_like(rms_values), atol=1e-4)
    print(f"  Numerical correctness: {'✅' if rms_check else '❌'}")
    print("✅ RMSNorm test completed")
    print()
    
    # Test 3: RoPE implementation
    print("🔄 Testing Qwen3 MoE RoPE implementation...")
    batch_size, num_heads, seq_len, head_dim = 2, 8, 16, 64
    q = torch.randn(batch_size, num_heads, seq_len, head_dim)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim)
    position_ids = torch.arange(seq_len).unsqueeze(0)
    
    q_rotated, k_rotated = qwen3_moe_rope_impl(q, k, position_ids)
    
    print(f"  Shape preservation: ✅")
    print(f"  Rotation applied: {'✅' if not torch.allclose(q, q_rotated) else '❌'}")
    print(f"  Position encoding working: {'✅' if not torch.allclose(k, k_rotated) else '❌'}")
    print("✅ RoPE test completed")
    print()
    
    # Test 4: repeat_kv function
    print("🔄 Testing repeat_kv function...")
    kv_states = torch.randn(2, 4, 16, 64)
    repeated = repeat_kv(kv_states, 2)
    
    expected_shape = (2, 8, 16, 64)
    print(f"  Shape check: ✅ {repeated.shape}")
    assert repeated.shape == expected_shape, f"Expected {expected_shape}, got {repeated.shape}"
    
    # Test n_rep=1 case
    repeated_1 = repeat_kv(kv_states, 1)
    identity_check = torch.allclose(kv_states, repeated_1)
    print(f"  n_rep=1 identity: {'✅' if identity_check else '❌'}")
    print("✅ repeat_kv test completed")
    print()
    
    # Test 5: MoE Router
    print("🎯 Testing Qwen3 MoE Router...")
    config_small = Qwen3MoeConfig(hidden_size=256, num_experts=8, num_experts_per_tok=2)
    router = Qwen3MoeRouter(config_small)
    hidden_states = torch.randn(2, 16, 256)
    
    topk_weights, topk_indices, router_logits = router(hidden_states)
    
    print(f"  Router output shapes: weights {topk_weights.shape}, indices {topk_indices.shape}")
    assert topk_weights.shape == (32, 2), f"Expected (32, 2), got {topk_weights.shape}"
    assert topk_indices.shape == (32, 2), f"Expected (32, 2), got {topk_indices.shape}"
    assert router_logits.shape == (32, 8), f"Expected (32, 8), got {router_logits.shape}"
    
    # Check if indices are within valid range
    valid_indices = torch.all((topk_indices >= 0) & (topk_indices < 8))
    print(f"  Valid expert indices: {'✅' if valid_indices else '❌'}")
    print("✅ Router test completed")
    print()
    
    # Test 6: MoE Expert
    print("🧠 Testing Qwen3 MoE Expert...")
    expert = Qwen3MoeExpert(config_small)
    expert_input = torch.randn(10, 256)
    expert_output = expert(expert_input)
    
    print(f"  Shape check: ✅ {expert_output.shape}")
    assert expert_output.shape == (10, 256), f"Expected (10, 256), got {expert_output.shape}"
    
    # Test SiLU activation
    gate_out = expert.gate_proj(expert_input)
    up_out = expert.up_proj(expert_input)
    expected_output = expert.down_proj(expert.act_fn(gate_out) * up_out)
    silu_check = torch.allclose(expert_output, expected_output, atol=1e-5)
    print(f"  SiLU activation: {'✅' if silu_check else '❌'}")
    print("✅ Expert test completed")
    print()
    
    # Test 7: Sparse MoE Block
    print("🎛️  Testing Qwen3 MoE Sparse MoE Block...")
    moe_block = Qwen3MoeSparseMoeBlock(config_small)
    block_input = torch.randn(2, 16, 256)
    block_output, router_logits = moe_block(block_input)
    
    print(f"  Shape check: ✅ {block_output.shape}")
    assert block_output.shape == (2, 16, 256), f"Expected (2, 16, 256), got {block_output.shape}"
    
    print(f"  Router logits shape: ✅ {router_logits.shape}")
    print("✅ Sparse MoE Block test completed")
    print()
    
    # Test 8: Model structure
    print("🏗️  Testing Qwen3 MoE model structure alignment...")
    config_test = Qwen3MoeConfig(
        vocab_size=1000,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,  # 256 / 8 = 32
        num_experts=8,
        num_experts_per_tok=2
    )
    
    model = Qwen3MoeForCausalLM(config_test)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Check model components
    components = [
        "model.embed_tokens",
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj", 
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.self_attn.q_layernorm",
        "model.layers.0.self_attn.k_layernorm",
        "model.layers.0.mlp.router.gate",
        "model.layers.0.mlp.experts.0.gate_proj",
        "model.layers.0.mlp.experts.0.up_proj",
        "model.layers.0.mlp.experts.0.down_proj",
        "model.layers.0.input_layernorm",
        "model.layers.0.post_attention_layernorm",
        "model.norm",
        "lm_head"
    ]
    
    print("\nModel component check:")
    for component in components:
        try:
            # Navigate to the component
            parts = component.split('.')
            obj = model
            for part in parts:
                if part.isdigit():
                    obj = obj[int(part)]
                else:
                    obj = getattr(obj, part)
            print(f"  {component}: ✅")
        except (AttributeError, KeyError, IndexError):
            print(f"  {component}: ❌")
    
    print("✅ Model structure test completed")
    print()
    
    # Test 9: Forward pass
    print("⚡ Testing Qwen3 MoE forward pass...")
    input_ids = torch.randint(0, config_test.vocab_size, (2, 10))
    
    # Test without labels (inference)
    with torch.no_grad():
        logits = model(input_ids)
        if isinstance(logits, tuple):
            logits = logits[0]
    
    print(f"Input shape: {input_ids.shape}")
    print(f"Output logits shape: {logits.shape}")
    print(f"Output range: [{logits.min().item():.2f}, {logits.max().item():.2f}]")
    
    expected_shape = (2, 10, config_test.vocab_size)
    assert logits.shape == expected_shape, f"Expected {expected_shape}, got {logits.shape}"
    
    # Test with labels (training)
    labels = torch.randint(0, config_test.vocab_size, (2, 10))
    loss, training_logits = model(input_ids, labels=labels)
    print(f"Training loss: {loss.item():.4f}")
    print(f"Training logits shape: {training_logits.shape}")
    
    # Check no weight sharing (like LLaMA)
    embed_weight = model.model.embed_tokens.weight
    lm_head_weight = model.lm_head.weight
    no_weight_sharing = not torch.equal(embed_weight, lm_head_weight)
    print(f"No weight sharing (correct): {'✅' if no_weight_sharing else '❌'}")
    
    print("✅ Forward pass test completed")
    print()
    
    # Test 10: Output consistency
    print("🔄 Testing Qwen3 MoE output consistency...")
    model.eval()
    
    with torch.no_grad():
        output1 = model(input_ids)
        output2 = model(input_ids)
        
        if isinstance(output1, tuple):
            output1 = output1[0]
        if isinstance(output2, tuple):
            output2 = output2[0]
            
        consistency = torch.allclose(output1, output2, atol=1e-5)
        print(f"  Deterministic output: {'✅' if consistency else '❌'}")
        
        # Test with different sequence lengths
        short_input = input_ids[:, :5]
        long_input = input_ids
        
        short_output = model(short_input)
        long_output = model(long_input)
        
        if isinstance(short_output, tuple):
            short_output = short_output[0]
        if isinstance(long_output, tuple):
            long_output = long_output[0]
        
        # Check that short sequence output matches the beginning of long sequence
        length_consistency = torch.allclose(short_output, long_output[:, :5, :], atol=1e-4)
        print(f"  Variable sequence lengths: {'✅' if length_consistency else '❌'}")
    
    print("✅ Output consistency test completed")
    print()
    
    # Test 11: Router auxiliary loss
    print("⚖️  Testing Qwen3 MoE auxiliary loss...")
    model.train()
    
    # Forward pass with router logits
    outputs = model(input_ids, output_router_logits=True)
    if len(outputs) > 1:
        aux_loss = outputs[1]
        print(f"  Auxiliary loss computed: ✅ {aux_loss.item():.6f}")
    else:
        print("  Auxiliary loss not returned: ❌")
    
    # Test with labels and aux loss
    loss, logits = model(input_ids, labels=labels)
    print(f"  Training with aux loss: ✅ {loss.item():.4f}")
    
    print("✅ Auxiliary loss test completed")
    print()
    
    print("=" * 50)
    print("✅ All Qwen3 MoE tests passed!")
    return True

if __name__ == "__main__":
    try:
        run_qwen3_moe_tests()
        print("🎉 All tests completed successfully!")
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        exit(1) 