import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
import math

# Import reusable components from qwen3
from .qwen3 import (
    qwen3_repeat_kv,
    qwen3_rope_impl, 
    Qwen3RMSNorm,
    Qwen3MLP
)

@dataclass
class Qwen3MoeConfig:
    vocab_size: int = 151936
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 24
    num_attention_heads: int = 32
    num_key_value_heads: int = 4
    head_dim: int = 64
    hidden_act: str = "silu"
    max_position_embeddings: int = 32768
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    tie_word_embeddings: bool = False
    rope_theta: float = 10000.0
    rope_scaling: dict = None
    attention_bias: bool = False
    use_sliding_window: bool = False
    sliding_window: int = 4096
    max_window_layers: int = 28
    attention_dropout: float = 0.0
    
    # MoE specific parameters
    decoder_sparse_step: int = 1
    moe_intermediate_size: int = 768
    num_experts_per_tok: int = 8
    num_experts: int = 128
    norm_topk_prob: bool = False
    output_router_logits: bool = False
    router_aux_loss_coef: float = 0.001
    mlp_only_layers: list = None
    
    pad_token_id: int = 151643
    bos_token_id: int = 151644
    eos_token_id: int = 151645
    
    def __post_init__(self):
        if self.mlp_only_layers is None:
            self.mlp_only_layers = []
        
        # Calculate head_dim if not provided
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
            
        # Ensure token IDs are within vocab_size
        if self.pad_token_id >= self.vocab_size:
            self.pad_token_id = self.vocab_size - 1
        if self.bos_token_id >= self.vocab_size:
            self.bos_token_id = self.vocab_size - 1
        if self.eos_token_id >= self.vocab_size:
            self.eos_token_id = self.vocab_size - 1

Qwen3MoeRMSNorm = Qwen3RMSNorm
Qwen3MoeMLP = Qwen3MLP
repeat_kv = qwen3_repeat_kv

class Qwen3MoeAttention(nn.Module):
    def __init__(self, config: Qwen3MoeConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True
        self.attention_dropout = config.attention_dropout

        # Check if this layer should use sliding window
        self.use_sliding_window = (
            config.use_sliding_window and 
            layer_idx >= config.max_window_layers
        )
        self.sliding_window = config.sliding_window if self.use_sliding_window else None

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)
        
        # QK LayerNorm (Qwen3 specific feature)
        self.q_layernorm = Qwen3MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = Qwen3MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_ids=None, attention_mask=None):
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        # Apply QK LayerNorm (Qwen3 specific)
        query_states = self.q_layernorm(query_states)
        key_states = self.k_layernorm(key_states)

        if position_ids is None:
            position_ids = torch.arange(q_len, device=hidden_states.device).unsqueeze(0)

        # Apply rotary position embedding
        query_states, key_states = qwen3_rope_impl(query_states, key_states, position_ids, self.rope_theta)

        # Repeat keys and values for grouped query attention
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        # Compute attention
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        # Apply sliding window mask if needed
        if self.use_sliding_window and q_len > self.sliding_window:
            # Create sliding window mask
            window_mask = torch.ones(q_len, q_len, device=hidden_states.device, dtype=torch.bool)
            for i in range(q_len):
                start = max(0, i - self.sliding_window + 1)
                window_mask[i, :start] = False
            attn_weights = attn_weights.masked_fill(~window_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        # Apply causal mask
        if attention_mask is None:
            attention_mask = torch.tril(torch.ones(q_len, q_len, device=hidden_states.device, dtype=torch.bool))
        
        attn_weights = attn_weights.masked_fill(~attention_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        # Softmax
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = F.dropout(attn_weights, p=self.attention_dropout, training=self.training)

        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        return attn_output

class Qwen3MoeRouter(nn.Module):
    """Router for MoE that selects experts"""
    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)

    def forward(self, hidden_states):
        # Handle both 2D and 3D inputs
        if hidden_states.dim() == 3:
            batch_size, seq_len, hidden_dim = hidden_states.shape
            hidden_states = hidden_states.view(-1, hidden_dim)
        else:
            hidden_dim = hidden_states.shape[-1]
        
        # Router logits
        router_logits = self.gate(hidden_states)  # [batch_size * seq_len, num_experts]
        
        # Get top-k experts
        routing_weights = F.softmax(router_logits, dim=-1)
        topk_weights, topk_indices = torch.topk(routing_weights, self.num_experts_per_tok, dim=-1)
        
        if self.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
            
        return topk_weights, topk_indices, router_logits

class Qwen3MoeExpert(nn.Module):
    """Single expert in MoE"""
    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class Qwen3MoeSparseMoeBlock(nn.Module):
    """Sparse MoE block with router and experts"""
    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        self.hidden_dim = config.hidden_size
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        
        # Router
        self.router = Qwen3MoeRouter(config)
        
        # Experts
        self.experts = nn.ModuleList([Qwen3MoeExpert(config) for _ in range(self.num_experts)])

    def forward(self, hidden_states):
        batch_size, seq_len, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        
        # Route to experts
        topk_weights, topk_indices, router_logits = self.router(hidden_states)
        
        # Initialize output
        final_hidden_states = torch.zeros_like(hidden_states)
        
        # Process each expert
        for expert_idx in range(self.num_experts):
            # Find tokens routed to this expert
            expert_mask = (topk_indices == expert_idx).any(dim=-1)
            expert_tokens = hidden_states[expert_mask]
            
            if expert_tokens.shape[0] > 0:
                # Get expert output
                expert_output = self.experts[expert_idx](expert_tokens)
                
                # Get weights for this expert
                expert_weights = topk_weights[expert_mask]
                expert_weight_mask = (topk_indices[expert_mask] == expert_idx)
                expert_weights = expert_weights[expert_weight_mask].unsqueeze(-1)
                
                # Add weighted output
                final_hidden_states[expert_mask] += expert_weights * expert_output
        
        return final_hidden_states.view(batch_size, seq_len, hidden_dim), router_logits

class Qwen3MoeDecoderLayer(nn.Module):
    def __init__(self, config: Qwen3MoeConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        
        self.self_attn = Qwen3MoeAttention(config=config, layer_idx=layer_idx)
        
        # Choose between MoE and regular MLP
        if layer_idx in config.mlp_only_layers or layer_idx % config.decoder_sparse_step != 0:
            self.mlp = Qwen3MoeMLP(config)
            self.is_moe = False
        else:
            self.mlp = Qwen3MoeSparseMoeBlock(config)
            self.is_moe = True
            
        self.input_layernorm = Qwen3MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_ids=None, attention_mask=None, output_router_logits=False):
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)
        
        # Self Attention
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            position_ids=position_ids,
            attention_mask=attention_mask,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        
        router_logits = None
        if self.is_moe:
            hidden_states, router_logits = self.mlp(hidden_states)
        else:
            hidden_states = self.mlp(hidden_states)
            
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if output_router_logits and router_logits is not None:
            outputs += (router_logits,)
            
        return outputs

class Qwen3MoeModel(nn.Module):
    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen3MoeDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids, position_ids=None, attention_mask=None, output_router_logits=False):
        batch_size, seq_length = input_ids.shape[:2]

        if position_ids is None:
            position_ids = torch.arange(seq_length, device=input_ids.device).unsqueeze(0)

        inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds

        # Collect router logits
        all_router_logits = [] if output_router_logits else None

        # Decoder layers
        for decoder_layer in self.layers:
            layer_outputs = decoder_layer(
                hidden_states,
                position_ids=position_ids,
                attention_mask=attention_mask,
                output_router_logits=output_router_logits,
            )
            
            hidden_states = layer_outputs[0]
            
            if output_router_logits and len(layer_outputs) > 1:
                all_router_logits.append(layer_outputs[1])

        hidden_states = self.norm(hidden_states)

        outputs = (hidden_states,)
        if output_router_logits:
            outputs += (all_router_logits,)
            
        return outputs

class Qwen3MoeForCausalLM(nn.Module):
    def __init__(self, config: Qwen3MoeConfig):
        super().__init__()
        self.model = Qwen3MoeModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Router aux loss coefficient
        self.router_aux_loss_coef = config.router_aux_loss_coef

        # No weight tying in Qwen3 MoE (like LLaMA)
        
    def _compute_router_aux_loss(self, router_logits, num_experts_per_tok):
        """
        Compute auxiliary loss for load balancing
        """
        if router_logits is None or len(router_logits) == 0:
            return 0.0
            
        total_aux_loss = 0.0
        
        for router_logit in router_logits:
            if router_logit is not None:
                # Compute load balancing loss
                routing_weights = F.softmax(router_logit, dim=-1)
                
                # Get expert usage probability
                expert_usage = routing_weights.mean(dim=0)
                
                # Compute auxiliary loss (encourage balanced usage)
                aux_loss = torch.sum(expert_usage * torch.log(expert_usage + 1e-8))
                total_aux_loss += aux_loss
                
        return total_aux_loss / len(router_logits) if router_logits else 0.0
        
    def forward(self, input_ids, labels=None, position_ids=None, attention_mask=None, output_router_logits=None):
        # Determine whether to output router logits
        if output_router_logits is None:
            output_router_logits = self.training or self.model.config.output_router_logits
            
        outputs = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            output_router_logits=output_router_logits,
        )
        
        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)
        
        aux_loss = None
        if output_router_logits and len(outputs) > 1:
            router_logits = outputs[1]
            aux_loss = self._compute_router_aux_loss(router_logits, self.model.config.num_experts_per_tok)
        
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)
            
            # Add auxiliary loss
            if aux_loss is not None:
                loss = loss + self.router_aux_loss_coef * aux_loss
                
            return loss, logits
        else:
            if aux_loss is not None:
                return logits, aux_loss
            return logits
