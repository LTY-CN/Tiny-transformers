import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
import math

@dataclass
class Qwen3Config:
    vocab_size: int = 151936
    hidden_size: int = 4096
    intermediate_size: int = 22016
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    head_dim: int = 128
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
    pad_token_id: int = 151643
    bos_token_id: int = 151644
    eos_token_id: int = 151645
    
    def __post_init__(self):
        # Ensure num_key_value_heads doesn't exceed num_attention_heads
        if self.num_key_value_heads > self.num_attention_heads:
            self.num_key_value_heads = self.num_attention_heads
            
        # Ensure token IDs are within vocab_size
        if self.pad_token_id >= self.vocab_size:
            self.pad_token_id = self.vocab_size - 1
        if self.bos_token_id >= self.vocab_size:
            self.bos_token_id = self.vocab_size - 1
        if self.eos_token_id >= self.vocab_size:
            self.eos_token_id = self.vocab_size - 1


def qwen3_repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Shared repeat_kv function for Qwen3 family models.
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

def qwen3_rope_impl(q, k, position_ids, rope_theta=10000.0):
    """
    Shared RoPE (Rotary Positional Embedding) implementation for Qwen3 family models.
    Supports both single and batched position_ids
    """
    batch_size, num_heads, seq_len, head_dim = q.shape
    
    # Create frequency tensor
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=q.device) / head_dim))
    
    # Handle position_ids - support both single batch and multi-batch scenarios
    if position_ids.dim() > 1 and position_ids.shape[0] > 1:
        # Multi-batch case: handle each batch separately
        freqs = []
        for i in range(batch_size):
            if i < position_ids.shape[0]:
                batch_freqs = torch.outer(position_ids[i].float(), inv_freq)
            else:
                # Use first batch if not enough position_ids
                batch_freqs = torch.outer(position_ids[0].float(), inv_freq)
            freqs.append(batch_freqs)
        freqs = torch.stack(freqs, dim=0)  # [batch_size, seq_len, head_dim//2]
        
        # Create cos and sin - repeat to match full head_dim
        cos = torch.cos(freqs).unsqueeze(1).repeat(1, 1, 1, 2)  # [batch_size, 1, seq_len, head_dim]
        sin = torch.sin(freqs).unsqueeze(1).repeat(1, 1, 1, 2)  # [batch_size, 1, seq_len, head_dim]
    else:
        # Single batch case - take the first sequence if batched
        if position_ids.dim() > 1:
            t = position_ids[0].float()  # [seq_len] - use first batch
        else:
            t = position_ids.float()     # [seq_len]
        
        # Create position encodings
        freqs = torch.outer(t, inv_freq)    # [seq_len, head_dim//2]
        
        # Duplicate to create full cos/sin tensors
        cos = freqs.cos()  # [seq_len, head_dim//2]
        sin = freqs.sin()  # [seq_len, head_dim//2]
        
        # Expand to full head_dim by repeating each element
        cos = torch.stack([cos, cos], dim=-1).flatten(-2)  # [seq_len, head_dim]
        sin = torch.stack([sin, sin], dim=-1).flatten(-2)  # [seq_len, head_dim]
        
        # Reshape to match q and k dimensions: [1, 1, seq_len, head_dim]
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    
    # Apply rotation
    def rotate_half(x):
        x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
        return torch.cat((-x2, x1), dim=-1)
    
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    
    return q_embed, k_embed


class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.variance_epsilon = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

class Qwen3Attention(nn.Module):
    def __init__(self, config, layer_idx: int = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, 'head_dim', self.hidden_size // self.num_heads)
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.attention_dropout = config.attention_dropout
        
        # Determine if this layer should use sliding window attention
        self.use_sliding_window = getattr(config, 'use_sliding_window', False)
        if self.use_sliding_window and layer_idx is not None:
            max_window_layers = getattr(config, 'max_window_layers', config.num_hidden_layers)
            # First max_window_layers use full attention, rest use sliding window
            self.use_sliding_window = layer_idx >= max_window_layers
        
        self.sliding_window = getattr(config, 'sliding_window', 4096)
        
        # Linear projections
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=config.attention_bias)
        
        # QK LayerNorm (Qwen3 specific feature)
        self.q_layernorm = nn.LayerNorm(self.head_dim, eps=config.rms_norm_eps, elementwise_affine=True)
        self.k_layernorm = nn.LayerNorm(self.head_dim, eps=config.rms_norm_eps, elementwise_affine=True)

    # repeat_kv method moved to shared utilities - using qwen3_shared_repeat_kv instead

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

        # Apply RoPE
        query_states, key_states = qwen3_rope_impl(query_states, key_states, position_ids, self.rope_theta)

        # Repeat k/v heads if n_kv_heads < n_heads
        key_states = qwen3_repeat_kv(key_states, self.num_key_value_groups)
        value_states = qwen3_repeat_kv(value_states, self.num_key_value_groups)

        # Attention computation
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        # Apply causal mask
        if attention_mask is None:
            causal_mask = torch.tril(torch.ones((q_len, q_len), device=hidden_states.device)).view(1, 1, q_len, q_len)
            
            # Apply sliding window if enabled
            if self.use_sliding_window and q_len > self.sliding_window:
                # Create sliding window mask
                sliding_mask = torch.triu(torch.ones((q_len, q_len), device=hidden_states.device), 
                                        diagonal=1 - self.sliding_window).view(1, 1, q_len, q_len)
                causal_mask = causal_mask * sliding_mask
                
            attn_weights = attn_weights.masked_fill(causal_mask == 0, float('-inf'))
        else:
            attn_weights = attn_weights + attention_mask

        # Softmax
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        
        # Apply dropout
        if self.attention_dropout > 0.0:
            attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)

        attn_output = torch.matmul(attn_weights, value_states)

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        return attn_output

class Qwen3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        
        self.self_attn = Qwen3Attention(config=config, layer_idx=layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_ids=None, attention_mask=None):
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
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states

class Qwen3Model(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids, position_ids=None, attention_mask=None):
        batch_size, seq_length = input_ids.shape[:2]

        if position_ids is None:
            position_ids = torch.arange(seq_length, device=input_ids.device).unsqueeze(0)

        inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds

        # Decoder layers
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                position_ids=position_ids,
                attention_mask=attention_mask,
            )

        hidden_states = self.norm(hidden_states)

        return hidden_states

class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.model = Qwen3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # No weight tying in Qwen3 (like LLaMA)
        
    def forward(self, input_ids, labels=None, position_ids=None, attention_mask=None):
        outputs = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
        )
        
        hidden_states = outputs
        logits = self.lm_head(hidden_states)
        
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
            return loss, logits
        else:
            return logits