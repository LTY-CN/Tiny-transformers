import torch
from collections import defaultdict

def attn_impl(q, k, v):
    """
        args: q, k, v: [B, h, T, D//h]
        return: out: [B, h, T, D//h]
    """
    B, h, T, D = q.size()
    qk = torch.matmul(q, k.transpose(-2, -1)) / (D ** 0.5)
    causal_mask = torch.tril(torch.ones((T, T), device=q.device)).view(1, 1, T, T)
    qk = qk.masked_fill(causal_mask == 0, float('-inf'))
    attn_weights = torch.nn.functional.softmax(qk, dim=-1, dtype=torch.float32)
    out = torch.matmul(attn_weights, v)
    return out

def rope_impl(q, k):
    ...

class RMSNorm(torch.nn.Module):
    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        add_unit_offset: bool = True,
    ):
        super().__init__()
        self.eps = eps
        self.add_unit_offset = add_unit_offset
        self.weight = torch.nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        x = self._norm(x.float()).type_as(x)
        if self.add_unit_offset:
            output = x * (1 + self.weight)
        else:
            output = x * self.weight
        return output

class LlamaAttn(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.in_proj = torch.nn.Linear(config.n_embd, 3 * config.n_embd)
        self.out_proj = torch.nn.Linear(config.n_embd, config.n_embd)
    
    def forward(self, x):
        qkv = self.in_proj(x).chunk(3, dim=-1)
        q, k, v = [x.view(x.size(0), x.size(1), -1) for x in qkv]
        q, k = rope_impl(q, k)
        q = q.view(q.size(0), q.size(1), -1, q.size(-1) // self.config.n_head).transpose(0, 2, 1, 3)
        k = k.view(k.size(0), k.size(1), -1, k.size(-1) // self.config.n_head).transpose(0, 2, 1, 3)
        v = v.view(v.size(0), v.size(1), -1, v.size(-1) // self.config.n_head).transpose(0, 2, 1, 3)
        attn_output = attn_impl(q, k, v)
        return self.out_proj(attn_output)

class LlamaMLP(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.in_proj = torch.nn.Linear(config.n_embd, 4 * config.n_embd)
        self.act = torch.nn.GELU()
        self.out_proj = torch.nn.Linear(4 * config.n_embd, config.n_embd)
    
    def forward(self, x):
        x = self.in_proj(x)
        x = self.act(x)
        x = self.out_proj(x)
        return x

class LlamaMoE(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = torch.nn.Linear(config.n_embd, config.num_experts)
        self.experts = torch.nn.ModuleList([LlamaMLP(config, config.n_embd, 4 * config.n_embd) for _ in range(config.num_experts)])
    
    def forward(self, x):
        B, T, H = x.shape

        # Step 1: Compute gating logits
        gate_logits = self.gate(x)  # [B, T, E]

        # Step 2: Top-k routing
        expert_selected = torch.topk(gate_logits, k=self.k, dim=-1).indices  # [B, T, k]
        total_tokens = B * T
        expert_selected_flat = expert_selected.reshape(-1)  # [B*T*k]
        token_ids = torch.arange(total_tokens, device=x.device).repeat_interleave(self.k)  # [B*T*k]

        # Step 3: Build expert -> token list
        expert_to_token = defaultdict(list)
        for expert, token in zip(expert_selected_flat.tolist(), token_ids.tolist()):
            expert_to_token[expert].append(token)

        # Step 4: Dispatch tokens to experts
        x_flat = x.reshape(-1, H)  # [B*T, H]
        output_buffer = torch.zeros_like(x_flat)

        for expert_id, token_list in expert_to_token.items():
            token_tensor = x_flat[torch.tensor(token_list, device=x.device)]  # [N_i, H]
            expert_out = self.experts[expert_id](token_tensor)  # [N_i, H]
            output_buffer[torch.tensor(token_list, device=x.device)] += expert_out  # Aggregate output

        # Step 5: Reshape back
        out = output_buffer.view(B, T, H)
        return out, gate_logits

class LlamaBlock(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = RMSNorm(config.n_embd)
        self.attn = LlamaAttn(config)
        self.ln2 = RMSNorm(config.n_embd)
        if config.moe:
            self.mlp = LlamaMoE(config)
        else:
            self.mlp = LlamaMLP(config)
    
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class Llama(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.wpe = torch.nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = torch.nn.ModuleList([LlamaBlock(config) for _ in range(config.n_layer)])
        self.ln_f = RMSNorm(config.n_embd)
        self.lm_head = torch.nn.Linear(config.n_embd, config.vocab_size, bias=False)
    
    def forward(self, input_ids, labels=None):
        x = self.wpe(input_ids)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if labels is not None:
            loss_fct = torch.nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.config.vocab_size), labels.view(-1))
            return loss, logits
        else:
            return logits
