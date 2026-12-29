"""A tiny causal LM with Hugging Face-style parameter names."""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(h)
        self.self_attn = nn.Linear(h, h)
        self.mlp = nn.Sequential(nn.Linear(h, 2 * h), nn.Tanh(), nn.Linear(2 * h, h))

    def forward(self, x):
        return x + self.mlp(torch.tanh(self.self_attn(self.input_layernorm(x))))


class Body(nn.Module):
    def __init__(self, vocab, h, layers):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, h)
        self.layers = nn.ModuleList(Block(h) for _ in range(layers))
        self.norm = nn.LayerNorm(h)

    def forward(self, ids):
        x = self.embed_tokens(ids)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class TinyLM(nn.Module):
    def __init__(self, vocab=17, h=8, layers=2):
        super().__init__()
        self.model = Body(vocab, h, layers)
        self.lm_head = nn.Linear(h, vocab, bias=False)

    def forward(self, ids):
        return self.lm_head(self.model(ids))


class Wrapper(nn.Module):
    """Mimics SkyRL's HFModelWrapper: log-probs of the last num_actions tokens."""

    def __init__(self, lm):
        super().__init__()
        self.model = lm

    def forward(self, sequences, num_actions, attention_mask=None, temperature=1.0):
        logits = self.model(sequences)[:, :-1] / temperature
        logp = torch.log_softmax(logits.float(), -1).gather(-1, sequences[:, 1:, None])[..., 0]
        return logp[:, -num_actions:]
