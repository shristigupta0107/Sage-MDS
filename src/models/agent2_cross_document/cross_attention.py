import torch
import torch.nn as nn

from .pd_rope import PDRoPE

class CrossDocumentAttention(nn.Module):

    def __init__(
        self,
        embedding_dim=768,
        num_heads=8,
        dropout=0.1
    ):

        super().__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads."
            )

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.query = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.key = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.value = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.output = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.rope = PDRoPE(self.head_dim)

        self.dropout = nn.Dropout(dropout)

        self.layer_norm = nn.LayerNorm(embedding_dim)

    def split_heads(self, tensor):

        batch, seq_len, dim = tensor.shape

        tensor = tensor.view(
            batch,
            seq_len,
            self.num_heads,
            self.head_dim
        )

        return tensor.transpose(1, 2)

    def forward(self, embeddings, attention_mask=None):

        # Expected shape: (batch, sequence, embedding_dim)

        residual = embeddings

        Q = self.split_heads(
            self.query(embeddings)
        )

        K = self.split_heads(
            self.key(embeddings)
        )

        V = self.split_heads(
            self.value(embeddings)
        )

        Q = self.rope(Q)
        K = self.rope(K)

        attention_scores = torch.matmul(
            Q,
            K.transpose(-2, -1)
        ) / (self.head_dim ** 0.5)

        if attention_mask is not None:

            attention_scores = attention_scores.masked_fill(
                attention_mask == 0,
                float("-inf")
            )

        attention_weights = torch.softmax(
            attention_scores,
            dim=-1
        )

        attention_weights = self.dropout(
            attention_weights
        )

        context = torch.matmul(
            attention_weights,
            V
        )

        context = context.transpose(1, 2).contiguous()

        batch, seq_len, _, _ = context.shape

        context = context.view(
            batch,
            seq_len,
            self.embedding_dim
        )

        output = self.output(context)

        output = self.layer_norm(
            residual + output
        )

        return output, attention_weights