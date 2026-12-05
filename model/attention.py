import torch
import torch.nn as nn
import torch.nn.functional as F
from torchtyping import TensorType

class SingleHeadAttention(nn.Module):

    def __init__(self, embedding_dim: int, attention_dim: int):
        super().__init__()
        torch.manual_seed(0)
        # Create three linear projections (Key, Query, Value) with bias=False
        # Instantiation order matters for reproducible weights: key, query, value
        self.C = embedding_dim
        self.d_k = attention_dim # here hd_k = d_k
        self.W_K = nn.Linear(self.C, self.d_k, bias = False)
        self.W_Q = nn.Linear(self.C, self.d_k, bias = False)
        self.W_V = nn.Linear(self.C, self.d_k, bias = False)

    def forward(self, embedded: TensorType[float]) -> TensorType[float]:
        # 1. Project input through K, Q, V linear layers
        # 2. Compute attention scores: (Q @ K^T) / sqrt(attention_dim)
        # 3. Apply causal mask: use torch.tril(torch.ones(...)) to build lower-triangular matrix,
        #    then masked_fill positions where mask == 0 with float('-inf')
        # 4. Apply softmax(dim=2) to masked scores
        # 5. Return (scores @ V) rounded to 4 decimal places
        # embedded is [B, T, C]
        T = embedded.shape[-2]
        K = self.W_K(embedded) # same as X @ W_K  -> [B,T,C] @ [C, d_k] = [B, T, d_k]
        Q = self.W_Q(embedded) # same as X @ W_Q  -> [B,T,C] @ [C, d_k] = [B, T, d_k]
        V = self.W_V(embedded) # same as X @ W_V  -> [B,T,C] @ [C, d_k] = [B, T, d_k]

        attention_matrix = Q @ K.transpose(-2,-1)  # Tranpose across last 2 dimensions only
        attention_scores = attention_matrix * (self.d_k)**-0.5
        pre_mask = torch.tril(torch.ones(T,T))
        mask = (pre_mask == 0)
        masked_scores = attention_scores.masked_fill(mask, float('-inf')) # [B, T, T]

        A = F.softmax(masked_scores, dim=-1)    # [B, T, T]

        Z = A @ V       # [B, T, d_k]

        return torch.round(Z, decimals=4)
        
