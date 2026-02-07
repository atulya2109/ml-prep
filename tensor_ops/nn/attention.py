import torch
import torch.nn.functional as F
import math
from typing import Optional, Tuple


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Scaled Dot-Product Attention (the core building block of Transformers).

    Args:
        query: Query tensor of shape (batch_size, seq_len_q, d_k)
               or (batch_size, num_heads, seq_len_q, d_k) for multi-head
        key: Key tensor of shape (batch_size, seq_len_k, d_k)
             or (batch_size, num_heads, seq_len_k, d_k) for multi-head
        value: Value tensor of shape (batch_size, seq_len_v, d_v)
               or (batch_size, num_heads, seq_len_v, d_v) for multi-head
               Note: seq_len_k must equal seq_len_v
        mask: Optional mask tensor of shape (seq_len_q, seq_len_k) or
              (batch_size, seq_len_q, seq_len_k) or
              (batch_size, num_heads, seq_len_q, seq_len_k)
              - True/1 positions are KEPT
              - False/0 positions are MASKED (set to -inf before softmax)
              - Used for padding mask or causal mask

    Returns:
        output: Attention output of shape (batch_size, seq_len_q, d_v)
                or (batch_size, num_heads, seq_len_q, d_v) for multi-head
        attention_weights: Attention weights of shape (batch_size, seq_len_q, seq_len_k)
                          or (batch_size, num_heads, seq_len_q, seq_len_k) for multi-head

    Formula:
        Attention(Q, K, V) = softmax(QK^T / √d_k) V
    """
    d_k = query.shape[-1]
    scores = query @ key.transpose(-2, -1)
    scores = scores / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    weights = F.softmax(scores, dim=-1)
    outputs = weights @ value

    return outputs, weights


def multi_head_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    num_heads: int,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Multi-Head Attention.

    Splits the input into multiple heads, applies attention in parallel,
    then concatenates and projects the results.

    Args:
        query: Query tensor of shape (batch_size, seq_len_q, d_model)
        key: Key tensor of shape (batch_size, seq_len_k, d_model)
        value: Value tensor of shape (batch_size, seq_len_v, d_model)
        num_heads: Number of attention heads (d_model must be divisible by num_heads)
        mask: Optional mask (same as scaled_dot_product_attention)

    Returns:
        output: Attention output of shape (batch_size, seq_len_q, d_model)
        attention_weights: Attention weights of shape (batch_size, num_heads, seq_len_q, seq_len_k)
    """
    d_model = query.shape[-1]
    B = query.shape[0]
    seq_len_q = query.shape[1]

    assert d_model % num_heads == 0

    d_k = d_model // num_heads

    query = query.view(B, query.shape[1], num_heads, d_k).transpose(1, 2)
    key = key.view(B, key.shape[1], num_heads, d_k).transpose(1, 2)
    value = value.view(B, value.shape[1], num_heads, d_k).transpose(1, 2)

    outputs, weights = scaled_dot_product_attention(query, key, value, mask)

    outputs = outputs.transpose(1, 2).contiguous().view(B, seq_len_q, d_model)

    return outputs, weights
