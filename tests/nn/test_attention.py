import pytest
import torch
from tensor_ops.nn import scaled_dot_product_attention, multi_head_attention


def test_basic_self_attention():
    """Test basic self-attention with same Q, K, V"""
    batch_size, seq_len, d_model = 2, 4, 8
    x = torch.randn(batch_size, seq_len, d_model)

    output, weights = scaled_dot_product_attention(x, x, x)

    assert output.shape == (batch_size, seq_len, d_model)
    assert weights.shape == (batch_size, seq_len, seq_len)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(batch_size, seq_len), atol=1e-6)


def test_cross_attention():
    """Test cross-attention with different Q vs K,V"""
    batch_size = 2
    seq_len_q, seq_len_kv = 3, 5
    d_k, d_v = 8, 16

    query = torch.randn(batch_size, seq_len_q, d_k)
    key = torch.randn(batch_size, seq_len_kv, d_k)
    value = torch.randn(batch_size, seq_len_kv, d_v)

    output, weights = scaled_dot_product_attention(query, key, value)

    assert output.shape == (batch_size, seq_len_q, d_v)
    assert weights.shape == (batch_size, seq_len_q, seq_len_kv)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(batch_size, seq_len_q), atol=1e-6)


def test_padding_mask():
    """Test attention with padding mask"""
    batch_size, seq_len, d_model = 2, 4, 8
    x = torch.randn(batch_size, seq_len, d_model)

    mask = torch.ones(batch_size, seq_len, seq_len, dtype=torch.bool)
    mask[:, :, 2:] = False

    output, weights = scaled_dot_product_attention(x, x, x, mask=mask)

    assert torch.allclose(weights[:, :, 2:], torch.zeros(batch_size, seq_len, 2), atol=1e-6)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(batch_size, seq_len), atol=1e-6)


def test_causal_mask():
    """Test attention with causal (look-ahead) mask"""
    batch_size, seq_len, d_model = 2, 4, 8
    x = torch.randn(batch_size, seq_len, d_model)

    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))

    output, weights = scaled_dot_product_attention(x, x, x, mask=mask)

    for i in range(seq_len):
        if i < seq_len - 1:
            assert torch.allclose(
                weights[:, i, i+1:],
                torch.zeros(batch_size, seq_len - i - 1),
                atol=1e-6
            )


def test_gradient_flow():
    """Test that gradients flow through attention"""
    batch_size, seq_len, d_model = 1, 3, 4
    query = torch.randn(batch_size, seq_len, d_model, requires_grad=True)
    key = torch.randn(batch_size, seq_len, d_model, requires_grad=True)
    value = torch.randn(batch_size, seq_len, d_model, requires_grad=True)

    output, _ = scaled_dot_product_attention(query, key, value)

    assert output.requires_grad

    loss = output.sum()
    loss.backward()

    assert query.grad is not None
    assert key.grad is not None
    assert value.grad is not None


def test_multi_head_basic():
    """Test basic multi-head attention"""
    batch_size, seq_len, d_model = 2, 4, 64
    num_heads = 8
    x = torch.randn(batch_size, seq_len, d_model)

    output, weights = multi_head_attention(x, x, x, num_heads)

    assert output.shape == (batch_size, seq_len, d_model)
    assert weights.shape == (batch_size, num_heads, seq_len, seq_len)
    assert torch.allclose(
        weights.sum(dim=-1),
        torch.ones(batch_size, num_heads, seq_len),
        atol=1e-6
    )


def test_multi_head_cross_attention():
    """Test multi-head cross-attention"""
    batch_size = 2
    seq_len_q, seq_len_kv = 3, 5
    d_model = 64
    num_heads = 8

    query = torch.randn(batch_size, seq_len_q, d_model)
    key = torch.randn(batch_size, seq_len_kv, d_model)
    value = torch.randn(batch_size, seq_len_kv, d_model)

    output, weights = multi_head_attention(query, key, value, num_heads)

    assert output.shape == (batch_size, seq_len_q, d_model)
    assert weights.shape == (batch_size, num_heads, seq_len_q, seq_len_kv)


def test_multi_head_with_mask():
    """Test multi-head attention with causal mask"""
    batch_size, seq_len, d_model = 2, 4, 64
    num_heads = 8
    x = torch.randn(batch_size, seq_len, d_model)

    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))

    output, weights = multi_head_attention(x, x, x, num_heads, mask=mask)

    for h in range(num_heads):
        for i in range(seq_len):
            if i < seq_len - 1:
                assert torch.allclose(
                    weights[:, h, i, i+1:],
                    torch.zeros(batch_size, seq_len - i - 1),
                    atol=1e-6
                )


if __name__ == "__main__":
    print("Running Attention tests...")
    pytest.main([__file__, "-v"])
