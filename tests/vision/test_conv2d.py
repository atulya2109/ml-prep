import pytest
import torch
import torch.nn.functional as F
from tensor_ops.vision import conv2d, conv2d_im2col


def test_single_channel_3x3():
    """Test basic 3x3 convolution on single channel"""
    input = torch.randn(1, 1, 5, 5)
    weight = torch.randn(1, 1, 3, 3)
    output = conv2d(input, weight)
    assert output.shape == (1, 1, 3, 3)


def test_multi_channel_input():
    """Test convolution with multiple input channels (e.g., RGB)"""
    batch_size = 2
    in_channels = 3
    out_channels = 16
    input = torch.randn(batch_size, in_channels, 8, 8)
    weight = torch.randn(out_channels, in_channels, 3, 3)
    output = conv2d(input, weight)
    assert output.shape == (batch_size, out_channels, 6, 6)


def test_stride_2():
    """Test convolution with stride=2"""
    input = torch.randn(1, 1, 8, 8)
    weight = torch.randn(1, 1, 3, 3)
    output = conv2d(input, weight, stride=2)
    assert output.shape == (1, 1, 3, 3)


def test_padding_1():
    """Test convolution with padding=1"""
    input = torch.randn(1, 1, 5, 5)
    weight = torch.randn(1, 1, 3, 3)
    output = conv2d(input, weight, padding=1)
    assert output.shape == (1, 1, 5, 5)


def test_with_bias():
    """Test convolution with bias"""
    input = torch.randn(1, 1, 5, 5)
    weight = torch.randn(2, 1, 3, 3)
    bias = torch.randn(2)
    output = conv2d(input, weight, bias=bias)
    assert output.shape == (1, 2, 3, 3)


def test_compare_with_pytorch():
    """Compare output with PyTorch's built-in conv2d"""
    input = torch.randn(2, 3, 8, 8)
    weight = torch.randn(16, 3, 3, 3)
    bias = torch.randn(16)

    output_custom = conv2d(input, weight, bias=bias, stride=1, padding=1)
    output_pytorch = F.conv2d(input, weight, bias=bias, stride=1, padding=1)

    assert torch.allclose(output_custom, output_pytorch, atol=1e-5)


def test_im2col_correctness():
    """Verify im2col implementation produces same results as naive"""
    input = torch.randn(2, 3, 32, 32)
    weight = torch.randn(16, 3, 3, 3)
    bias = torch.randn(16)

    output_naive = conv2d(input, weight, bias=bias, stride=2, padding=1)
    output_im2col = conv2d_im2col(input, weight, bias=bias, stride=2, padding=1)

    assert torch.allclose(output_naive, output_im2col, atol=1e-5)


def test_gradient_flow():
    """Test that gradients flow through convolution"""
    input = torch.randn(1, 3, 8, 8, requires_grad=True)
    weight = torch.randn(16, 3, 3, 3, requires_grad=True)
    bias = torch.randn(16, requires_grad=True)

    output = conv2d(input, weight, bias=bias)
    assert output.requires_grad

    loss = output.sum()
    loss.backward()

    assert input.grad is not None
    assert weight.grad is not None
    assert bias.grad is not None


if __name__ == "__main__":
    print("Running Conv2D tests...")
    pytest.main([__file__, "-v"])
