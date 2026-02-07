import torch
import torch.nn.functional as F
from typing import Optional


def conv2d(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    stride: int = 1,
    padding: int = 0,
):
    """
    2D Convolution operation (core building block of CNNs).

    Applies a 2D convolution over an input image with a kernel/filter.

    Args:
        input: Input tensor of shape (batch_size, in_channels, height, width)
               or (in_channels, height, width) for single image
        weight: Convolution kernel of shape (out_channels, in_channels, kernel_height, kernel_width)
        bias: Optional bias tensor of shape (out_channels,)
        stride: int, stride of the convolution (same for height and width)
        padding: int, padding added to all sides of input

    Returns:
        torch.Tensor: Output tensor of shape (batch_size, out_channels, out_height, out_width)
                      or (out_channels, out_height, out_width) for single image

    Output dimensions:
        out_height = floor((height + 2*pad_h - kernel_h) / stride_h) + 1
        out_width = floor((width + 2*pad_w - kernel_w) / stride_w) + 1
    """
    if input.dim() == 3:
        input = input.unsqueeze(0)
        single_img = True
    else:
        single_img = False

    B, C_in, H_in, W_in = input.shape
    C_out, _, kH, kW = weight.shape

    H_out = (H_in + 2 * padding - kH) // stride + 1
    W_out = (W_in + 2 * padding - kW) // stride + 1

    input_pad = F.pad(input, (padding, padding, padding, padding))

    output = torch.zeros(
        (B, C_out, H_out, W_out),
        dtype=input.dtype,
        device=input.device
    )

    for h in range(H_out):
        for w in range(W_out):
            h_start = h * stride
            h_end = h_start + kH
            w_start = w * stride
            w_end = w_start + kW

            region = input_pad[:, :, h_start:h_end, w_start:w_end]

            for c in range(C_out):
                output[:, c, h, w] = (region * weight[c]).sum(dim=(1, 2, 3))

    if bias is not None:
        output += bias.view(1, C_out, 1, 1)

    if single_img:
        output = output.squeeze(0)

    return output


def conv2d_im2col(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    stride: int = 1,
    padding: int = 0
):
    """
    2D Convolution using im2col (image-to-column) method.

    This is an optimized implementation that converts convolution into matrix multiplication.
    Commonly used in deep learning frameworks for better performance.

    Args:
        Same as conv2d()

    Returns:
        Same as conv2d()

    Algorithm:
        1. Pad input if needed
        2. Use unfold() to extract all sliding windows into columns
        3. Reshape into matrix: (batch * out_h * out_w, in_ch * kh * kw)
        4. Reshape weight into matrix: (out_ch, in_ch * kh * kw)
        5. Multiply: col_matrix @ weight.T
        6. Reshape result back to (batch, out_ch, out_h, out_w)
        7. Add bias if provided

    This is typically 10-100x faster than naive nested loops!
    """
    if input.dim() == 3:
        input = input.unsqueeze(0)
        single_img = True
    else:
        single_img = False

    B, C_in, H_in, W_in = input.shape
    C_out, _, kH, kW = weight.shape

    inp_unf = F.unfold(input, (kH, kW), padding=padding, stride=stride)
    w_flat = weight.view(C_out, -1)

    out = w_flat @ inp_unf

    H_out = (H_in + 2 * padding - kH) // stride + 1
    W_out = (W_in + 2 * padding - kW) // stride + 1

    out = out.view(B, C_out, H_out, W_out)

    if bias is not None:
        out += bias.view(1, C_out, 1, 1)

    if single_img:
        out = out.squeeze(0)

    return out
