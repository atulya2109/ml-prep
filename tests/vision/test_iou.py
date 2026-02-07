import pytest
import torch
from tensor_ops.vision import calculate_iou


def test_perfect_overlap():
    """Test IoU when boxes are identical (should be 1.0)"""
    box1 = torch.tensor([0, 0, 10, 10], dtype=torch.float32)
    box2 = torch.tensor([0, 0, 10, 10], dtype=torch.float32)
    result = calculate_iou(box1, box2)
    assert torch.allclose(result, torch.tensor(1.0))


def test_no_overlap():
    """Test IoU when boxes don't overlap (should be 0.0)"""
    box1 = torch.tensor([0, 0, 10, 10], dtype=torch.float32)
    box2 = torch.tensor([20, 20, 30, 30], dtype=torch.float32)
    result = calculate_iou(box1, box2)
    assert torch.allclose(result, torch.tensor(0.0))


def test_partial_overlap():
    """Test IoU with partial overlap"""
    box1 = torch.tensor([0, 0, 10, 10], dtype=torch.float32)
    box2 = torch.tensor([5, 5, 15, 15], dtype=torch.float32)
    expected_iou = torch.tensor(25 / 175)
    result = calculate_iou(box1, box2)
    assert torch.allclose(result, expected_iou, atol=1e-6)


def test_one_box_inside_another():
    """Test IoU when one box is completely inside another"""
    box1 = torch.tensor([0, 0, 20, 20], dtype=torch.float32)
    box2 = torch.tensor([5, 5, 15, 15], dtype=torch.float32)
    expected_iou = torch.tensor(0.25)
    result = calculate_iou(box1, box2)
    assert torch.allclose(result, expected_iou, atol=1e-6)


def test_edge_touching():
    """Test IoU when boxes touch at edges (should be 0.0)"""
    box1 = torch.tensor([0, 0, 10, 10], dtype=torch.float32)
    box2 = torch.tensor([10, 0, 20, 10], dtype=torch.float32)
    result = calculate_iou(box1, box2)
    assert torch.allclose(result, torch.tensor(0.0))


def test_corner_touching():
    """Test IoU when boxes touch at corners (should be 0.0)"""
    box1 = torch.tensor([0, 0, 10, 10], dtype=torch.float32)
    box2 = torch.tensor([10, 10, 20, 20], dtype=torch.float32)
    result = calculate_iou(box1, box2)
    assert torch.allclose(result, torch.tensor(0.0))


def test_batched_iou():
    """Test IoU with batched boxes (NxM comparisons)"""
    boxes1 = torch.tensor(
        [[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]], dtype=torch.float32
    )
    boxes2 = torch.tensor([[0, 0, 10, 10], [25, 25, 35, 35]], dtype=torch.float32)

    result = calculate_iou(boxes1, boxes2)

    assert result.shape == (3, 2)
    assert torch.allclose(result[0, 0], torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(result[0, 1], torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(result[1, 0], torch.tensor(25 / 175), atol=1e-6)


def test_gradient_flow():
    """Test that gradients can flow through the IoU calculation"""
    box1 = torch.tensor([0., 0., 10., 10.], requires_grad=True)
    box2 = torch.tensor([5., 5., 15., 15.], requires_grad=False)

    result = calculate_iou(box1, box2)
    assert result.requires_grad

    result.backward()
    assert box1.grad is not None


if __name__ == "__main__":
    print("Running IoU tests...")
    pytest.main([__file__, "-v"])
