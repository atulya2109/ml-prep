import pytest
import torch
from tensor_ops.vision import nms


def test_no_boxes():
    """Test NMS with empty input"""
    boxes = torch.empty((0, 4), dtype=torch.float32)
    scores = torch.empty((0,), dtype=torch.float32)
    result = nms(boxes, scores, iou_threshold=0.5)
    assert result.shape == (0,)


def test_single_box():
    """Test NMS with single box (should keep it)"""
    boxes = torch.tensor([[0, 0, 10, 10]], dtype=torch.float32)
    scores = torch.tensor([0.9], dtype=torch.float32)
    result = nms(boxes, scores, iou_threshold=0.5)
    assert result.shape == (1,)
    assert result[0] == 0


def test_no_overlap():
    """Test NMS with non-overlapping boxes (should keep all)"""
    boxes = torch.tensor([
        [0, 0, 10, 10],
        [20, 20, 30, 30],
        [40, 40, 50, 50]
    ], dtype=torch.float32)
    scores = torch.tensor([0.9, 0.8, 0.7], dtype=torch.float32)
    result = nms(boxes, scores, iou_threshold=0.5)
    assert result.shape == (3,)
    assert torch.equal(result, torch.tensor([0, 1, 2]))


def test_complete_overlap():
    """Test NMS with identical boxes (should keep highest score only)"""
    boxes = torch.tensor([
        [0, 0, 10, 10],
        [0, 0, 10, 10],
        [0, 0, 10, 10]
    ], dtype=torch.float32)
    scores = torch.tensor([0.7, 0.9, 0.8], dtype=torch.float32)
    result = nms(boxes, scores, iou_threshold=0.5)
    assert result.shape == (1,)
    assert result[0] == 1


def test_partial_overlap():
    """Test NMS with partially overlapping boxes"""
    boxes = torch.tensor([
        [0, 0, 10, 10],
        [5, 5, 15, 15],
        [20, 20, 30, 30]
    ], dtype=torch.float32)
    scores = torch.tensor([0.9, 0.8, 0.85], dtype=torch.float32)
    result = nms(boxes, scores, iou_threshold=0.1)
    assert result.shape == (2,)
    assert 0 in result
    assert 2 in result


def test_score_ordering():
    """Test that boxes are processed in score order"""
    boxes = torch.tensor([
        [0, 0, 10, 10],
        [1, 1, 11, 11],
        [20, 20, 30, 30]
    ], dtype=torch.float32)
    scores = torch.tensor([0.5, 0.9, 0.7], dtype=torch.float32)
    result = nms(boxes, scores, iou_threshold=0.3)

    assert 1 in result
    assert 2 in result
    assert result[0] == 1
    assert result[1] == 2


if __name__ == "__main__":
    print("Running NMS tests...")
    pytest.main([__file__, "-v"])
