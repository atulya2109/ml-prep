import torch
from .iou import calculate_iou


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float):
    """
    Non-Maximum Suppression (NMS) for object detection.

    Filters out overlapping bounding boxes, keeping only the ones with highest scores.

    Args:
        boxes: PyTorch tensor of shape (N, 4) where each box is [x1, y1, x2, y2]
               (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner
        scores: PyTorch tensor of shape (N,) containing confidence scores for each box
        iou_threshold: float, boxes with IoU >= threshold are suppressed (typical: 0.5)

    Returns:
        torch.Tensor: Indices of boxes to keep, shape (K,) where K <= N
                      Indices are sorted by score (highest first)

    Algorithm:
        1. Sort boxes by score in descending order
        2. Pick the box with highest score and add to keep list
        3. Remove all remaining boxes that have IoU >= threshold with the picked box
        4. Repeat until no boxes remain

    Example:
        >>> boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]])
        >>> scores = torch.tensor([0.9, 0.8, 0.95])
        >>> keep = nms(boxes, scores, iou_threshold=0.5)
        >>> print(keep)  # tensor([2, 0]) - keeps box 2 (highest score) and box 0
    """
    order = scores.argsort(descending=True)
    keep = []

    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)

        if order.numel() == 1:
            break

        remaining = order[1:]

        iou = calculate_iou(boxes[i], boxes[remaining])
        mask = iou < iou_threshold
        order = remaining[mask]

    return torch.tensor(keep)
