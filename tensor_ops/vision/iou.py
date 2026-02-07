import torch


def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.

    Args:
        box1: PyTorch tensor of shape (4,) or (N, 4) where each box is [x1, y1, x2, y2]
              (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner
        box2: PyTorch tensor of shape (4,) or (M, 4) where each box is [x1, y1, x2, y2]

    Returns:
        torch.Tensor: IoU score(s) between 0 and 1
                      - If both inputs are (4,), returns scalar tensor
                      - If box1 is (N, 4) and box2 is (M, 4), returns (N, M) tensor
                      - If box1 is (N, 4) and box2 is (4,), returns (N,) tensor
                      - If box1 is (4,) and box2 is (M, 4), returns (M,) tensor

    Formula:
        IoU = Area of Intersection / Area of Union
        Area of Union = Area(box1) + Area(box2) - Area of Intersection
    """
    if box1.dim() == 1:
        box1 = box1.unsqueeze(0)
    if box2.dim() == 1:
        box2 = box2.unsqueeze(0)

    box1 = box1.unsqueeze(1)
    box2 = box2.unsqueeze(0)

    inter_x1 = torch.maximum(box1[..., 0], box2[..., 0])
    inter_y1 = torch.maximum(box1[..., 1], box2[..., 1])
    inter_x2 = torch.minimum(box1[..., 2], box2[..., 2])
    inter_y2 = torch.minimum(box1[..., 3], box2[..., 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter_area = inter_w * inter_h

    area1 = (box1[..., 2] - box1[..., 0]) * (box1[..., 3] - box1[..., 1])
    area2 = (box2[..., 2] - box2[..., 0]) * (box2[..., 3] - box2[..., 1])

    union_area = area1 + area2 - inter_area

    iou = inter_area / union_area

    return iou.squeeze()
