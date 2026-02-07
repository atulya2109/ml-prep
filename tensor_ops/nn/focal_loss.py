import torch
import torch.nn.functional as F


def focal_loss(inputs, targets, alpha=0.25, gamma=2.0, reduction='mean'):
    """
    Focal Loss for addressing class imbalance in object detection.

    Introduced in "Focal Loss for Dense Object Detection" (RetinaNet paper).
    Reduces relative loss for well-classified examples, focusing on hard examples.

    Args:
        inputs: Predicted logits of shape (N, C) for multi-class
                or (N,) for binary classification
                where N is batch size, C is number of classes
        targets: Ground truth labels of shape (N,)
                 - For multi-class: integer class indices [0, C-1]
                 - For binary: 0 or 1
        alpha: Weighting factor in [0, 1] to balance positive/negative examples
               - For binary: alpha for class 1, (1-alpha) for class 0
               - For multi-class: can be a scalar or tensor of shape (C,)
               Default: 0.25
        gamma: Focusing parameter >= 0. Higher gamma increases focus on hard examples.
               - gamma=0: equivalent to standard cross-entropy
               - gamma=2: typical default (from paper)
               Default: 2.0
        reduction: Specifies the reduction to apply to output:
                   - 'none': no reduction, return loss per sample
                   - 'mean': mean of losses
                   - 'sum': sum of losses
                   Default: 'mean'

    Returns:
        torch.Tensor: Focal loss value
                      - scalar if reduction is 'mean' or 'sum'
                      - shape (N,) if reduction is 'none'

    Formula:
        FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

        where:
        - p_t is the probability of the true class
        - (1 - p_t)^γ is the modulating factor (reduces loss for easy examples)
        - α_t is the weighting factor

    Example:
        >>> # Binary classification
        >>> inputs = torch.randn(10, 2)  # logits for 10 samples, 2 classes
        >>> targets = torch.randint(0, 2, (10,))  # binary labels
        >>> loss = focal_loss(inputs, targets)

        >>> # Multi-class classification
        >>> inputs = torch.randn(32, 10)  # 32 samples, 10 classes
        >>> targets = torch.randint(0, 10, (32,))
        >>> loss = focal_loss(inputs, targets, alpha=0.25, gamma=2.0)
    """
    # TODO: Implement focal loss
    # Hints:
    # 1. Convert logits to probabilities using softmax (or sigmoid for binary)
    # 2. Get the probability of the true class (p_t)
    # 3. Calculate the modulating factor: (1 - p_t)^gamma
    # 4. Calculate the focal term: -alpha * (1 - p_t)^gamma * log(p_t)
    # 5. Apply reduction (mean, sum, or none)
    #
    # Steps:
    # - Use F.softmax() or F.sigmoid() to get probabilities
    # - Use F.cross_entropy() or F.nll_loss() for the log(p_t) part
    # - Gather the probabilities for true classes using torch.gather()
    # - Apply the modulating factor (1 - p_t)^gamma
    # - Multiply by alpha weighting
    # - Apply reduction
    #
    # Tips:
    # - Can use F.cross_entropy with reduction='none' to get per-sample loss
    # - Then multiply by the modulating factor
    # - Be careful with numerical stability (use log_softmax)

    pass


def binary_focal_loss(inputs, targets, alpha=0.25, gamma=2.0, reduction='mean'):
    """
    Focal Loss for binary classification (specialized version).

    More efficient implementation for binary case.

    Args:
        inputs: Predicted logits of shape (N,) or (N, 1)
        targets: Ground truth labels of shape (N,) with values 0 or 1
        alpha: Weight for positive class (class 1)
               Weight for class 0 will be (1 - alpha)
        gamma: Focusing parameter
        reduction: 'none', 'mean', or 'sum'

    Returns:
        torch.Tensor: Binary focal loss

    Formula (for binary case):
        FL(p) = -α * (1-p)^γ * log(p)           if y = 1
        FL(p) = -(1-α) * p^γ * log(1-p)         if y = 0

    Example:
        >>> inputs = torch.randn(100)  # logits
        >>> targets = torch.randint(0, 2, (100,))
        >>> loss = binary_focal_loss(inputs, targets)
    """
    # TODO: Implement binary focal loss
    # Hints:
    # 1. Apply sigmoid to get probabilities
    # 2. Calculate p_t: p if target=1, (1-p) if target=0
    # 3. Calculate alpha_t: alpha if target=1, (1-alpha) if target=0
    # 4. Apply focal loss formula
    # 5. Apply reduction

    pass
