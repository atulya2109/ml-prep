import pytest
import torch
import torch.nn.functional as F
from tensor_ops.nn import focal_loss, binary_focal_loss


def test_binary_classification():
    """Test focal loss with binary classification"""
    inputs = torch.randn(10, 2)
    targets = torch.randint(0, 2, (10,))
    loss = focal_loss(inputs, targets)
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0
    assert loss >= 0


def test_multi_class():
    """Test focal loss with multi-class classification"""
    batch_size = 32
    num_classes = 10
    inputs = torch.randn(batch_size, num_classes)
    targets = torch.randint(0, num_classes, (batch_size,))
    loss = focal_loss(inputs, targets)
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0
    assert loss >= 0


def test_reduction_none():
    """Test reduction='none' returns per-sample losses"""
    batch_size = 25
    inputs = torch.randn(batch_size, 10)
    targets = torch.randint(0, 10, (batch_size,))
    loss = focal_loss(inputs, targets, reduction='none')
    assert loss.shape == (batch_size,)
    assert (loss >= 0).all()


def test_reduction_mean():
    """Test reduction='mean' returns scalar mean"""
    inputs = torch.randn(20, 5)
    targets = torch.randint(0, 5, (20,))
    loss_mean = focal_loss(inputs, targets, reduction='mean')
    loss_none = focal_loss(inputs, targets, reduction='none')
    assert torch.allclose(loss_mean, loss_none.mean(), atol=1e-5)


def test_reduction_sum():
    """Test reduction='sum' returns sum of losses"""
    inputs = torch.randn(20, 5)
    targets = torch.randint(0, 5, (20,))
    loss_sum = focal_loss(inputs, targets, reduction='sum')
    loss_none = focal_loss(inputs, targets, reduction='none')
    assert torch.allclose(loss_sum, loss_none.sum(), atol=1e-5)


def test_gamma_zero_equals_cross_entropy():
    """Test that gamma=0 gives standard cross-entropy"""
    inputs = torch.randn(50, 10)
    targets = torch.randint(0, 10, (50,))
    focal = focal_loss(inputs, targets, alpha=1.0, gamma=0.0, reduction='mean')
    ce = F.cross_entropy(inputs, targets, reduction='mean')
    assert torch.allclose(focal, ce, atol=1e-5)


def test_easy_examples_low_loss():
    """Test that well-classified examples have lower loss"""
    num_classes = 5
    easy_logits = torch.zeros(1, num_classes)
    easy_logits[0, 2] = 10.0
    easy_target = torch.tensor([2])

    hard_logits = torch.zeros(1, num_classes)
    hard_logits[0, 2] = 0.1
    hard_target = torch.tensor([2])

    loss_easy = focal_loss(easy_logits, easy_target, gamma=2.0, reduction='mean')
    loss_hard = focal_loss(hard_logits, hard_target, gamma=2.0, reduction='mean')

    assert loss_hard > loss_easy


def test_gradient_flow():
    """Test that gradients flow through focal loss"""
    inputs = torch.randn(20, 10, requires_grad=True)
    targets = torch.randint(0, 10, (20,))
    loss = focal_loss(inputs, targets)
    assert loss.requires_grad
    loss.backward()
    assert inputs.grad is not None
    assert not torch.isnan(inputs.grad).any()


def test_binary_focal_loss_basic():
    """Test basic binary focal loss"""
    inputs = torch.randn(50)
    targets = torch.randint(0, 2, (50,))
    loss = binary_focal_loss(inputs, targets)
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0
    assert loss >= 0


def test_binary_focal_loss_reductions():
    """Test binary focal loss with different reductions"""
    inputs = torch.randn(30)
    targets = torch.randint(0, 2, (30,))
    loss_mean = binary_focal_loss(inputs, targets, reduction='mean')
    loss_sum = binary_focal_loss(inputs, targets, reduction='sum')
    loss_none = binary_focal_loss(inputs, targets, reduction='none')
    assert loss_mean.ndim == 0
    assert loss_sum.ndim == 0
    assert loss_none.shape == (30,)
    assert torch.allclose(loss_mean, loss_none.mean(), atol=1e-5)
    assert torch.allclose(loss_sum, loss_none.sum(), atol=1e-5)


if __name__ == "__main__":
    print("Running Focal Loss tests...")
    pytest.main([__file__, "-v"])
