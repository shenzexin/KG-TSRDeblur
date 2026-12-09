import torch
from kg_tsrdeblur.losses import restoration_loss


def test_bounded_recognition_domain_and_image_gradient():
    class DomainClassifier(torch.nn.Module):
        def forward(self,image):
            assert image.min()>=0 and image.max()<=1
            z=image.mean((1,2,3))
            return torch.stack([z,-z],dim=1)
    pred=torch.linspace(-.2,1.2,3*16*16).reshape(1,3,16,16).requires_grad_()
    _,terms=restoration_loss(pred,pred.detach(),DomainClassifier(),torch.tensor([1]),
                             lambda_c=.1,clamp_recognition=True)
    terms['recognition'].backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum()>0
