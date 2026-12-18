"""Grad-CAM (Selvaraju et al., 2017): which image regions drove the CNN's decision?"""
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        self._h = [layer.register_forward_hook(self._fwd), layer.register_full_backward_hook(self._bwd)]

    def _fwd(self, m, i, o):
        self.acts = o.detach()

    def _bwd(self, m, gi, go):
        self.grads = go[0].detach()

    def __call__(self, x, target_class=None):
        """x: (B,C,H,W). Returns heat maps (B,H,W) in [0,1] and the predicted classes."""
        self.model.eval()
        x = x.clone().requires_grad_(True)
        logits = self.model(x)
        cls = logits.argmax(1) if target_class is None else torch.full((len(x),), target_class, device=x.device)
        self.model.zero_grad()
        logits.gather(1, cls[:, None]).sum().backward()
        w = self.grads.mean((2, 3), keepdim=True)                 # channel importance = mean gradient
        cam = F.relu((w * self.acts).sum(1, keepdim=True))        # weighted sum of activation maps
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / (cam.amax((1, 2), keepdim=True) + 1e-8)
        return cam.detach().cpu().numpy(), cls.detach().cpu().numpy()

    def remove(self):
        for h in self._h:
            h.remove()
