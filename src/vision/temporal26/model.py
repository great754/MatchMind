"""M26 15-channel soccer heatmap detector, unavailable to serving by design."""
from __future__ import annotations
from pathlib import Path

ARCHITECTURE = 'm26-past-only-rgb-motion-resnet18-fpn64-centre-offset-size-v1'


def build_model(imagenet_path: str | Path | None = None):
    """Create a detector lazily; importing M26 needs neither torch nor weights."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torchvision.models import resnet18
    backbone = resnet18(weights=None)
    if imagenet_path is not None:
        backbone.load_state_dict(torch.load(Path(imagenet_path), map_location='cpu', weights_only=True), strict=True)
    original = backbone.conv1.weight.detach().clone()
    backbone.conv1 = nn.Conv2d(15, 64, 7, stride=2, padding=3, bias=False)
    with torch.no_grad():
        # RGB temporal groups inherit ImageNet initialization; the two motion
        # groups start at zero so their effect is learned from human labels.
        backbone.conv1.weight.zero_(); backbone.conv1.weight[:, :9] = original.repeat(1, 3, 1, 1) / 3

    class M26Net(nn.Module):
        def __init__(self):
            super().__init__(); self.backbone = backbone
            self.lateral = nn.ModuleList([nn.Conv2d(ch, 64, 1) for ch in (64,128,256,512)])
            self.refine = nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.ReLU())
            def head(channels, bias=0.): return nn.Sequential(nn.Conv2d(64,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,channels,1))
            self.heatmap, self.offset, self.size = head(1,-4.6), head(2), head(2)
        def forward(self, images):
            if images.ndim != 4 or images.shape[1] != 15: raise ValueError('M26 requires t-2,t-1,t RGB and two past-only motion groups')
            b=self.backbone; x=b.maxpool(b.relu(b.bn1(b.conv1(images)))); levels=[]
            for layer in (b.layer1,b.layer2,b.layer3,b.layer4): x=layer(x); levels.append(x)
            p=self.lateral[-1](levels[-1])
            for i in (2,1,0): p=self.lateral[i](levels[i])+F.interpolate(p,size=levels[i].shape[-2:],mode='nearest')
            p=self.refine(p); return {'heatmap':self.heatmap(p),'offset':self.offset(p),'size':self.size(p)}
    return M26Net()
