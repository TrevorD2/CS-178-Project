import torch
import torch.nn as nn

from .vit import ViT
from .resnet import ResNetBackbone, get_resnet_out_dims


class R_ViT(nn.Module):
    def __init__(self,
        num_classes: int, d_model: int,  num_vit_layers: int, nheads: int, d_ff: int,
        out_channels: int, kernel_size: int, img_dims: tuple[int, int, int], num_resnet_layers: int, dropout: float = 0.0
    ):
        super().__init__()
        self.resnet = ResNetBackbone(img_dims[-1], out_channels, kernel_size, num_resnet_layers)

        resnet_out_shape = get_resnet_out_dims(self.resnet, torch.Size([1, *img_dims]))
        self.vit = ViT(
            num_classes=num_classes,
            d_model=d_model,
            num_layers=num_vit_layers,
            nheads=nheads,
            d_ff=d_ff,
            patch_size=1,
            img_dims=resnet_out_shape[1:],
            dropout=dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnet(x)

        return self.vit(x)


if __name__ == '__main__':
    x = torch.randn((10, 32, 32, 3))

    rvit = R_ViT(10, 64, 4, 4, 128, 32, 3, x[0].shape, 4, 0.1)

    res = rvit(x)

    print(res, res.shape)
    print(sum(res[0]))
