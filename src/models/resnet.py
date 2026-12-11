import torch
import torch.nn as nn
import torch.nn.functional as F

def get_resnet_out_dims(resnet, img_dims):
    x = torch.zeros(img_dims)
    
    resnet.eval()
    with torch.no_grad():
        y = resnet(x)
    
    return y.shape


class BasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        i = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))

        return x + i


class ResNetBackbone(nn.Module):
    """ResNet backbone, only stack of simple ResNet blocks, no fully connected layers"""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, num_layers: int):
        super().__init__()


        self.stem = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)

        self.layers = nn.ModuleList([
            BasicBlock(out_channels, out_channels, kernel_size)
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Expects tensor of shape (N, H, W, C)"""
        x = x.permute(0, 3, 1, 2)

        x = self.stem(x)

        for l in self.layers:
            x = l(x)

        # permute back to (N, H, W, C)
        return x.permute(0, 2, 3, 1)

class ResNet(nn.Module):
    def __init__(self, 
                 in_channels: int, out_channels: int, kernel_size: int, 
                 num_layers: int, num_classes: int
    ):
        super().__init__()
        self.head = nn.Linear(out_channels, num_classes)
        self.backbone = ResNetBackbone(
                in_channels, 
                out_channels,
                kernel_size,
                num_layers
            )

    def forward(self, images: nn.Module):
        features = self.backbone(images)
        pooled = features.mean(dim=(1,2)) # mean over height and width
        return self.head(pooled)
