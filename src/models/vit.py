import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, 
        Eq: int, Ek: int, Ev: int, 
        E_total: int, nheads: int, dout: int,
        dropout: float = 0.0
    ):
        super().__init__()
        
        assert E_total % nheads == 0
        self.nheads = nheads
        self.hdim = E_total // nheads

        self.dropout = dropout

        self.q_proj = nn.Linear(Eq, E_total)
        self.k_proj = nn.Linear(Ek, E_total)
        self.v_proj = nn.Linear(Ev, E_total)
        self.out = nn.Linear(E_total, dout)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        query = self.q_proj(query)
        key = self.k_proj(key)
        value = self.v_proj(value)

        query = query.unflatten(-1, [self.nheads, self.hdim]).transpose(1, 2)
        key = key.unflatten(-1, [self.nheads, self.hdim]).transpose(1, 2)
        value = value.unflatten(-1, [self.nheads, self.hdim]).transpose(1, 2)

        sdpa = F.scaled_dot_product_attention(
            query, key, value,
            dropout_p=self.dropout if self.training else 0.0 # since sdpa is function not module, adapt dropout here
        )

        sdpa = sdpa.transpose(1, 2).flatten(-2)

        return self.out(sdpa)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()

        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.w1(x)) * self.w3(x)
        out = self.w2(hidden)
        return out

class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nheads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()

        self.mha = MultiHeadAttention(
            Eq=d_model, 
            Ek=d_model,
            Ev=d_model, 
            E_total=d_model, 
            nheads=nheads, 
            dout=d_model, 
            dropout=dropout
        )

        self.norm1 = nn.RMSNorm(d_model)
        self.norm2 = nn.RMSNorm(d_model)

        self.ff = FeedForward(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.dropout(self.mha(h, h, h))

        h = self.norm2(x)
        out = x + self.dropout(self.ff(h))

        return out

class PatchEmbedding(nn.Module):
    def __init__(self, patch_size: int, d_embed: int, img_dims: tuple[int, int, int], dropout: float = 0.0):
        super().__init__()
        assert img_dims[0] % patch_size == 0
        assert img_dims[1] % patch_size == 0

        self.patch_size = patch_size

        num_patches = (img_dims[0] * img_dims[1]) // (patch_size * patch_size)
        channels = img_dims[2]
        
        self.patch_embed = nn.Linear(patch_size*patch_size*channels, d_embed)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_embed) * 0.02)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        p = self.patch_size

        x = x.reshape(B, H // p, p, W // p, p, C)
        x = x.permute(0, 1, 3, 2, 4, 5) # (B, H/p, W/p, p, p, C)
        x = x.reshape(B, -1, p * p * C) # (B, N, p*p*C)

        embed = self.patch_embed(x)

        return self.dropout(embed + self.pos_embed)

class ViT(nn.Module):
    def __init__(self,
        num_classes: int, d_model: int,  num_layers: int, nheads: int, d_ff: int,
        patch_size: int, img_dims: tuple[int, int, int], dropout: float = 0.0
    ):
        super().__init__()
        self.embed = PatchEmbedding(patch_size, d_model, img_dims)

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, nheads, d_ff, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.RMSNorm(d_model)

        self.out = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Expects tensor of shape (N, H, W, C)"""
        x = self.embed(x)

        for l in self.layers:
            x = l(x)

        x = self.norm(x).mean(dim=1)
        return F.softmax(self.out(x), dim=-1)

if __name__ == '__main__':
    x = torch.randn((10, 32, 32, 3))

    vit = ViT(10, 64, 4, 4, 128, 4, x[0].shape, 0.1)

    res = vit(x)

    print(res, res.shape)
    print(sum(res[0]))