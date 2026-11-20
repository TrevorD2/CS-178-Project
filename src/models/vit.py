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


if __name__ == '__main__':
    x = torch.randn((10, 10, 64))

    enc = TransformerEncoderLayer(64, 4, 128, 0.1)

    print(res:=enc(x), res.shape)