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
            dropout_p=self.dropout if self.training else 0.0
        )

        sdpa = sdpa.transpose(1, 2).flatten(-2)

        return self.out(sdpa)


if __name__ == '__main__':
    q = torch.zeros((10, 10, 64))
    k = torch.zeros((10, 24, 64))
    v = torch.zeros((10, 24, 32))

    mha = MultiHeadAttention(64, 64, 32, 64, 8, 128, 0.1)

    print(x:=mha(q, k, v), x.shape)