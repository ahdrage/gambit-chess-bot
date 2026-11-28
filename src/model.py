"""Square-token transformer with a from x to attention policy head and a WDL value head."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from encoding import N_POLICY


def unpack_batch(board_u8, castle, ep, hmc):
    """board_u8 (B,32) uint8 nibbles -> (B,64) long piece codes; returns piece codes and global features."""
    b = board_u8.long()
    sq = torch.stack([b & 15, b >> 4], dim=2).reshape(b.shape[0], 64)
    c = castle.long()
    cbits = torch.stack([(c >> i) & 1 for i in range(4)], dim=1).float()
    hm = (hmc.float() / 100.0).clamp(max=2.0).unsqueeze(1)
    return sq, torch.cat([cbits, hm], dim=1), ep.long()


class Block(nn.Module):
    def __init__(self, d, heads, ffn_mult=4, dropout=0.0, attn_bias=False):
        super().__init__()
        # optional learned bias for every (query square, key square) pair and head: board geometry
        self.bias = nn.Parameter(torch.zeros(1, heads, 64, 64)) if attn_bias else None
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Linear(ffn_mult * d, d))
        self.heads = heads
        self.dropout = dropout

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        mask = self.bias.to(q.dtype) if self.bias is not None else None
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.ff(self.ln2(x))


class ChessNet(nn.Module):
    def __init__(self, d=256, layers=8, heads=8, ffn_mult=4, attn_bias=False):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, heads=heads, ffn_mult=ffn_mult, attn_bias=attn_bias)
        self.piece = nn.Embedding(13, d)
        self.square = nn.Parameter(torch.randn(64, d) * 0.02)
        self.glob = nn.Linear(5, d)
        self.ep = nn.Embedding(9, d)  # added to the 3rd-rank target square of en passant (opponent's pawn passed it)
        self.blocks = nn.ModuleList([Block(d, heads, ffn_mult, attn_bias=attn_bias) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        # policy: bilinear from/to
        self.pq = nn.Linear(d, d)
        self.pk = nn.Linear(d, d)
        self.promo = nn.Linear(d, 9)  # from 7th-rank squares: 3 directions x 3 pieces
        # value: WDL from side to move
        self.v = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, board_u8, castle, ep, hmc):
        sq, g, epf = unpack_batch(board_u8, castle, ep, hmc)
        B = sq.shape[0]
        x = self.piece(sq) + self.square + self.glob(g).unsqueeze(1)
        # en passant target square is on rank 6 (index 40 + file) from the mover's view
        ep_mask = epf < 8
        ep_sq = (40 + epf.clamp(max=7))
        ep_add = torch.zeros_like(x)
        ep_add[torch.arange(B, device=x.device), ep_sq] = self.ep(epf) * ep_mask.unsqueeze(1).to(x.dtype)
        x = x + ep_add
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x)
        q, k = self.pq(x), self.pk(x)
        ft = torch.einsum("bfd,btd->bft", q, k) / math.sqrt(q.shape[-1])  # (B,64,64)
        promo = self.promo(x[:, 48:56])  # (B,8,9) -> index (file*3+dir)*3+piece
        logits = torch.cat([ft.reshape(B, 4096), promo.reshape(B, 72)], dim=1)
        value = self.v(x.mean(dim=1))
        return logits, value


def build(cfg):
    return ChessNet(**cfg)


assert N_POLICY == 4168
