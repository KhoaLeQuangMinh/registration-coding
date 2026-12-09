"""Clean PyTorch 2.x reimplementation of the surface-only PIVOTS-style multi-scale deformation decoder (MODEL_PLAN.md §4.5).

Architecture summary:
  - Inputs: 2,500 preop surface points (xyz + outward normal) and 1,024 intraop cloud points (xyz), both in CT frame (m).
  - Preprocessor: sinusoidal PE at 8 frequencies [2e-2, 2e-1, 2, 4, 8, 16, 32, 64] + mutual closest cross-distance -> 50 ch.
  - Shared Encoder (Down): deterministic FPS pyramid (2500/1024 -> 239 -> 144 -> 92 -> 35 -> 8) with EdgeConv (k=35).
  - Intraop propagation: local attention down the cloud pyramid to [50, 60, 80, 110, 150, 200] channels.
  - Decoder (Up, levels 0..5 = coarsest..finest):
      upsample preop (for l > 0) -> I2P cross-attention -> P2I cross-attention -> displacement head d_hat^(l).
  - Output assembly: finest-level d_hat (2,500, 3) + helper to interpolate to 8,192 or full mesh via k-NN IDW.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.data.cleaning import farthest_point_sample_torch, interpolate_idw

DEFAULT_FREQS: tuple[float, ...] = (2e-2, 2e-1, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
DEFAULT_PYRAMID_POINTS: tuple[int, ...] = (8, 35, 92, 144, 239)       # levels 0..4 (level 5 = full N_p / N_c)
DEFAULT_LEVEL_FEATURES: tuple[int, ...] = (200, 150, 110, 80, 60, 50) # levels 0..5 (coarsest -> finest)


def gather_points(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather points along dim=1: x (B, N, C), idx (B, M) -> (B, M, C)."""
    c = x.shape[-1]
    return torch.gather(x, dim=1, index=idx.unsqueeze(-1).expand(-1, -1, c))


def knn_indices(src_xyz: torch.Tensor, qry_xyz: torch.Tensor, k: int) -> torch.Tensor:
    """Return (B, N_q, k_eff) indices of nearest points in `src_xyz` for each query in `qry_xyz`."""
    k_eff = min(k, src_xyz.shape[1])
    dists = torch.cdist(qry_xyz, src_xyz)                              # (B, N_q, N_s)
    _, idx = torch.topk(dists, k=k_eff, dim=-1, largest=False)
    return idx


def gather_neighbors(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather k neighbours: src (B, N_s, C), idx (B, N_q, k) -> (B, N_q, k, C)."""
    b, n_q, k = idx.shape
    c = src.shape[-1]
    flat_idx = idx.reshape(b, n_q * k).unsqueeze(-1).expand(-1, -1, c)
    return torch.gather(src, dim=1, index=flat_idx).reshape(b, n_q, k, c)


class SinusoidalPE(nn.Module):
    """Multi-frequency sin/cos positional encoding of 3D coordinates."""

    def __init__(self, freqs: Sequence[float] = DEFAULT_FREQS):
        super().__init__()
        self.register_buffer("freqs", torch.tensor(list(freqs), dtype=torch.float32) * math.pi)
        self.out_dim = 3 * 2 * len(freqs)

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        # xyz: (..., 3) -> (..., 3 * 2 * F)
        scaled = xyz.unsqueeze(-1) * self.freqs                        # (..., 3, F)
        enc = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)
        return enc.reshape(*xyz.shape[:-1], self.out_dim)


class EdgeConvBlock(nn.Module):
    """Local DGCNN-style edge convolution from source neighbours onto downsampled query points."""

    def __init__(self, in_dim: int, out_dim: int, k: int = 35):
        super().__init__()
        self.k = int(k)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim * 2 + 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, src_xyz: torch.Tensor, src_feat: torch.Tensor,
                qry_xyz: torch.Tensor, qry_feat: torch.Tensor) -> torch.Tensor:
        idx = knn_indices(src_xyz, qry_xyz, self.k)                    # (B, N_q, k)
        nb_xyz = gather_neighbors(src_xyz, idx)                        # (B, N_q, k, 3)
        nb_feat = gather_neighbors(src_feat, idx)                      # (B, N_q, k, C)
        rel_xyz = nb_xyz - qry_xyz.unsqueeze(2)                        # (B, N_q, k, 3)
        q_exp = qry_feat.unsqueeze(2).expand_as(nb_feat)
        edge = torch.cat([q_exp, nb_feat - q_exp, rel_xyz], dim=-1)    # (B, N_q, k, 2C+3)
        return self.mlp(edge).max(dim=2).values                        # (B, N_q, out_dim)


class LocalAdditiveCrossAttention(nn.Module):
    """Multi-head local additive cross-attention over k nearest neighbours (PIVOTS MultiRegionAttention).

    Each query attends to its `k` nearest value points using relative coordinates, absolute coordinates,
    and query/value features with additive attention scoring.
    """

    def __init__(self, qry_dim: int, val_dim: int, out_dim: int,
                 embed_dim: int = 29, n_heads: int = 4, k: int = 35, pe_dim: int = 48):
        super().__init__()
        self.k = int(k)
        self.n_heads = int(n_heads)
        self.embed_dim = int(embed_dim)
        head_total = self.n_heads * self.embed_dim

        # Query & Key/Value inputs include raw xyz + sinusoidal PE + features; Key/Value also get relative xyz
        q_in = qry_dim + 3 + pe_dim
        kv_in = val_dim + 3 + pe_dim + 3 + qry_dim

        self.q_proj = nn.Linear(q_in, head_total)
        self.k_proj = nn.Linear(kv_in, head_total)
        self.v_proj = nn.Linear(kv_in, head_total)
        self.score_vec = nn.Parameter(torch.empty(self.n_heads, self.embed_dim))
        nn.init.xavier_uniform_(self.score_vec)

        self.out_proj = nn.Sequential(
            nn.Linear(head_total, out_dim),
            nn.LayerNorm(out_dim),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.skip = nn.Linear(qry_dim, out_dim) if qry_dim != out_dim else nn.Identity()

    def forward(self, val_xyz: torch.Tensor, val_pe: torch.Tensor, val_feat: torch.Tensor,
                qry_xyz: torch.Tensor, qry_pe: torch.Tensor, qry_feat: torch.Tensor) -> torch.Tensor:
        b, n_q, _ = qry_xyz.shape
        idx = knn_indices(val_xyz, qry_xyz, self.k)                    # (B, N_q, k)
        k_eff = idx.shape[-1]

        nb_xyz = gather_neighbors(val_xyz, idx)                        # (B, N_q, k, 3)
        nb_pe = gather_neighbors(val_pe, idx)                          # (B, N_q, k, pe_dim)
        nb_feat = gather_neighbors(val_feat, idx)                      # (B, N_q, k, val_dim)
        rel_xyz = nb_xyz - qry_xyz.unsqueeze(2)                        # (B, N_q, k, 3)

        q_exp = qry_feat.unsqueeze(2).expand(b, n_q, k_eff, -1)
        kv_in = torch.cat([nb_feat, nb_xyz, nb_pe, rel_xyz, q_exp], dim=-1)
        q_in = torch.cat([qry_feat, qry_xyz, qry_pe], dim=-1)

        q = self.q_proj(q_in).view(b, n_q, 1, self.n_heads, self.embed_dim)
        k_t = self.k_proj(kv_in).view(b, n_q, k_eff, self.n_heads, self.embed_dim)
        v = self.v_proj(kv_in).view(b, n_q, k_eff, self.n_heads, self.embed_dim)

        # Additive attention: score = v_a^T tanh(Q + K)
        energy = torch.tanh(q + k_t)                                   # (B, N_q, k, H, E)
        logits = (energy * self.score_vec.view(1, 1, 1, self.n_heads, self.embed_dim)).sum(dim=-1)
        attn = F.softmax(logits, dim=2)                                # (B, N_q, k, H)
        agg = (attn.unsqueeze(-1) * v).sum(dim=2).reshape(b, n_q, self.n_heads * self.embed_dim)
        return self.out_proj(agg) + self.skip(qry_feat)


class PivotsSurfaceDecoder(nn.Module):
    """Surface-only multi-scale bidirectional cross-attention deformation decoder (MODEL_PLAN.md §4.5)."""

    def __init__(
        self,
        preprocess_dim: int = 50,
        level_features: Sequence[int] = DEFAULT_LEVEL_FEATURES,
        pyramid_points: Sequence[int] = DEFAULT_PYRAMID_POINTS,
        embed_dim: int = 29,
        n_heads: int = 4,
        k_neighbors: int = 35,
        enc_freqs: Sequence[float] = DEFAULT_FREQS,
    ):
        super().__init__()
        assert len(level_features) == len(pyramid_points) + 1
        self.preprocess_dim = int(preprocess_dim)
        self.level_features = tuple(int(c) for c in level_features)    # [200, 150, 110, 80, 60, 50]
        self.pyramid_points = tuple(int(n) for n in pyramid_points)    # [8, 35, 92, 144, 239]
        self.n_levels = len(self.level_features)                       # 6 (0=coarsest .. 5=finest)
        self.k_neighbors = int(k_neighbors)

        self.pe = SinusoidalPE(enc_freqs)
        pe_dim = self.pe.out_dim                                       # 48

        # Preprocessors: [xyz (3), pe (48), cross_dist (1), (normals (3) for preop)] -> 50
        self.preop_in = nn.Sequential(
            nn.Linear(3 + pe_dim + 1 + 3, self.preprocess_dim),
            nn.LayerNorm(self.preprocess_dim),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.cloud_in = nn.Sequential(
            nn.Linear(3 + pe_dim + 1, self.preprocess_dim),
            nn.LayerNorm(self.preprocess_dim),
            nn.LeakyReLU(0.1, inplace=True),
        )

        # Shared EdgeConv encoder down the 5 FPS steps (levels 4, 3, 2, 1, 0)
        self.encoder = nn.ModuleList([
            EdgeConvBlock(self.preprocess_dim, self.preprocess_dim, k=self.k_neighbors)
            for _ in range(self.n_levels - 1)
        ])

        # Intraop propagation down the cloud pyramid: level 5 (50) -> 4 (60) -> 3 (80) -> 2 (110) -> 1 (150) -> 0 (200)
        self.cloud_proj_finest = nn.Sequential(
            nn.Linear(self.preprocess_dim, self.level_features[-1]),
            nn.LayerNorm(self.level_features[-1]),
            nn.LeakyReLU(0.1, inplace=True),
        )
        # Index l in [0..n_levels-2] propagates from level l+1 -> level l
        self.cloud_prop = nn.ModuleList([
            LocalAdditiveCrossAttention(
                qry_dim=self.preprocess_dim,
                val_dim=self.level_features[l + 1],
                out_dim=self.level_features[l],
                embed_dim=embed_dim,
                n_heads=n_heads,
                k=self.k_neighbors,
                pe_dim=pe_dim,
            )
            for l in range(self.n_levels - 1)
        ])

        # Decoder (coarsest l=0 -> finest l=5): upsample (for l>0), I2P, P2I, displacement head
        self.upsample = nn.ModuleList()
        self.i2p = nn.ModuleList()
        self.p2i = nn.ModuleList()
        self.disp_heads = nn.ModuleList()

        for l in range(self.n_levels):
            c_l = self.level_features[l]
            if l == 0:
                self.upsample.append(nn.Identity())
                preop_in_l = self.preprocess_dim
            else:
                self.upsample.append(
                    LocalAdditiveCrossAttention(
                        qry_dim=self.preprocess_dim,
                        val_dim=self.level_features[l - 1],
                        out_dim=c_l,
                        embed_dim=embed_dim,
                        n_heads=n_heads,
                        k=min(self.k_neighbors, self.pyramid_points[l - 1]),
                        pe_dim=pe_dim,
                    )
                )
                preop_in_l = c_l

            self.i2p.append(
                LocalAdditiveCrossAttention(
                    qry_dim=c_l,
                    val_dim=preop_in_l,
                    out_dim=c_l,
                    embed_dim=embed_dim,
                    n_heads=n_heads,
                    k=self.k_neighbors,
                    pe_dim=pe_dim,
                )
            )
            self.p2i.append(
                LocalAdditiveCrossAttention(
                    qry_dim=preop_in_l,
                    val_dim=c_l,
                    out_dim=c_l,
                    embed_dim=embed_dim,
                    n_heads=n_heads,
                    k=self.k_neighbors,
                    pe_dim=pe_dim,
                )
            )
            head = nn.Sequential(
                nn.Linear(c_l, c_l),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Linear(c_l, 3),
            )
            # Zero-init final linear layer so initial predicted displacement is 0 (stable start)
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
            self.disp_heads.append(head)

    def _encode_pyramid(self, xyz: torch.Tensor, pe: torch.Tensor, feat: torch.Tensor
                        ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Build 6-level pyramid [0=coarsest .. 5=finest] with composed original-point indices."""
        b, n, _ = xyz.shape
        coords: list[torch.Tensor | None] = [None] * self.n_levels
        pes: list[torch.Tensor | None] = [None] * self.n_levels
        feats: list[torch.Tensor | None] = [None] * self.n_levels
        orig_ids: list[torch.Tensor | None] = [None] * self.n_levels

        coords[-1] = xyz
        pes[-1] = pe
        feats[-1] = feat
        orig_ids[-1] = torch.arange(n, device=xyz.device).unsqueeze(0).expand(b, n)

        # Downsample from level l+1 -> l for l = n_levels-2 down to 0
        for l in range(self.n_levels - 2, -1, -1):
            src_xyz = coords[l + 1]
            src_pe = pes[l + 1]
            src_feat = feats[l + 1]
            src_orig = orig_ids[l + 1]
            assert src_xyz is not None and src_pe is not None and src_feat is not None and src_orig is not None
            n_target = min(self.pyramid_points[l], src_xyz.shape[1])
            sub_idx = farthest_point_sample_torch(src_xyz, n_target, anchor_origin=True)
            qry_xyz = gather_points(src_xyz, sub_idx)
            qry_pe = gather_points(src_pe, sub_idx)
            qry_feat_raw = gather_points(src_feat, sub_idx)
            qry_feat = self.encoder[l](src_xyz, src_feat, qry_xyz, qry_feat_raw)
            coords[l] = qry_xyz
            pes[l] = qry_pe
            feats[l] = qry_feat
            orig_ids[l] = torch.gather(src_orig, dim=1, index=sub_idx)

        return coords, pes, feats, orig_ids  # type: ignore[return-value]

    def forward(self, preop_xyz: torch.Tensor, preop_normals: torch.Tensor,
                cloud_xyz: torch.Tensor) -> dict[str, object]:
        """Predict CT-frame displacements at all 6 pyramid levels.

        Args:
            preop_xyz:     (B, N_p, 3) preop surface coordinates in CT frame (m).
            preop_normals: (B, N_p, 3) outward unit normals.
            cloud_xyz:     (B, N_c, 3) posed, scale-corrected, FPS intraop cloud in CT frame (m).
        Returns:
            dict with:
              - 'pred_disp':   (B, N_p, 3) finest-level displacement (m)
              - 'level_preds': list of 6 dicts {'disp': (B, N_l, 3), 'idx': (B, N_l)} (coarsest -> finest)
        """
        # 1. Preprocessor: PE + mutual closest distance
        p_pe = self.pe(preop_xyz)
        c_pe = self.pe(cloud_xyz)
        dists = torch.cdist(preop_xyz, cloud_xyz)                      # (B, N_p, N_c)
        d_p2c = dists.min(dim=2, keepdim=True).values                  # (B, N_p, 1)
        d_c2p = dists.min(dim=1).values.unsqueeze(-1)                  # (B, N_c, 1)

        p_feat0 = self.preop_in(torch.cat([preop_xyz, p_pe, d_p2c, preop_normals], dim=-1))
        c_feat0 = self.cloud_in(torch.cat([cloud_xyz, c_pe, d_c2p], dim=-1))

        # 2. Shared encoder pyramids
        p_xyz, p_pes, p_enc, p_orig = self._encode_pyramid(preop_xyz, p_pe, p_feat0)
        c_xyz, c_pes, c_enc, _ = self._encode_pyramid(cloud_xyz, c_pe, c_feat0)

        # 3. Propagate intraop features down the cloud pyramid (finest -> coarsest)
        c_dec: list[torch.Tensor | None] = [None] * self.n_levels
        c_dec[-1] = self.cloud_proj_finest(c_enc[-1])
        for l in range(self.n_levels - 2, -1, -1):
            c_dec[l] = self.cloud_prop[l](
                val_xyz=c_xyz[l + 1], val_pe=c_pes[l + 1], val_feat=c_dec[l + 1],
                qry_xyz=c_xyz[l], qry_pe=c_pes[l], qry_feat=c_enc[l],
            )

        # 4. Coarse-to-fine decoder with bidirectional I2P + P2I cross-attention
        level_preds = []
        p_cur = p_enc[0]
        for l in range(self.n_levels):
            if l > 0:
                p_cur = self.upsample[l](
                    val_xyz=p_xyz[l - 1], val_pe=p_pes[l - 1], val_feat=p_cur,
                    qry_xyz=p_xyz[l], qry_pe=p_pes[l], qry_feat=p_enc[l],
                )
            c_cur = self.i2p[l](
                val_xyz=p_xyz[l], val_pe=p_pes[l], val_feat=p_cur,
                qry_xyz=c_xyz[l], qry_pe=c_pes[l], qry_feat=c_dec[l],
            )
            p_cur = self.p2i[l](
                val_xyz=c_xyz[l], val_pe=c_pes[l], val_feat=c_cur,
                qry_xyz=p_xyz[l], qry_pe=p_pes[l], qry_feat=p_cur,
            )
            d_l = self.disp_heads[l](p_cur)
            level_preds.append({"disp": d_l, "idx": p_orig[l]})

        return {"pred_disp": level_preds[-1]["disp"], "level_preds": level_preds}

    @staticmethod
    def interpolate_to_points(preop_xyz: torch.Tensor, pred_disp: torch.Tensor,
                              target_xyz: torch.Tensor, k: int = 4) -> torch.Tensor:
        """Interpolate predicted displacement from 2,500 points to 8,192 or full mesh vertices (MODEL_PLAN.md §4.6)."""
        return interpolate_idw(preop_xyz, pred_disp, target_xyz, k=k)
