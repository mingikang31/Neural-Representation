import torch 
import torch.nn as nn 
import torch.nn.functional as f


class RegionalPointNetVAE(nn.Module):
    def __init__(
        self,
        in_features: int = 5,
        num_regions: int = 34,     # e.g., 34 Desikan-Killiany regions per hemisphere
        num_hemispheres: int = 2,  # 0 = lh, 1 = rh
        latent_dim: int = 32,
        point_hidden_dim: int = 128,
        global_hidden_dim: int = 256,
        region_emb_dim: int = 16,
        hemi_emb_dim: int = 4,
        num_queries: int = 512,    # decoded point set size for Chamfer reconstruction
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_queries = num_queries

        self.region_emb = nn.Embedding(num_regions, region_emb_dim)
        self.hemi_emb = nn.Embedding(num_hemispheres, hemi_emb_dim)
        cond_dim = region_emb_dim + hemi_emb_dim

        # PointNet shared MLP per vertex
        self.point_mlp = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, point_hidden_dim),
            nn.LayerNorm(point_hidden_dim),
            nn.SiLU(),
            nn.Linear(point_hidden_dim, global_hidden_dim),
            nn.LayerNorm(global_hidden_dim),
            nn.SiLU(),
        )

        # Fuse pooled vertex features + region/hemisphere embeddings
        enc_in_dim = global_hidden_dim * 2 + cond_dim  # max + mean pool + embeddings
        self.fc_mu = nn.Linear(enc_in_dim, latent_dim)
        self.fc_logvar = nn.Linear(enc_in_dim, latent_dim)

        # Learnable query seeds + latent + region/hemi conditioning for set decoding
        self.query_seeds = nn.Parameter(torch.randn(1, num_queries, 32) * 0.02)
        dec_in_dim = latent_dim + cond_dim + 32
        self.decoder_mlp = nn.Sequential(
            nn.Linear(dec_in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, in_features),
        )


    def _get_cond(self, region_idx: torch.Tensor, hemi_idx: torch.Tensor) -> torch.Tensor:
        r_emb = self.region_emb(region_idx)  # (B, region_emb_dim)
        h_emb = self.hemi_emb(hemi_idx)      # (B, hemi_emb_dim)
        return torch.cat([r_emb, h_emb], dim=-1)

    def encode(
        self,
        x: torch.Tensor,
        region_idx: torch.Tensor,
        hemi_idx: torch.Tensor,
        mask: torch.Tensor | None = None,
    ):
        """
        x: (B, N, in_features)
        mask: (B, N) bool or 0/1 tensor indicating valid vertices
        """
        h = self.point_mlp(x)  # (B, N, D_g)

        if mask is not None:
            m = mask.bool().unsqueeze(-1)  # (B, N, 1)
            h_max = h.masked_fill(~m, float("-inf")).max(dim=1).values
            # Handle degenerate all-masked rows safely
            h_max = torch.where(torch.isfinite(h_max), h_max, torch.zeros_like(h_max))

            m_float = m.float()
            h_mean = (h * m_float).sum(dim=1) / m_float.sum(dim=1).clamp(min=1.0)
        else:
            h_max = h.max(dim=1).values
            h_mean = h.mean(dim=1)

        cond = self._get_cond(region_idx, hemi_idx)
        feat = torch.cat([h_max, h_mean, cond], dim=-1)

        mu = self.fc_mu(feat)
        logvar = self.fc_logvar(feat).clamp(-10.0, 10.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode(
        self,
        z: torch.Tensor,
        region_idx: torch.Tensor,
        hemi_idx: torch.Tensor,
        num_queries: int | None = None,
    ) -> torch.Tensor:
        """
        Returns reconstructed point set of shape (B, Q, in_features)
        """
        B = z.size(0)
        cond = self._get_cond(region_idx, hemi_idx)  # (B, cond_dim)
        z_cond = torch.cat([z, cond], dim=-1)        # (B, latent_dim + cond_dim)

        q = num_queries if num_queries is not None else self.num_queries
        seeds = self.query_seeds[:, :q, :].expand(B, q, -1)
        z_expanded = z_cond.unsqueeze(1).expand(B, q, -1)

        dec_in = torch.cat([z_expanded, seeds], dim=-1)
        return self.decoder_mlp(dec_in)

    def forward(
        self,
        x: torch.Tensor,
        region_idx: torch.Tensor,
        hemi_idx: torch.Tensor,
        mask: torch.Tensor | None = None,
    ):
        mu, logvar = self.encode(x, region_idx, hemi_idx, mask=mask)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, region_idx, hemi_idx)
        return recon, mu, logvar, z


"""Losses + Additional"""
def chamfer_distance(pred, target, mask):
    """Chamfer Distance - measures hos dissimilar two point sets (set )"""
    """
    Pred:   (B, N_pred, D)
    Target: (B, N_tgt, D)
    mask:   (B, N_tgt) bool or float (1 for real vertices, 0 for padded)
    """
    # Pairwise squared Euclidean Distance: (B, N_pred, N_tgt)
    dist_sq = torch.cdist(pred, target, p=2.0) ** 2

    # For each predicted point, distance to nearest target point
    if mask is not None: 
        # Mask out padded target points so they aren't chosen as nearest neighbors 
        invalid = ~mask.bool().unsqueese(1) # (B, 1, N_tgt)
        masked_dist_sq = dist_sq.masked_fill(invalid, float("inf"))
        min_pred_to_tgt, _ = masked_dist_sq.min(dim=2) # (B, N_pred)
    else: 
        min_pred_to_tgt, _ = dist_sq.min(dim=2)

    # For each target point, distance to nearest predicted point 
    min_tgt_to_pred, _ = dist_sq.min(dim=1) # (B, N_tgt)

    if mask is not None: 
        m = mask.float() 
        loss_tgt = (min_tgt_to_pred * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    else: 
        loss_tgt = min_tgt_to_pred.mean(dim=1)

    loss_pred = min_pred_to_tgt.mean(dim=1)
    return (loss_pred + loss_tgt).mean() 

# VAE Loss with KL Annealing 
def vae_loss(recon, target, mu, logvar, beta: float=1e-3, mask=None):
    rec_loss = chamfer_distance(recon, target, mask=mask)
    kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    total = rec_loss + beta * kl_loss
    return total, rec_loss.detach(), kl_loss.detach() 
