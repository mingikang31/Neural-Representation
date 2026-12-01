"""Utilities For Project"""
import torch 
import torch.nn.functional as f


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


# 