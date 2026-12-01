import torch 
import torch.nn as nn 
import torch.nn.functional as F 
import math


class CorticalSetTransformer(nn.Module):
    def __init__(
      self, 
      in_features: int = 5,     # 5 FreeSurfer morphometric features
      hidden_dim: int = 64, 
      embed_dim: int = 64,      # Target higher-D cortical region embedding
      proj_dim: int = 64,       # SimCLR projection head dim (discarded after training)
      num_heads: int = 4, 
      num_inds: int = 16  
    ):
        super(CorticalSetTransformer, self).__init__()
        
        # Lift 5 morphometric features per vertex into hidden_dim 
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim), 
            nn.LayerNorm(hidden_dim), 
            nn.GELU()
        )


        # Two InducedSetAttention Layers capture vertex-to-vertex multivariate distributions
        self.isa1 = InducedSetAttention(hidden_dim, hidden_dim, num_heads, num_inds)
        self.isa2 = InducedSetAttention(hidden_dim, hidden_dim, num_heads, num_inds)


        # Pool variable-length vertex set into 1 region vector 
        self.pma = PoolingByMultiheadAttention(hidden_dim, num_heads, num_seeds=1)
        self.embed_head = nn.Linear(hidden_dim, embed_dim) 

        # Projection head used ONLY during contrastive training (standard SimCLR practice)
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(), 
            nn.Linear(embed_dim, proj_dim),
        )

    def encode(self, x, mask=None):
        """
            x:    (B, N_vertices, 5)
            mask: (B, N_vertices) boolean mask (True = valid vertex, False = padding)

            out:  (B, embed_dim) L2-normalized region embedding for downstream similarity
        """

        h = self.input_proj(x)
        h = self.isa1(h, mask=mask)
        h = self.isa2(h, mask=mask) 
        pooled = self.pma(h, mask=mask).squeeze(1) # (B, hidden_dim)
        out = F.normalize(self.embed_head(pooled), dim=-1)
        return out

    def forward(self, x, mask=None):
        z = self.encode(x, mask=mask)
        p = F.normalize(self.projector(z), dim=-1)
        return z, p


class MultiheadAttention(nn.Module):
    def __init__(self, 
                 dim_q, 
                 dim_k, 
                 dim_v, 
                 num_heads, 
                 ln=True):
        super().__init__()
        self.num_heads = num_heads
        self.dim_q = dim_q
        self.dim_k = dim_k
        self.dim_v = dim_v 

        self.Q = nn.Linear(dim_q, dim_v)
        self.K = nn.Linear(dim_k, dim_v)
        self.V = nn.Linear(dim_k, dim_v)
        self.O = nn.Linear(dim_v, dim_v)

        self.ln1 = nn.LayerNorm(dim_v) if ln else nn.Identity()
        self.ln2 = nn.LayerNorm(dim_v) if ln else nn.Identity()
        self.gelu = nn.GELU()


    def forward(self, q, k, mask=None):
        Q_proj = self.Q(q)
        K_proj = self.K(k)
        V_proj = self.V(k)

        dim_split = self.dim_v // self.num_heads 
        # Reshape to (B * num_heads, N, dim_split)
        Q_split = torch.cat(Q_proj.split(dim_split, dim=2), dim=0)
        K_split = torch.cat(K_proj.split(dim_split, dim=2), dim=0)
        V_split = torch.cat(V_proj.split(dim_split, dim=2), dim=0)

        scores = Q_split.bmm(K_split.transpose(1, 2)) / math.sqrt(self.dim_v)

        if mask is not None: 
            mask_expanded = mask.unsqueeze(1).repeat(self.num_heads, q.size(1), 1)
            scores = scores.masked_fill(~mask_expanded, float("-inf"))

        attention = torch.softmax(scores, dim=2)

        out = torch.cat((Q_split + attention.bmm(V_split)).split(q.size(0), dim=0), dim=2)
        out = self.ln1(out)
        out = out + self.gelu(self.O(out))
        out = self.ln2(out)
        return out 

class SetAttention(nn.Module):
    """Set Attention"""
    def __init__(self, dim_in, dim_out, num_heads, ln=True):
        super(SetAttention, self).__init__()
        self.MHA = MultiheadAttention(dim_in, dim_in, dim_out, num_heads, ln=ln)

    def forward(self, x):
        return self.MHA(x, x)

class InducedSetAttention(nn.Module):
    """ISAB_m(X) = MAB(X, MAB(I, X)) -> O(N * m) complexity instead of O(N^2)"""
    def __init__(self, dim_in, dim_out, num_heads, num_inds, ln=False):
        super(InducedSetAttention, self).__init__()
        self.I = nn.Parameter(torch.Tensor(1, num_inds, dim_out))
        nn.init.xavier_uniform_(self.I)

        self.MHA1 = MultiheadAttention(dim_out, dim_in, dim_out, num_heads, ln=ln)
        self.MHA2 = MultiheadAttention(dim_in, dim_out, dim_out, num_heads, ln=ln)

    def forward(self, x, mask=None): 
        h = self.MHA1(self.I.repeat(x.size(0), 1, 1), x, mask=mask)
        return self.MHA2(x, h)

class PoolingByMultiheadAttention(nn.Module):
    """PMA_k(Z) = MAB(S, rFF(Z)) -> pools variable-sized vertex set into k seed vectors"""
    def __init__(self, dim, num_heads, num_seeds, ln=True):
        super(PoolingByMultiheadAttention, self).__init__()        
        self.S = nn.Parameter(torch.Tensor(1, num_seeds, dim))
        nn.init.xavier_uniform_(self.S)
        self.MHA = MultiheadAttention(dim, dim, dim, num_heads, ln=ln)

    def forward(self, x, mask=None):
        return self.MHA(self.S.repeat(x.size(0), 1, 1), x, mask)

"""Losses + Additional"""
class InfoNCELoss(nn.Module):
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, p1, p2):
        """
        p1, p2: (B, proj_dim) L2-normalized projections of two disjoint vertex subsamples from the same B cortical regions.
        """

        B = p1.size(0)
        p = torch.cat([p1, p2], dim=0) # (2B, proj_dim)

        # Cosine Similarity Matrix (2B, 2B)
        sim_matrix = torch.matmul(p, p.T) / self.temperature

        # Mask out self-similarity along the diagonal
        diag_mask = torch.eye(2 * B, dtype=torch.bool, device=p.device)
        sim_matrix = sim_matrix.masked_fill(diag_mask, float("-inf"))

        # Positives are index i <-> i + B
        targets = torch.cat([
            torch.arange(B, 2*B, device=p.device), 
            torch.arange(0, B, device=p.device),
        ], dim=0)

        return F.cross_entropy(sim_matrix, targets)

class MultiSubjectInfoNCELoss(nn.Module):
    def __init__(self, temperature = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, p1, p2, num_regions = 68):
        """
        p1, p2: (B * R, proj_dim) L2-normalization projections. 
        Masks out other subjects' matching anatomical regions so they aren't pushed apart as negatives
        """

        N = p1.size(0) # (B * R)
        p = torch.cat([p1, p2], dim=0) # (2N, proj_dim)
        sim_matrix = torch.matmul(p, p.T) / self.temperature

        # Region ID (0..R-1) for each row in 2N 
        region_ids = torch.arange(N, device=p.device) % num_regions
        region_ids_2n = torch.cat([region_ids, region_ids], dim=0)

        # Positive target for row i is its paired subsample at i + N (i - N)
        pos_idx = torch.cat([
            torch.arange(N, 2*N, device=p.device),
            torch.arange(0, N, device = p.device)
        ], dim=0)

        # Mask out self AND same-region instances from other subjects (except for true positives)
        same_region_mask = region_ids_2n.unsqueeze(1) == region_ids_2n.unsqueeze(0)
        keep_pos_mask = F.one_hot(pos_idx, num_classes=2 * N).bool() 
        invalid_negatives = same_region_mask & ~keep_pos_mask

        sim_matrix = sim_matrix.masked_fill(invalid_negatives, float("-inf"))

        return F.cross_entropy(sim_matrix, pos_idx)
    

"""Helper Function for Disjoint Vertex Sampling Helper -> For SimCLR SetTransformer experiments"""
def sample_two_views(parcel_list, sample_size):
    """
    Takes a btach of B parcels, where each parcel has shape (N_i, 5) with varying N_i.
    Splits each parcel into two disjoint random subsets of size `sample_size`
    (with replacement if N_i < 2 * sample_size)
    """

    view1_batch, view2_batch = [], []
    for parcel in parcel_list: 
        n_verts = parcel.size(0)
        if n_verts >= 2 * sample_size:
            perm = torch.randperm(n_verts, device=parcel.device)
            idx1, idx2 = perm[:sample_size], perm[sample_size : 2 * sample_size]
        else: 
            # Fallback for very small parcels
            idx1 = torch.randint(0, n_verts, (sample_size, ), device=parcel.device)
            idx2 = torch.randint(0, n_verts, (sample_size, ), device=parcel.device)

        view1_batch.append(parcel[idx1])
        view2_batch.append(parcel[idx2])

    return torch.stack(view1_batch), torch.stack(view2_batch)

def sample_two_views_from_batch(batch, sample_size: int=128):
    """
    Takes output of `collate_subjects` and draws two disjoint vertex subsamples
    per regions without touching padded indices. 
    Returns v1, v2 of shape (B*R, sample_size, F).
    """

    x = batch["x"]                # (B, R, N_max, F)
    lengths = batch["n_vertices"] # (B, R)
    B, R, _, F_dim = x.shape

    x_flat = x.view(B * R, -1, F_dim)
    len_flat = lengths.view(B*R)

    v1_list, v2_list = [], []
    for i in range(B * R):
        n_verts = int(len_flat[i].item())
        parcel = x_flat[i, :n_verts]

        if n_verts >= 2 * sample_size: 
            perm = torch.randperm(n_verts, device=x.device)
            idx1, idx2 = perm[:sample_size], perm[sample_size: 2 * sample_size]

        else: 
            idx1 = torch.randint(0, n_verts, (sample_size, ), device=x.device)
            idx2 = torch.randint(0, n_verts, (sample_size, ), device=x.device)

        v1_list.append(parcel[idx1])
        v2_list.append(parcel[idx2])

    return torch.stack(v1_list), torch.stack(v2_list)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    parcels = [torch.randn(torch.randint(120, 1500, (1,)).item(), 5, device=device) for _ in range(68)]

    print(len(parcels))
    print(parcels[0].shape)
    print(parcels[5].shape)

    model = CorticalSetTranformer(
        in_features = 5, 
        hidden_dim = 64, 
        embed_dim = 64
    ).to(device)

    criterion = InfoNCELoss(temperature=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # Training
    model.train() 
    v1, v2 = sample_two_views(parcels, sample_size=128) # Both (68, 128, 5) 
    _, p1 = model(v1)
    _, p2 = model(v2) 

    loss = criterion(p1, p2)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"Training InfoNCE Loss: {loss.item():.4f}")

    # Inference: Compute Full-Parcel Cortical Similarity Matrix (like MIND)
    model.eval()
    with torch.no_grad():
        # At inference, pass ALL vertices of each parcel (no subsampling needed)
        region_embeddings = torch.cat([model.encode(p.unsqueeze(0)) for p in parcels], dim=0)  #(68, 68)
        # Pairwise cosine similarity matrix across all 68 regions -> (68, 68)
        cortical_similarity_matrix = torch.matmul(region_embeddings, region_embeddings.T)
        print("Cortical similarity matrix shape: ", cortical_similarity_matrix.shape)
        


        