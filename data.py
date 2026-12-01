import torch 
import torch.nn as nn 
import torch.nn.functional as F 

from torch.nn.utils.rnn import pad_sequence

from torch.utils.data import Dataset, DataLoader


import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import nibabel.freesurfer as fs 

from pathlib import Path
from typing import Optional, Union

import os 
import sys

## Global Variables ##
"""Morphometric Features to use (from T1 sMRI)"""
MORPHOMETRIC_FEATURES = {
    "CT": "thickness", 
    "MC": "curv", 
    "Vol": "volume", 
    "SD": "sulc", 
    "SA": "area"
}

FEATURE_COLS = ["CT", "MC", "Vol", "SD", "SA"]

BASE_REGIONS = [
    "lateraloccipital",
    "superiorparietal",
    "cuneus",
    "pericalcarine",
    "inferiorparietal",
    "lingual",
    "precuneus",
    "fusiform",
    "inferiortemporal",
    "supramarginal",
    "middletemporal",
    "isthmuscingulate",
    "postcentral",
    "paracentral",
    "bankssts",
    "superiortemporal",
    "precentral",
    "parahippocampal",
    "posteriorcingulate",
    "insula",
    "transversetemporal",
    "superiorfrontal",
    "caudalmiddlefrontal",
    "entorhinal",
    "caudalanteriorcingulate",
    "medialorbitofrontal",
    "parsopercularis",
    "temporalpole",
    "rostralanteriorcingulate",
    "lateralorbitofrontal",
    "rostralmiddlefrontal",
    "parstriangularis",
    "parsorbitalis",
    "frontalpole",
]
REGION_TO_IDX = {name: i for i, name in enumerate(BASE_REGIONS)}
HEMI_TO_IDX = {"lh": 0, "rh": 1}

CANONICAL_REGIONS = [f"{h}_{r}" for h in ("lh", "rh") for r in BASE_REGIONS]

SOURCE = Union[pd.DataFrame, str, Path] # Source can be either vertex DataFrame, Path, or string to csv


## Functions

def read_from_freesurfer(
    features: dict = MORPHOMETRIC_FEATURES, 
    subject_path: str = "./Data", 
    out_path: str = "./out_df.csv", 
    annot: str = "aparc.annot"
    ): 
    """Read one subject's FreeSurfer ouput and return a vertex-level DataFrame"""
    # Path Check for Subject
    subject = Path(subject_path)
    if not subject.is_dir(): 
        raise FileNotFoundError(f"Subject directory not found: {subject}")

    # Check for required files 
    required = [] 
    for hemi in ("lh", "rh"):
        required.append(subject / "label" / f"{hemi}.{annot}")
        required += [subject / "surf" / f"{hemi}.{v}" for v in features.values()]
        
    missing = [str(p) for p in required if not p.is_file()]
    if missing: 
        raise FileNotFoundError(
            f"Subject: {subject} \n Missing FreeSurfer files:\n " + "\n ".join(missing) 
        )

    # Full Extraction
    parts = []
    for hemi in ["lh", "rh"]: 
        # Features, Column Tabs, Names
        labels, ctab, names = fs.read_annot(str(subject / "label" / f"{hemi}.{annot}"))

        # Organize into DataFrame
        df = pd.DataFrame(
            {
                k: fs.read_morph_data(str(subject / "surf" / f"{hemi}.{v}")) for k, v in features.items() 
            } 
        )

        df["region"] = [f"{hemi}_{names[l].decode()}" if l >= 0 else "unknown" for l in labels]
        df["vertex"] = np.arange(len(df))
        df["hemi"] = hemi
        parts.append(df) 

    vdf = pd.concat(parts, ignore_index=True)
    
    assert len(labels) == len(df), f"{hemi}: annot has {len(labels)} vertices, features have {len(df)}"

    # Drop invalid vertices BEFORE z-scoring so they don't distort the mean/std
    vdf = vdf[(vdf.CT > 0) & (vdf.Vol > 0) & (vdf.SA > 0)]
    vdf = vdf[~vdf.region.str.contains("unknown|corpuscallosum")].copy()
    
    cols = list(features.keys())
    vdf[cols] = (vdf[cols] - vdf[cols].mean()) / vdf[cols].std() # z-score across all vertices

    # Double Check Dimensions before Saving/Returning DataFrame

    # Save DataFrame to CSV
    if out_path is not None: 
        vdf.to_csv(out_path, index=False) 
    return vdf 

def morph_df_to_tensors(
    vdf: Optional[pd.DataFrame] = None, 
    csv_path: Optional[str] = None, 
    output_path: Optional[str] = None, 
    feature_cols: list[str] = FEATURE_COLS
):
    """
    Split a vertex-level DataFrame into one tensor per cortical region

    Returns:
        features: {region: float32 tensor [N_region, len(feature_cols)]}
        vertices: {region: int64 tensor [N_region]} mesh vertex index of each
                  row (per hemisphere; the hemisphere is the region-name prefix).


    If output_path is given, both dicts are saved to it as a .pt file.
    Load back with:
        data = torch.load("out.pt", weights_only=True)
        data["features"]["lh_lateraloccipital"]  # e.g. torch.Size([8621, 5])
    """
    if vdf is None: 
        if csv_path is None: 
            raise ValueError("Provide either vdf or csv_path")
        vdf = pd.read_csv(csv_path)

    features, vertices = {}, {} 
    for region, group in vdf.groupby("region", sort=True):

        features[region] = torch.tensor(group[feature_cols].to_numpy(), dtype=torch.float32)
        vertices[region] = torch.tensor(group["vertex"].to_numpy(), dtype=torch.long)

    if output_path is not None: 
        torch.save({
            "features": features, 
            "vertices": vertices
        }, output_path)

    tensor_dict = {
            "features": features, 
            "vertices": vertices
        }
    
    return tensor_dict
    
def collate_subjects(batch):
    if isinstance(batch, dict):
        batch = [batch]

    B, R = len(batch), len(CANONICAL_REGIONS)
    flat_x = [t for item in batch for t in item["regions"]] # B*R tensors
    lengths = torch.tensor([t.shape[0] for t in flat_x])    # [B*R]
    
    flat_v = [t for item in batch for t in item["vertices"]]
    vert = pad_sequence(flat_v, batch_first=True, padding_value=-1)

    x = pad_sequence(flat_x, batch_first=True) 

    N_max = x.shape[1]

    mask = torch.arange(N_max)[None, :] < lengths[:, None]    

    out = {
        "x": x.view(B, R, N_max, -1),
        "vertices": vert.view(B, R, N_max),
        "mask": mask.view(B, R, N_max), 
        "n_vertices": lengths.view(B, R),
        "subject_idx": torch.tensor([b["subject_idx"] for b in batch]),
        "subject_id": [b["subject_id"] for b in batch]

    }

    return out

    


class SubjectCorticalDataset(Dataset):
    """One item per subject: all 68 regions as ragged [N_r, F] tensors plus vertex ids:

    sources: list of vertex-level DataFrames (output of read_from_freesurfer) or paths to their CSVs)
    """

    def __init__(self, 
                 sources: list[SOURCE], 
                 subject_ids: Optional[list[str]] = None,
                 output_paths: Optional[list[str]] = None
                 ):         
        self.subject_ids = subject_ids or [str(i) for i in range(len(sources))]
        if len(self.subject_ids) != len(sources):
            raise ValueError("subject_ids and sources must have the same length")

        self.output_paths = output_paths or [None] * len(sources)

        self.features: list[dict[str, torch.Tensor]] = [] 
        self.vertices: list[dict[str, torch.Tensor]] = []

        for sid, src, orc in zip(self.subject_ids, sources, self.output_paths):
            if isinstance(src, pd.DataFrame): 
                tensor_dict = morph_df_to_tensors(vdf=src, output_path=orc)
            else: 
                tensor_dict = morph_df_to_tensors(csv_path=str(src), output_path=orc)

            feats = tensor_dict["features"]
            verts = tensor_dict["vertices"]

            missing = set(CANONICAL_REGIONS) - feats.keys()
            if missing: 
                raise ValueError(f"Subject {sid} is missing regions: {sorted(missing)}")

            self.features.append(feats)
            self.vertices.append(verts)

    @classmethod
    def from_freesurfer(cls, 
                        subject_paths: list[str], 
                        csv_paths: Optional[list[str]] = None, 
                        tensor_paths: Optional[list[str]] = None, 
                        subject_ids=None, 
                        **read_kwargs):
        if isinstance(subject_paths, str):
            subject_paths = [subject_paths]

        n = len(subject_paths) 
        csv_paths = csv_paths if csv_paths is not None else [None] * n # type: ignore
        tensor_paths = tensor_paths if tensor_paths is not None else [None] * n # type: ignore
        subject_ids = subject_ids if subject_ids is not None else [Path(p).parent.name for p in subject_paths]
            
        dfs = [read_from_freesurfer(subject_path = p, out_path=q, **read_kwargs) for p, q in zip(subject_paths, csv_paths)] # type: ignore
        return cls(dfs, subject_ids=subject_ids, output_paths=tensor_paths) # type: ignore

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        f, v = self.features[idx], self.vertices[idx]
        return {
            "regions": [f[r] for r in CANONICAL_REGIONS], 
            "vertices": [v[r] for r in CANONICAL_REGIONS],
            "subject_idx": idx, 
            "subject_id": self.subject_ids[idx]

        }


        
if __name__ == "__main__":

    ## 1. Testing read_from_freesurfer function for Tensor Organization or MIND ##
    subject_path = "/media/volume/MRI/data/Brain_Cord_MultiShell/derivatives/freesurfer/sub-01/fs"
    out_path = "./example.csv"

    df_fs = read_from_freesurfer(subject_path=subject_path, out_path=out_path)

    """
    If computing MIND: 

    ## Download MIND Repo ##
    from MIND import compute_MIND
    
    path_to_subject = "/media/volume/MRI/data/Brain_Cord_MultiShell/derivatives/freesurfer/sub-01/fs"
    features = ['CT', 'MC', 'Vol', 'SD', 'SA']
    parcellation = 'aparc'
    MIND = compute_MIND(path_to_subject, features, parcellation)
    MIND.to_csv("example_MIND.csv", index=False)
    """

    ## 2. Testing morph_df_to_tensors for creating dictionary of tensors
    tensor_dict = morph_df_to_tensors(
        vdf = df_fs, 
        output_path= "./example_tensors.pt"
    )

    
    ## 3. Dataset Creation  

    ds = SubjectCorticalDataset.from_freesurfer([subject_path])
    print(len(ds))

    loader = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate_subjects, num_workers=2)

    device = "cuda"
    for batch in loader:
        x, mask = batch["x"].to(device), batch["mask"].to(device)

        print(x.shape)
        print(mask.shape)
        

    """FINAL TEST"""
    print("\n\n\n ----------------------------------- \n ")
    subject_path = "/media/volume/MRI/data/Brain_Cord_MultiShell/derivatives/freesurfer"
    subject_list = [f"sub-{i:02d}" for i in range(1, 12) if i != 3]
    subject_paths = [f"{subject_path}/{s}/fs" for s in subject_list]
    csv_paths = [f"./Data/csv/{s}.csv" for s in subject_list]
    tensor_paths = [f"./Data/tensor/{s}.pt" for s in subject_list]

    ds = SubjectCorticalDataset.from_freesurfer(subject_paths, csv_paths=csv_paths, tensor_paths=tensor_paths)

    loader = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate_subjects, num_workers=2)

    for batch in loader:
        x, mask = batch["x"].to(device), batch["mask"].to(device)

        print(x.shape)
        print(mask.shape)

    """
    Example Output: 
        torch.Size([4, 68, 12635, 5])
        torch.Size([4, 68, 12635])
        torch.Size([4, 68, 11837, 5])
        torch.Size([4, 68, 11837])
        torch.Size([2, 68, 11424, 5])
        torch.Size([2, 68, 11424])

    """
    
        
