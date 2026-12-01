"""
Bring a T1-space parcellation into DWI space with FSL epi_reg matrices,
without needing FSL installed. Also runs QC.

FLIRT .mat files map *FSL scaled-voxel* coordinates of the moving image to
those of the reference image. FSL coords = voxel index * voxel size, with the
x axis flipped when the image affine has a positive determinant.
"""
import argparse
import json

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform


def vox2fsl(img):
    """4x4 matrix: voxel index -> FSL scaled-voxel mm coordinates."""
    zooms = np.asarray(img.header.get_zooms()[:3], dtype=float)
    S = np.diag(np.r_[zooms, 1.0])
    if np.linalg.det(img.affine[:3, :3]) > 0:  # neurological storage -> FSL flips x
        F = np.eye(4)
        F[0, 0] = -1.0
        F[0, 3] = img.shape[0] - 1
        S = S @ F
    return S


def flirt_apply(moving, reference, mat, order):
    """Resample `moving` onto `reference` grid with FLIRT matrix (moving -> reference)."""
    T = np.linalg.inv(vox2fsl(moving)) @ np.linalg.inv(mat) @ vox2fsl(reference)
    data = np.asanyarray(moving.dataobj)
    if order == 0:
        data = data.astype(np.int32)
    else:
        data = data.astype(np.float32)
    return affine_transform(data, T[:3, :3], offset=T[:3, 3],
                            output_shape=reference.shape[:3], order=order,
                            mode="constant", cval=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--t1", required=True, help="T1 used by epi_reg")
    p.add_argument("--seg_t1", required=True, help="aparc+aseg on the T1 grid")
    p.add_argument("--dwi", required=True)
    p.add_argument("--bval", required=True)
    p.add_argument("--mask", required=True)
    p.add_argument("--b0_to_t1", required=True, help="epi_reg.mat")
    p.add_argument("--t1_to_b0", required=True, help="epi_reg_T12b0.mat")
    p.add_argument("--epi_reg_out", required=True, help="epi_reg.nii.gz (b0 in T1 space)")
    p.add_argument("--labels", required=True, help="dk-label.json")
    p.add_argument("--out_seg", required=True)
    p.add_argument("--qc_png", default=None)
    a = p.parse_args()

    t1, seg_t1 = nib.load(a.t1), nib.load(a.seg_t1)
    dwi, mask_img = nib.load(a.dwi), nib.load(a.mask)
    M_b0_t1, M_t1_b0 = np.loadtxt(a.b0_to_t1), np.loadtxt(a.t1_to_b0)

    # mean b0 on the DWI grid
    bvals = np.loadtxt(a.bval)
    d = dwi.get_fdata(dtype=np.float32)
    b0 = d[..., np.rint(bvals / 100) == 0].mean(axis=3)
    del d
    b0_img = nib.Nifti1Image(b0, dwi.affine, dwi.header)

    # --- check 1: the two matrices are inverses
    err = np.abs(np.linalg.inv(M_b0_t1) - M_t1_b0).max()
    print(f"[check] max |inv(epi_reg.mat) - epi_reg_T12b0.mat| = {err:.2e}  (want < 1e-3)")

    # --- check 2: reproduce epi_reg.nii.gz (b0 -> T1) and correlate
    ref = nib.load(a.epi_reg_out).get_fdata(dtype=np.float32)
    mine = flirt_apply(b0_img, t1, M_b0_t1, order=1)
    m = (ref > 0) & (mine > 0)
    r = np.corrcoef(ref[m], mine[m])[0, 1]
    print(f"[check] corr(my b0->T1, epi_reg.nii.gz) = {r:.3f}  (want > 0.9)")

    # --- the actual step: aparc+aseg T1 -> DWI grid, nearest neighbour
    seg_dwi = flirt_apply(seg_t1, b0_img, M_t1_b0, order=0).astype(np.int16)
    out = nib.Nifti1Image(seg_dwi, dwi.affine)
    out.set_data_dtype(np.int16)
    nib.save(out, a.out_seg)
    print(f"[saved] {a.out_seg}  shape={seg_dwi.shape}")

    # --- check 3: parcellation should sit inside the DWI brain mask
    mask = mask_img.get_fdata() > 0
    brain = seg_dwi > 0
    print(f"[check] fraction of labelled voxels inside DWI mask = {(brain & mask).sum() / brain.sum():.3f}  (want > 0.95)")
    # ventricles (4, 43) should be much brighter on b0 than cerebral WM (2, 41)
    vent = b0[np.isin(seg_dwi, [4, 43]) & mask].mean()
    wm = b0[np.isin(seg_dwi, [2, 41]) & mask].mean()
    print(f"[check] mean b0 ventricles / WM = {vent / wm:.2f}  (want clearly > 1)")

    # --- voxel counts per DSN label
    labels = json.load(open(a.labels))
    cnt = {v: int(((seg_dwi == int(k)) & mask).sum()) for k, v in labels.items()}
    print("\nsmallest regions (voxels in mask):")
    for v, c in sorted(cnt.items(), key=lambda x: x[1])[:12]:
        print(f"{c:6d}  {v}")
    bad = [v for v, c in cnt.items() if c < 2]
    print("unusable (<2 voxels):", bad if bad else "none")

    # --- QC image: label boundaries over mean b0
    if a.qc_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy.ndimage import binary_erosion
        zs = np.linspace(0.25, 0.8, 6) * seg_dwi.shape[2]
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        for ax, z in zip(axes.ravel(), zs.astype(int)):
            s = seg_dwi[:, :, z]
            edge = np.zeros_like(s, bool)
            for lab in np.unique(s[s > 0]):
                reg = s == lab
                edge |= reg & ~binary_erosion(reg)
            ax.imshow(b0[:, :, z].T, cmap="gray", origin="lower")
            ax.imshow(np.ma.masked_where(~edge.T, edge.T), cmap="autumn",
                      origin="lower", alpha=0.9)
            ax.set_title(f"z={z}")
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(a.qc_png, dpi=110)
        print(f"[saved] {a.qc_png}")


if __name__ == "__main__":
    main()