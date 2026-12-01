#!/usr/bin/env python
"""
dsn_precheck.py -- inspect and QC one subject's data BEFORE running dsn.py
=========================================================================

Run this on every new subject. It walks through each input in the order the
DSN pipeline uses it, prints what the file is, how it is loaded, what was
found, and a PASS / WARN / FAIL verdict with the value it expected. It writes
figures and tables to --out_dir so you can review them later.

-------------------------------------------------------------------------
THE FILES AND WHAT THEY CONTAIN
-------------------------------------------------------------------------
DWI  (*_desc-preproc_dwi.nii.gz)          4D NIfTI, shape (X, Y, Z, N_volumes)
    The diffusion-weighted images after preprocessing (denoising, motion /
    eddy-current / distortion correction). Volume i was acquired with
    b-value bval[i] along gradient direction bvec[:, i]. b=0 volumes ("b0")
    have no diffusion weighting and are the reference signal S0.

bval (*.bval)                             text, 1 row x N numbers (s/mm^2)
    Diffusion weighting of each volume. Values cluster into "shells"
    (e.g. 0, 1000, 2000 ...) with small scanner jitter (995, 1005 ...).

bvec (*.bvec)                             text, 3 rows x N numbers (FSL format)
    Unit gradient direction of each volume, in the IMAGE (voxel-axis)
    frame. After eddy, the "rotated" bvecs account for head motion, so
    they must come from the same preprocessing run as the DWI.

mask (*_desc-preproc_mask.nii.gz)         3D NIfTI, same grid as the DWI
    Brain mask (1 = brain). Same shape and affine as DWI[..., 0].

aparc+aseg.mgz  (FreeSurfer mri/)         3D MGH, labels in "conformed" space
    FreeSurfer's segmentation + Desikan-Killiany parcellation. Integer
    labels: 2/41 cerebral WM, 4/43 lateral ventricles, 8-60 subcortical,
    251-255 corpus callosum, 1001-1035 lh cortex, 2001-2035 rh cortex.
    "Conformed" = FreeSurfer's internal 256^3, 1 mm, LIA-oriented grid.

rawavg.mgz (FreeSurfer mri/)              3D MGH, the native T1 FreeSurfer used
T1w (*_T1w.nii.gz)                        3D NIfTI, native anatomical image
    epi_reg / FLIRT matrices are tied to the EXACT voxel grid of this T1.

epi_reg.mat                               4x4 text, FLIRT matrix b0 -> T1
epi_reg_T12b0.mat                         4x4 text, FLIRT matrix T1 -> b0
    Rigid (6-DOF) boundary-based registration. Maps FSL "scaled-voxel"
    coordinates (voxel index x voxel size, x flipped if the affine has a
    positive determinant) of one image to the other.
epi_reg.nii.gz                            3D NIfTI, the b0 resampled into T1 space
    Lets us verify that we apply the matrix exactly as FSL did.

dk-label.json                             {"label id": "region name"}
    Which labels become DSN nodes, and their names.

-------------------------------------------------------------------------
EXAMPLE (Brain_Cord_MultiShell, sub-01 ses-01)
-------------------------------------------------------------------------
ROOT=/media/volume/MRI/data/Brain_Cord_MultiShell
P=$ROOT/derivatives/dwi-preproc/sub-01/ses-01/dwi/sub-01_ses-01_acq-brain_desc-preproc
REG=$ROOT/derivatives/registration-tools/sub-01/ses-01/anat
FS=$ROOT/derivatives/freesurfer/sub-01/fs/mri
python dsn_precheck.py \
    --dwi ${P}_dwi.nii.gz --bval ${P}_dwi.bval --bvec ${P}_dwi.bvec \
    --mask ${P}_mask.nii.gz \
    --t1 $ROOT/sub-01/ses-01/anat/sub-01_ses-01_acq-brain_T1w.nii.gz \
    --aparc $FS/aparc+aseg.mgz --rawavg $FS/rawavg.mgz \
    --b0_to_t1 $REG/epi_reg.mat --t1_to_b0 $REG/epi_reg_T12b0.mat \
    --epi_reg_out $REG/epi_reg.nii.gz \
    --labels dk-label.json \
    --out_dir $ROOT/derivatives/dsn/sub-01/ses-01/precheck

If you already have a parcellation on the DWI grid, pass --seg_dwi instead
of the --t1/--aparc/--b0_to_t1 group.

Requires: numpy, scipy, nibabel, dipy, pandas, matplotlib. No FSL/FreeSurfer.
"""
import argparse
import json
import os
import textwrap

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to
from scipy.ndimage import affine_transform, binary_erosion

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dipy.core.gradients import GradientTable, gradient_table  # noqa: E402
from dipy.reconst import dti, shm  # noqa: E402


# =============================================================================
# Reporting helpers
# =============================================================================
class Report:
    """Collects every check so we can print and save a summary at the end."""

    def __init__(self):
        self.rows = []

    def add(self, step, check, status, value, expected="", note=""):
        self.rows.append(dict(step=step, check=check, status=status,
                              value=str(value), expected=expected, note=note))
        line = f"  [{status:4s}] {check}: {value}"
        if expected:
            line += f"   (expected: {expected})"
        print(line)
        if note:
            print(textwrap.indent(textwrap.fill(note, 74), "         "))

    def info(self, step, check, value, note=""):
        self.add(step, check, "INFO", value, note=note)


def section(n, title, why):
    print("\n" + "=" * 78)
    print(f"STEP {n}: {title}")
    print("=" * 78)
    print(textwrap.fill(why, 78))
    print()


def status(ok, warn=False):
    return "PASS" if ok else ("WARN" if warn else "FAIL")


# =============================================================================
# Geometry helpers (FSL FLIRT conventions)
# =============================================================================
def vox2fsl(img):
    """voxel index -> FSL scaled-voxel mm (x flipped if det(affine) > 0)."""
    zooms = np.asarray(img.header.get_zooms()[:3], dtype=float)
    S = np.diag(np.r_[zooms, 1.0])
    if np.linalg.det(img.affine[:3, :3]) > 0:
        F = np.eye(4)
        F[0, 0], F[0, 3] = -1.0, img.shape[0] - 1
        S = S @ F
    return S


def flirt_apply(moving, reference, mat, order):
    """Resample `moving` onto `reference` grid with FLIRT matrix moving->reference."""
    T = np.linalg.inv(vox2fsl(moving)) @ np.linalg.inv(mat) @ vox2fsl(reference)
    data = np.asanyarray(moving.dataobj)
    data = data.astype(np.int32) if order == 0 else data.astype(np.float32)
    return affine_transform(data, T[:3, :3], offset=T[:3, 3],
                            output_shape=reference.shape[:3], order=order,
                            mode="constant", cval=0)


def same_grid(a, b, atol=1e-3):
    return a.shape[:3] == b.shape[:3] and np.allclose(a.affine, b.affine, atol=atol)


def describe_image(img, name, rep, step):
    """Print the header facts that matter for every NIfTI/MGH image."""
    zooms = img.header.get_zooms()
    codes = "".join(nib.aff2axcodes(img.affine))
    rep.info(step, f"{name} shape", tuple(int(v) for v in img.shape))
    rep.info(step, f"{name} voxel size (mm)", tuple(round(float(z), 3) for z in zooms[:3]))
    rep.info(step, f"{name} orientation", codes,
             note="Which anatomical direction each voxel axis points to, e.g. "
                  "LAS = axis0 toward Left, axis1 toward Anterior, axis2 toward Superior.")
    rep.info(step, f"{name} on-disk dtype", img.get_data_dtype())
    if isinstance(img, nib.Nifti1Image):
        q, s = int(img.header["qform_code"]), int(img.header["sform_code"])
        rep.add(step, f"{name} qform/sform codes", "PASS" if (q > 0 or s > 0) else "WARN",
                f"qform={q}, sform={s}", "at least one > 0",
                note="0 means the scanner-space affine is unset; registration "
                     "and orientation would then be unreliable.")


# =============================================================================
# RISH features -- identical to the patched dsn.py
# =============================================================================
def rish_one_shell(dw, b0_mean, shell_bvecs, bval, sh_order=4, lam=6e-3):
    """
    dw          (N_vox, N_dirs) raw DW signal of one shell
    b0_mean     (N_vox,)        mean b0 signal
    returns     (N_vox, 3) RISH [l=0, l=2, l=4] and the normalised signal
    """
    norm = np.clip(np.clip(dw, 1e-6, None) / np.clip(b0_mean, 1.0, None)[:, None], 1e-6, 1.0)
    model = shm.QballModel(GradientTable(shell_bvecs * bval), sh_order, assume_normed=True)
    lv = getattr(model, "l_values", None)
    if lv is None:  # dipy < 1.9
        lv = model.n
    L = (lv * (lv + 1)) ** 2
    fit = np.linalg.pinv(model.B.T @ model.B + np.diag(lam * L)) @ model.B.T
    c = norm @ fit.T
    r = np.stack([c[:, 0] ** 2 / (4 * np.pi),
                  np.sum(c[:, 1:6] ** 2, axis=1) / (20 * np.pi),
                  np.sum(c[:, 6:15] ** 2, axis=1) / (36 * np.pi)], axis=1)
    return np.clip(np.sqrt(r), 0.0, 1.0), norm


def loo_volume_ratio(dw, b0_mean, shell_bvecs, bval, lam=6e-3, max_vox=20000):
    """
    For each volume of one shell: median over voxels of  S_i / S_i,predicted,
    where the prediction is a leave-one-out spherical-harmonic fit from the
    other directions (order 4 if >= 30 directions, else order 2).
    The LOO residual of a linear smoother y_hat = H y is (y - Hy)_i / (1 - H_ii).
    """
    n = dw.shape[1]
    order = 4 if n >= 30 else 2
    idx = np.linspace(0, dw.shape[0] - 1, min(max_vox, dw.shape[0])).astype(int)
    y = dw[idx] / np.clip(b0_mean[idx], 1.0, None)[:, None]
    model = shm.QballModel(GradientTable(shell_bvecs * bval), order, assume_normed=True)
    lv = getattr(model, "l_values", None)
    if lv is None:
        lv = model.n
    Lreg = np.diag(lam * (lv * (lv + 1)) ** 2)
    B = model.B                                        # (n_dirs, n_coef)

    def med_ratio(meas, pred):
        ok = pred > 0.02
        return np.array([np.median(meas[ok[:, i], i] / pred[ok[:, i], i])
                         for i in range(meas.shape[1])])

    # A bad volume also distorts its neighbours' predictions, so remove the
    # worst offender and refit until nothing is off by more than 8 %.
    keep, flagged = list(range(n)), []
    while True:
        Bk = B[keep]
        F = np.linalg.pinv(Bk.T @ Bk + Lreg) @ Bk.T
        H = Bk @ F
        yk = y[:, keep]
        pred_k = yk - (yk - yk @ H.T) / (1 - np.diag(H))[None, :]
        r_k = med_ratio(yk, pred_k)
        worst = int(np.argmax(np.abs(np.log(r_k))))
        if abs(np.log(r_k[worst])) > np.log(1.08) and len(keep) > B.shape[1] + 2:
            flagged.append(keep.pop(worst))
            continue
        break
    ratio = np.ones(n)
    ratio[keep] = r_k
    if flagged:  # predict the removed volumes from the clean ones
        pred_f = (yk @ F.T) @ B[flagged].T
        ratio[flagged] = med_ratio(y[:, flagged], pred_f)
    return ratio


def outline(seg2d):
    edge = np.zeros(seg2d.shape, bool)
    for lab in np.unique(seg2d[seg2d > 0]):
        reg = seg2d == lab
        edge |= reg & ~binary_erosion(reg)
    return edge


# =============================================================================
# Main
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dwi", required=True)
    ap.add_argument("--bval", required=True)
    ap.add_argument("--bvec", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--labels", required=True, help="dk-label.json")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seg_dwi", help="parcellation already on the DWI grid (skips registration)")
    ap.add_argument("--t1", help="native T1 that epi_reg used")
    ap.add_argument("--aparc", help="FreeSurfer aparc+aseg.mgz")
    ap.add_argument("--rawavg", help="FreeSurfer rawavg.mgz (optional grid check)")
    ap.add_argument("--b0_to_t1", help="epi_reg.mat")
    ap.add_argument("--t1_to_b0", help="epi_reg_T12b0.mat (optional; inverse is used if absent)")
    ap.add_argument("--epi_reg_out", help="epi_reg.nii.gz (optional exactness check)")
    ap.add_argument("--raw_bvec", help="un-rotated scanner bvec (optional: shows eddy rotation)")
    ap.add_argument("--min_shell", type=float, default=1000, help="lowest b used by DSN")
    ap.add_argument("--sh_order", type=int, default=4)
    a = ap.parse_args()

    if a.seg_dwi is None and not (a.t1 and a.aparc and a.b0_to_t1):
        ap.error("give --seg_dwi, or all of --t1 --aparc --b0_to_t1")
    os.makedirs(a.out_dir, exist_ok=True)
    rep = Report()

    # -------------------------------------------------------------------------
    section(1, "File inventory",
            "Every path must exist before anything else is worth checking. "
            "Paths are printed in full so you can see which subject/session "
            "and which pipeline folder each file came from.")
    files = {k: getattr(a, k) for k in
             ["dwi", "bval", "bvec", "mask", "labels", "seg_dwi", "t1", "aparc",
              "rawavg", "b0_to_t1", "t1_to_b0", "epi_reg_out", "raw_bvec"]}
    missing = False
    for k, p in files.items():
        if p is None:
            continue
        ok = os.path.exists(p)
        missing |= not ok
        rep.add(1, f"{k:11s}", status(ok), p)
    if missing:
        raise SystemExit("\nMissing files -- fix paths before continuing.")

    labels = {int(k): v for k, v in json.load(open(a.labels)).items()}
    rep.info(1, "DSN labels in JSON", len(labels))
    order_ok = list(labels.keys()) == sorted(labels.keys())
    rep.add(1, "JSON keys in ascending numeric order", status(order_ok), order_ok, "True",
            note="dsn.py builds matrix rows from np.unique(seg) (sorted) but names "
                 "them in JSON order. If the JSON is not sorted, the CSV names are wrong.")

    # -------------------------------------------------------------------------
    section(2, "DWI image header",
            "nib.load() reads only the header; the voxel data stay on disk until "
            "you call get_fdata(). The header tells you the grid (shape, voxel "
            "size) and the affine, a 4x4 matrix mapping voxel indices (i,j,k) to "
            "scanner millimetres. Every other image used by the DSN must sit on "
            "exactly this grid or be resampled onto it.")
    dwi = nib.load(a.dwi)
    describe_image(dwi, "DWI", rep, 2)
    rep.add(2, "DWI is 4D", status(dwi.ndim == 4), dwi.ndim, "4")
    n_vol = dwi.shape[3]
    vox_mm = float(np.prod(dwi.header.get_zooms()[:3]))
    approx_gb = np.prod(dwi.shape) * 4 / 1e9
    rep.info(2, "memory to load as float32", f"{approx_gb:.2f} GB")

    # -------------------------------------------------------------------------
    section(3, "b-values and b-vectors (the gradient table)",
            "np.loadtxt reads the plain-text files. Column i of bval/bvec "
            "describes volume i of the DWI, so the counts must match exactly. "
            "dsn.py rounds b-values to the nearest 100 to group volumes into "
            "shells; each shell is fitted separately with spherical harmonics, "
            "which needs enough well-spread directions.")
    bvals_raw = np.loadtxt(a.bval).ravel()
    bvecs = np.loadtxt(a.bvec)
    fmt = "3 x N (FSL)"
    if bvecs.shape[0] != 3 and bvecs.shape[1] == 3:
        bvecs, fmt = bvecs.T, "N x 3 (transposed on load)"
    rep.info(3, "bvec file layout", fmt)
    rep.add(3, "number of bvals == DWI volumes", status(len(bvals_raw) == n_vol),
            f"{len(bvals_raw)} vs {n_vol}", "equal")
    rep.add(3, "number of bvecs == DWI volumes", status(bvecs.shape[1] == n_vol),
            f"{bvecs.shape[1]} vs {n_vol}", "equal")
    if len(bvals_raw) != n_vol or bvecs.shape[1] != n_vol:
        raise SystemExit("\nGradient table does not match DWI -- wrong bval/bvec file.")

    bvals = np.clip(np.rint(bvals_raw / 100) * 100, 0, None)
    b0 = bvals == 0
    rep.add(3, "number of b0 volumes", status(b0.sum() >= 1), int(b0.sum()), ">= 1",
            note="dsn.py divides every DW signal by the mean b0. With 0 b0s it crashes.")

    norms = np.linalg.norm(bvecs, axis=0)
    dw_norm_ok = np.all(np.abs(norms[~b0] - 1) < 0.02)
    rep.add(3, "non-b0 bvecs are unit length", status(dw_norm_ok),
            f"min {norms[~b0].min():.3f}, max {norms[~b0].max():.3f}", "1.00 +/- 0.02")

    shell_rows = []
    for b in np.unique(bvals[~b0]):
        sel = bvals == b
        v = bvecs[:, sel] / np.linalg.norm(bvecs[:, sel], axis=0)
        n = int(sel.sum())
        raw = bvals_raw[sel]
        # coverage: eigenvalues of the direction scatter matrix (~1/3 each if uniform)
        ev = np.linalg.eigvalsh((v @ v.T) / n)
        iso = ev.min() / ev.max()
        uniq = len(np.unique(np.round(np.abs(v.T), 3), axis=0))
        used = b >= a.min_shell
        n_coef = (a.sh_order + 1) * (a.sh_order + 2) // 2
        shell_rows.append(dict(b=b, n_dirs=n, raw_min=raw.min(), raw_max=raw.max(),
                               coverage=iso, unique=uniq, used_by_dsn=used))
        print(f"  shell b={b:.0f}: {n} volumes, raw b range {raw.min():.0f}-{raw.max():.0f}, "
              f"coverage {iso:.2f}, used by DSN: {used}")
        if used:
            rep.add(3, f"b={b:.0f} directions vs SH order {a.sh_order} ({n_coef} coefficients)",
                    "PASS" if n >= 2 * n_coef else ("WARN" if n >= n_coef else "FAIL"),
                    n, f">= {2 * n_coef} ideal, >= {n_coef} minimum",
                    note="Fewer directions than coefficients means the fit is "
                         "underdetermined and l=4 RISH comes mostly from the regulariser.")
            rep.add(3, f"b={b:.0f} direction coverage", status(iso > 0.5, warn=True),
                    f"{iso:.2f}", "> 0.5 (1.0 = perfectly uniform)",
                    note="Ratio of smallest to largest eigenvalue of the direction "
                         "scatter matrix. Low = directions bunched on part of the sphere.")
        if raw.max() - raw.min() > 60:
            rep.add(3, f"b={b:.0f} raw b-value spread", "WARN", f"{raw.max() - raw.min():.0f}",
                    "< 60", note="Large spread: rounding to 100 may merge or split shells.")
    pd.DataFrame(shell_rows).to_csv(os.path.join(a.out_dir, "shells.csv"), index=False)
    dsn_shells = [r["b"] for r in shell_rows if r["used_by_dsn"]]
    rep.add(3, "shells used by DSN", status(len(dsn_shells) >= 1), dsn_shells,
            f"b >= {a.min_shell:.0f}")
    rep.info(3, "DSN features per voxel (D)", 3 * len(dsn_shells),
             note="3 RISH values (l=0,2,4) per shell, concatenated across shells.")

    if a.raw_bvec:
        rv = np.loadtxt(a.raw_bvec)
        rv = rv if rv.shape[0] == 3 else rv.T
        cosang = np.abs(np.sum(rv[:, ~b0] * bvecs[:, ~b0], axis=0) /
                        (np.linalg.norm(rv[:, ~b0], axis=0) * norms[~b0]))
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        rep.add(3, "eddy rotation of bvecs (vs raw)", status(ang.max() < 10, warn=True),
                f"median {np.median(ang):.2f} deg, max {ang.max():.2f} deg",
                "small but non-zero if motion-corrected",
                note="All exactly 0 means the bvecs were NOT rotated for motion.")

    # -------------------------------------------------------------------------
    section(4, "Brain mask",
            "The mask decides which voxels enter every later step. It must be on "
            "the DWI grid (same shape AND affine), binary, and brain-sized.")
    mask_img = nib.load(a.mask)
    describe_image(mask_img, "mask", rep, 4)
    rep.add(4, "mask on DWI grid", status(same_grid(mask_img, dwi)),
            same_grid(mask_img, dwi), "True")
    mdat = np.asanyarray(mask_img.dataobj)
    uniq = np.unique(mdat)
    rep.add(4, "mask is binary", status(len(uniq) <= 2, warn=True), uniq[:5], "[0 1]")
    mask = mdat > 0
    vol_ml = mask.sum() * vox_mm / 1000
    rep.add(4, "mask volume", status(800 < vol_ml < 2200, warn=True), f"{vol_ml:.0f} mL",
            "~1000-1900 mL for an adult brain incl. cerebellum")

    # -------------------------------------------------------------------------
    section(5, "DWI signal quality",
            "get_fdata(dtype=float32) loads the voxel data; data[mask] turns the "
            "4D array into a (N_voxels, N_volumes) matrix, which is exactly how "
            "dsn.py works with it. We look for corrupt values, unstable b0s, "
            "bad volumes, and how close the highest shell is to the noise floor.")
    data = dwi.get_fdata(dtype=np.float32)
    X = data[mask]                                   # (N_vox, N_vol)
    rep.info(5, "masked signal matrix", X.shape)
    nonfinite = int((~np.isfinite(X)).sum())
    rep.add(5, "NaN/Inf values in mask", status(nonfinite == 0), nonfinite, "0")
    neg = float((X < 0).mean())
    rep.add(5, "fraction of negative values", status(neg < 0.01, warn=True), f"{neg:.4f}",
            "< 0.01", note="Denoising can leave small negatives; dsn.py clips them to 1e-6.")

    b0X = X[:, b0]
    b0_mean = b0X.mean(axis=1)
    b0_img_data = np.zeros(mask.shape, np.float32)
    b0_img_data[mask] = b0_mean
    b0_img = nib.Nifti1Image(b0_img_data, dwi.affine)
    nib.save(b0_img, os.path.join(a.out_dir, "mean_b0.nii.gz"))

    # b0 stability over the scan
    b0_series = b0X.mean(axis=0)
    idx_b0 = np.where(b0)[0]
    if len(idx_b0) >= 3:
        slope = np.polyfit(idx_b0, b0_series, 1)[0]
        drift = slope * (n_vol - 1) / b0_series.mean() * 100
        rep.add(5, "b0 signal drift over the scan", status(abs(drift) < 5, warn=True),
                f"{drift:+.1f} %", "|drift| < 5 %",
                note="Scanner heating lowers signal over time. Interleaved b0s let "
                     "you see it; large drift biases the S/S0 normalisation.")
    if b0.sum() >= 2:
        tsnr = b0_mean / np.clip(b0X.std(axis=1, ddof=1), 1e-6, None)
        rep.add(5, "b0 temporal SNR (median in mask)", status(np.median(tsnr) > 10, warn=True),
                f"{np.median(tsnr):.1f}", "> 10 (typically 15-40)")

    low_b0 = b0_mean < 0.05 * np.median(b0_mean)
    rep.add(5, "voxels with very low b0 (dropout)", status(low_b0.mean() < 0.02, warn=True),
            f"{low_b0.mean() * 100:.2f} %", "< 2 %",
            note="Near-zero b0 makes S/S0 explode; dsn.py then clips to 1.0. "
                 "Usually orbitofrontal / temporal-pole susceptibility dropout.")

    # per-volume check: can the OTHER directions of the shell predict this volume?
    S_norm_vol = (X / np.clip(b0_mean, 1.0, None)[:, None]).mean(axis=0)
    vol_ratio = np.ones(n_vol)
    for b in np.unique(bvals[~b0]):
        sel = np.where(bvals == b)[0]
        if len(sel) < 6:
            continue
        ratio = loo_volume_ratio(X[:, sel], b0_mean, bvecs[:, sel].T, b)
        vol_ratio[sel] = ratio
    outliers = [(int(i), float(bvals[i]), float(vol_ratio[i]))
                for i in np.where(np.abs(vol_ratio - 1) > 0.08)[0]]
    rep.add(5, "outlier volumes (signal off by > 8 % from neighbours' prediction)",
            status(len(outliers) == 0, warn=True),
            ", ".join(f"vol {i} (b={b:.0f}, x{r:.2f})" for i, b, r in outliers) or "none",
            "none",
            note="Each volume is predicted from the other directions of its shell "
                 "(leave-one-out spherical-harmonic fit). A whole volume that is "
                 "too dark/bright = motion spike, slice dropout, or wrong bval.")
    rep.info(5, "volume prediction ratio range",
             f"{vol_ratio[~b0].min():.3f} - {vol_ratio[~b0].max():.3f}",
             note="1.00 = volume exactly as predicted by its neighbours.")

    shell_med = {}
    for b in dsn_shells:
        sel = bvals == b
        shell_med[b] = float(np.median(X[:, sel].mean(axis=1) / np.clip(b0_mean, 1.0, None)))
    meds = [shell_med[b] for b in dsn_shells]
    mono = all(np.diff(meds) < 0) if len(meds) > 1 else True
    rep.add(5, "median S/S0 decreases with b", status(mono),
            ", ".join(f"b{b:.0f}={m:.3f}" for b, m in shell_med.items()), "monotonic decrease",
            note="If not, bvals are mis-assigned to volumes or the shells are swapped.")

    for b in dsn_shells:
        sel = bvals == b
        ratio_ge1 = float(((X[:, sel] / np.clip(b0_mean, 1.0, None)[:, None]) >= 1.0).mean())
        rep.add(5, f"b={b:.0f}: DW signal >= b0 (gets clipped)", status(ratio_ge1 < 0.01, warn=True),
                f"{ratio_ge1 * 100:.2f} %", "< 1 %")

    if b0.sum() >= 2 and dsn_shells:
        sigma = np.median(b0X.std(axis=1, ddof=1))
        bmax = max(dsn_shells)
        snr_hi = np.median(X[:, bvals == bmax]) / sigma
        rep.add(5, f"single-volume SNR at b={bmax:.0f}", status(snr_hi > 3, warn=True),
                f"{snr_hi:.1f}", "> 3",
                note="Below ~3 the signal sits on the Rician noise floor, so RISH at "
                     "this shell partly measures noise. Consider excluding the shell.")

    # signal figure
    fig, ax = plt.subplots(1, 3, figsize=(18, 4))
    ax[0].plot(idx_b0, b0_series, "o-")
    ax[0].set(title="Mean b0 signal vs acquisition order", xlabel="volume index", ylabel="mean b0")
    for b in np.unique(bvals):
        sel = np.where(bvals == b)[0]
        ax[1].scatter(sel, S_norm_vol[sel], s=12, label=f"b={b:.0f}")
    for i, _, _ in outliers:
        ax[1].scatter(i, S_norm_vol[i], s=90, facecolors="none", edgecolors="r")
    ax[1].set(title="Mean S/S0 per volume (red = outlier)", xlabel="volume index", ylabel="S/S0")
    ax[1].legend(fontsize=7, ncol=2)
    ax[2].scatter(np.where(~b0)[0], vol_ratio[~b0], s=12)
    ax[2].axhspan(0.92, 1.08, color="g", alpha=0.15)
    ax[2].set(title="Measured / predicted from neighbours", xlabel="volume index", ylabel="ratio")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "fig_signal.png"), dpi=110)
    plt.close(fig)

    # gradient figure
    nb = len(shell_rows)
    fig = plt.figure(figsize=(3.2 * nb, 3.4))
    for k, r in enumerate(shell_rows):
        v = bvecs[:, bvals == r["b"]]
        axk = fig.add_subplot(1, nb, k + 1, projection="3d")
        axk.scatter(*v, s=10)
        axk.scatter(*-v, s=10, alpha=0.3)
        axk.set_title(f"b={r['b']:.0f} ({r['n_dirs']})", fontsize=9)
        axk.set_axis_off()
    fig.savefig(os.path.join(a.out_dir, "fig_gradients.png"), dpi=110)
    plt.close(fig)

    # -------------------------------------------------------------------------
    if a.seg_dwi is None:
        section(6, "Anatomy: T1 and FreeSurfer parcellation",
                "aparc+aseg.mgz is loaded with nib.load like a NIfTI. It lives in "
                "FreeSurfer's conformed space, so it is first resampled (nearest "
                "neighbour, order=0, so labels stay integers) onto the native T1 "
                "grid that the epi_reg matrices were estimated on.")
        t1 = nib.load(a.t1)
        describe_image(t1, "T1", rep, 6)
        aparc = nib.load(a.aparc)
        describe_image(aparc, "aparc+aseg", rep, 6)
        if a.rawavg:
            raw = nib.load(a.rawavg)
            rep.add(6, "FreeSurfer rawavg on T1 grid", status(same_grid(raw, t1)),
                    same_grid(raw, t1), "True",
                    note="False means FreeSurfer was run on a different T1 (e.g. "
                         "another session); you then need an extra T1->T1 transform.")
        ap_data = np.asanyarray(aparc.dataobj).astype(np.int32)
        present = set(np.unique(ap_data).tolist())
        absent = [labels[k] for k in labels if k not in present]
        rep.add(6, "all DSN labels present in aparc+aseg", status(not absent),
                absent if absent else "all present", "all present")
        cc_present = any(l in present for l in range(251, 256))
        rep.info(6, "corpus callosum labels (251-255) present", cc_present)
        vox_ap = float(np.prod(aparc.header.get_zooms()[:3]))
        vols = {labels[k]: int((ap_data == k).sum() * vox_ap) for k in labels}
        smallest = sorted(vols.items(), key=lambda x: x[1])[:5]
        rep.info(6, "smallest regions in T1 space (mm^3)",
                 ", ".join(f"{n}={v}" for n, v in smallest))

        if same_grid(aparc, t1):
            seg_t1 = aparc
        else:
            seg_t1 = resample_from_to(aparc, t1, order=0)
        nib.save(seg_t1, os.path.join(a.out_dir, "aparc+aseg_T1.nii.gz"))

        # ---------------------------------------------------------------------
        section(7, "Registration T1 -> DWI",
                "np.loadtxt reads each 4x4 FLIRT matrix. We check they are a "
                "rigid pair of inverses, reproduce FSL's own epi_reg output to "
                "prove we apply them correctly, then move the labels onto the "
                "DWI grid.")
        M_b0_t1 = np.loadtxt(a.b0_to_t1)
        if a.t1_to_b0:
            M_t1_b0 = np.loadtxt(a.t1_to_b0)
            err = np.abs(np.linalg.inv(M_b0_t1) - M_t1_b0).max()
            rep.add(7, "T1->b0 matrix is inverse of b0->T1", status(err < 1e-3),
                    f"{err:.2e}", "< 1e-3")
        else:
            M_t1_b0 = np.linalg.inv(M_b0_t1)
            rep.info(7, "T1->b0 matrix", "computed as inverse of b0->T1")
        sv = np.linalg.svd(M_b0_t1[:3, :3], compute_uv=False)
        rep.add(7, "matrix is rigid (singular values ~1)",
                status(np.all(np.abs(sv - 1) < 0.02), warn=True),
                np.round(sv, 4), "1.00 +/- 0.02",
                note="epi_reg is 6-DOF (rotation + translation). Scaling/shear "
                     "would mean a different (affine) registration was used.")
        U, _, Vt = np.linalg.svd(M_b0_t1[:3, :3])
        R = U @ Vt
        angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        rep.info(7, "rotation / translation (FSL frame)",
                 f"{angle:.1f} deg, {np.linalg.norm(M_b0_t1[:3, 3]):.1f} mm",
                 note="Translation is in FSL's corner-origin frame, so large values are normal.")

        if a.epi_reg_out:
            ref = nib.load(a.epi_reg_out)
            rep.add(7, "epi_reg.nii.gz on T1 grid", status(same_grid(ref, t1)),
                    same_grid(ref, t1), "True",
                    note="Confirms which T1 epi_reg used as its reference.")
            mine = flirt_apply(b0_img, t1, M_b0_t1, order=1)
            refd = ref.get_fdata(dtype=np.float32)
            m = (refd > 0) & (mine > 0)
            r = np.corrcoef(refd[m], mine[m])[0, 1]
            rep.add(7, "our b0->T1 vs FSL's epi_reg.nii.gz (correlation)",
                    status(r > 0.9), f"{r:.3f}", "> 0.9",
                    note="Low = the b0 used by epi_reg was on a different grid, or "
                         "the matrix convention is being applied wrongly.")

        seg_data = flirt_apply(seg_t1, b0_img, M_t1_b0, order=0).astype(np.int16)
        seg_img = nib.Nifti1Image(seg_data, dwi.affine)
        seg_img.set_data_dtype(np.int16)
        seg_path = os.path.join(a.out_dir, "aparc+aseg_dwi.nii.gz")
        nib.save(seg_img, seg_path)
        rep.info(7, "saved DWI-space parcellation", seg_path)
    else:
        section(6, "Anatomy", "Skipped: --seg_dwi was given.")
        section(7, "Parcellation on DWI grid",
                "The given parcellation must already be on the DWI grid.")
        seg_img = nib.load(a.seg_dwi)
        describe_image(seg_img, "seg", rep, 7)
        rep.add(7, "seg on DWI grid", status(same_grid(seg_img, dwi)),
                same_grid(seg_img, dwi), "True")
        seg_data = np.asanyarray(seg_img.dataobj).astype(np.int16)
        seg_path = a.seg_dwi

    brain = seg_data > 0
    frac_in = (brain & mask).sum() / max(brain.sum(), 1)
    rep.add(7, "labelled voxels inside DWI mask", status(frac_in > 0.95, warn=True),
            f"{frac_in:.3f}", "> 0.95")
    vent = np.isin(seg_data, [4, 43]) & mask
    wm = np.isin(seg_data, [2, 41]) & mask
    if vent.any() and wm.any():
        ratio = b0_img_data[vent].mean() / b0_img_data[wm].mean()
        rep.add(7, "b0 brightness ventricles / WM", status(ratio > 1.5), f"{ratio:.2f}",
                "> 1.5 (CSF is bright on b0)")

    # -------------------------------------------------------------------------
    section(8, "Tensor fit (DTI) -- orientation and tissue checks",
            "A quick DTI fit on b0 + one low shell gives FA and the main fibre "
            "direction per voxel. White matter must be more anisotropic than "
            "cortex (a registration check), and the corpus callosum must run "
            "left-right (a gradient-table check). RISH features are invariant to "
            "rotations/flips of the bvecs, so a flipped axis does NOT change the "
            "DSN, but it would break tractography/SC on the same data.")
    low = [b for b in np.unique(bvals[~b0]) if 500 < b <= 1500]
    if not low:
        low = [np.unique(bvals[~b0])[0]]
    sel = b0 | np.isin(bvals, low)
    gtab = gradient_table(bvals[sel], bvecs=bvecs[:, sel].T)
    tfit = dti.TensorModel(gtab).fit(data[..., sel], mask=mask)
    fa = np.nan_to_num(tfit.fa)
    nib.save(nib.Nifti1Image(fa.astype(np.float32), dwi.affine),
             os.path.join(a.out_dir, "fa.nii.gz"))
    rep.info(8, "DTI fitted on shells", [0] + [float(b) for b in low])
    del data

    ctx = (seg_data >= 1000) & mask
    if wm.any() and ctx.any():
        fa_wm, fa_ctx = np.median(fa[wm]), np.median(fa[ctx])
        rep.add(8, "median FA white matter", status(0.25 < fa_wm < 0.7, warn=True),
                f"{fa_wm:.3f}", "0.3-0.6")
        rep.add(8, "median FA cortex", status(fa_ctx < 0.3, warn=True), f"{fa_ctx:.3f}",
                "0.1-0.25 (higher = WM partial volume)")
        rep.add(8, "FA WM / cortex", status(fa_wm / fa_ctx > 1.5), f"{fa_wm / fa_ctx:.2f}",
                "> 1.5", note="Near 1 means labels are misaligned with the DWI.")
    cc = np.isin(seg_data, range(251, 256)) & mask & (fa > 0.3)
    if cc.sum() >= 10:
        codes = nib.aff2axcodes(dwi.affine)
        lr_axis = [i for i, c in enumerate(codes) if c in "LR"][0]
        e1 = np.abs(tfit.evecs[..., :, 0][cc])
        frac_lr = (np.argmax(e1, axis=1) == lr_axis).mean()
        rep.add(8, "corpus callosum fibres run left-right", status(frac_lr > 0.6, warn=True),
                f"{frac_lr:.2f} of CC voxels", "> 0.6",
                note="Low = bvec axes swapped. Harmless for DSN (RISH is rotation-"
                     "invariant), but fix it before any tractography.")

    # -------------------------------------------------------------------------
    section(9, "Region-level readiness for the DSN",
            "This repeats dsn.py's feature extraction (same normalisation, SH "
            "order and regularisation) and inspects each region's point cloud. "
            "The KL estimator compares nearest-neighbour distances, so each "
            "region needs many more voxels than features, and should not be "
            "dominated by clipped or partial-volume voxels.")
    keep = np.isin(seg_data, list(labels.keys())) & mask
    seg_v = seg_data[keep]
    Xk = X[keep[mask]]                       # rows of X that are labelled
    b0k = b0_mean[keep[mask]]
    feats, clipped = [], np.zeros(len(seg_v), bool)
    for b in dsn_shells:
        s = bvals == b
        r, norm = rish_one_shell(Xk[:, s], b0k, bvecs[:, s].T, b, sh_order=a.sh_order)
        feats.append(r)
        clipped |= (norm >= 1.0).mean(axis=1) > 0.5
    F = np.concatenate(feats, axis=1)
    D = F.shape[1]
    rep.info(9, "feature matrix (voxels x features)", F.shape)
    rep.add(9, "features finite", status(np.isfinite(F).all()), bool(np.isfinite(F).all()), "True")

    rows = []
    fa_k = fa[keep]
    for lab, name in labels.items():
        m = seg_v == lab
        n = int(m.sum())
        row = dict(label=lab, region=name, n_voxels=n, n_over_D=n / D if D else np.nan,
                   pct_clipped=100 * clipped[m].mean() if n else np.nan,
                   mean_FA=float(fa_k[m].mean()) if n else np.nan)
        for j, b in enumerate(dsn_shells):
            row[f"R0_b{b:.0f}"] = float(np.median(F[m, 3 * j])) if n else np.nan
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(a.out_dir, "region_table.csv"), index=False)

    unusable = tab.loc[tab.n_voxels < 2, "region"].tolist()
    rep.add(9, "regions with < 2 voxels (dsn.py will crash)", status(not unusable),
            unusable if unusable else "none", "none")
    thin = tab.loc[(tab.n_voxels >= 2) & (tab.n_voxels < 10 * D)]
    rep.add(9, f"regions with < 10 x D = {10 * D} voxels", status(thin.empty, warn=True),
            ", ".join(f"{r.region}({r.n_voxels})" for r in thin.itertuples()) or "none",
            "none", note="Their edges will be the noisiest; consider fewer shells "
                         "(smaller D) or treat them with caution.")
    clip_bad = tab.loc[tab.pct_clipped > 10]
    rep.add(9, "regions with > 10 % clipped voxels", status(clip_bad.empty, warn=True),
            ", ".join(f"{r.region}({r.pct_clipped:.0f}%)" for r in clip_bad.itertuples()) or "none",
            "none", note="Usually b0 dropout regions; their features are partly artefact.")
    ctx_rows = tab[tab.label >= 1000]
    pv = ctx_rows.loc[ctx_rows.mean_FA > 0.3]
    rep.add(9, "cortical regions with mean FA > 0.3", status(pv.empty, warn=True),
            ", ".join(f"{r.region}({r.mean_FA:.2f})" for r in pv.itertuples()) or "none",
            "none", note="High FA in cortex = white-matter partial volume, so that "
                         "region's 'cortical' features are partly white matter.")
    if len(dsn_shells) > 1:
        r0 = tab.loc[tab.n_voxels >= 2, [f"R0_b{b:.0f}" for b in dsn_shells]].to_numpy()
        ok_rows = np.all(np.diff(r0, axis=1) < 0, axis=1)
        rep.add(9, "regions where R0 decreases with b", status(ok_rows.mean() > 0.95, warn=True),
                f"{ok_rows.sum()}/{len(ok_rows)}", "all")

    # -------------------------------------------------------------------------
    # Figures: overlay + region sizes
    zs = np.linspace(0.25, 0.8, 5).astype(float) * seg_data.shape[2]
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    for k, z in enumerate(zs.astype(int)):
        ed = outline(seg_data[:, :, z])
        for row, (bg, cm) in enumerate([(b0_img_data, "gray"), (fa, "gray")]):
            axk = axes[row, k]
            axk.imshow(bg[:, :, z].T, cmap=cm, origin="lower")
            axk.imshow(np.ma.masked_where(~ed.T, ed.T), cmap="autumn", origin="lower")
            axk.set_title(f"{'b0' if row == 0 else 'FA'}  z={z}", fontsize=9)
            axk.axis("off")
    fig.suptitle("Parcellation outlines on mean b0 (top) and FA (bottom)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "fig_overlay.png"), dpi=110)
    plt.close(fig)

    ts = tab.sort_values("n_voxels")
    fig, axk = plt.subplots(figsize=(8, 14))
    axk.barh(ts.region, ts.n_voxels, color=np.where(ts.n_voxels < 10 * D, "tab:red", "tab:blue"))
    axk.axvline(10 * D, ls="--", c="k", lw=1, label=f"10 x D = {10 * D}")
    axk.set(xscale="log", xlabel="voxels in DWI space", title="Region sizes")
    axk.tick_params(axis="y", labelsize=6)
    axk.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "fig_region_sizes.png"), dpi=110)
    plt.close(fig)

    # -------------------------------------------------------------------------
    section(10, "Summary", "Fix every FAIL before running dsn.py. Read every WARN.")
    df = pd.DataFrame(rep.rows)
    df.to_csv(os.path.join(a.out_dir, "qc_report.csv"), index=False)
    counts = df.status.value_counts().to_dict()
    print(f"  PASS {counts.get('PASS', 0)}   WARN {counts.get('WARN', 0)}   "
          f"FAIL {counts.get('FAIL', 0)}   INFO {counts.get('INFO', 0)}")
    for _, r in df[df.status.isin(["FAIL", "WARN"])].iterrows():
        print(f"  [{r.status}] step {r.step}: {r.check} -> {r.value}")
    print(f"\n  Outputs in {a.out_dir}:")
    for f in sorted(os.listdir(a.out_dir)):
        print(f"    {f}")
    if counts.get("FAIL", 0) == 0:
        print(f"\n  Ready for DSN. Use --seg_path {seg_path}")
    else:
        print("\n  NOT ready for DSN -- resolve the FAIL items above.")


if __name__ == "__main__":
    main()