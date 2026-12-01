#!/bin/bash

ROOT=/media/volume/MRI/data/Brain_Cord_MultiShell
FS=$ROOT/derivatives/freesurfer/sub-01/fs/mri
T1=$ROOT/sub-01/ses-01/anat/sub-01_ses-01_acq-brain_T1w.nii.gz
REG=$ROOT/derivatives/registration-tools/sub-01/ses-01/anat
DWI=$ROOT/derivatives/dwi-preproc/sub-01/ses-01/dwi
P=$DWI/sub-01_ses-01_acq-brain_desc-preproc
OUT=$ROOT/derivatives/dsn/sub-01/ses-01; mkdir -p $OUT
ls $T1 $OUT/aparc+aseg_T1.nii.gz $REG/epi_reg.mat    # all three should exist

# python ~/Neural-Representation/DSN/apply_epireg.py \
#   --t1 $T1 --seg_t1 $OUT/aparc+aseg_T1.nii.gz \
#   --dwi ${P}_dwi.nii.gz --bval ${P}_dwi.bval --mask ${P}_mask.nii.gz \
#   --b0_to_t1 $REG/epi_reg.mat --t1_to_b0 $REG/epi_reg_T12b0.mat \
#   --epi_reg_out $REG/epi_reg.nii.gz \
#   --labels ~/Neural-Representation/DSN/dk-label.json \
#   --out_seg $OUT/aparc+aseg_dwi.nii.gz \
#   --qc_png $OUT/qc_parc_on_b0.png


python ~/Neural-Representation/DSN/dsn.py \
  --dwi_path    ${P}_dwi.nii.gz \
  --bval_path   ${P}_dwi.bval \
  --bvec_path   ${P}_dwi.bvec \
  --seg_path    $OUT/aparc+aseg_dwi.nii.gz \
  --mask_path   ${P}_mask.nii.gz \
  --annot_path  ~/Neural-Representation/DSN/dk-label.json \
  --output_path $OUT/sub-01_ses-01_dsn.csv


cp /media/volume/MRI/data/Brain_Cord_MultiShell/derivatives/dsn/sub-01/ses-01/aparc+aseg_T1.nii.gz
cp /media/volume/MRI/data/Brain_Cord_MultiShell/derivatives/dsn/sub-01/ses-01/aparc+aseg_dwi.nii.gz  
cp /media/volume/MRI/data/Brain_Cord_MultiShell/derivatives/dsn/sub-01/ses-01/qc_parc_on_b0.png  
cp /media/volume/MRI/data/Brain_Cord_MultiShell/derivatives/dsn/sub-01/ses-01/sub-01_ses-01_dsn.csv  