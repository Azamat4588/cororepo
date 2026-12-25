# Segmentation-assisted weighted fusion of YOLO and U-Net detectors for coronary stenosis detection

Code and result files for the article by Quchqorov, Kurniawan, Masharipova and Choo Wou Onn.

## Contents
- `code/fusion_utils.py`: box fusion (proposed rule, conventional WBF, NMS, Soft-NMS), vessel-consistency gate, mask-to-box conversion, mAP evaluation, paired bootstrap.
- `code/01_predict_main.py`: runs YOLOv8n, the stenosis U-Net and the vessel U-Net on the ARCADE stenosis val/test images and caches the predictions.
- `code/02_experiments_main.py`: fusion comparison, cluster statistics, operating points, gate and mask-to-box sensitivity (reads the cache).
- `code/03_ensemble_bootstrap.py`: five-member ensemble and its paired bootstrap intervals.
- `code/reviewer.py`: helper module imported by the scripts above (data loading, fusion variants, gate, evaluation, ensemble experiments). Comments and some labels are in Uzbek.
- `code/04_vessel_mask_quality.py`: vessel-mask quality in lesion-centred windows (Section 4.3); output `results/vessel_mask_quality.json`.
- `results/five_seed_summary.csv`: per-seed test results of the five-seed repetition (Table 4b of the article), the summary file produced by the Kaggle run, at full precision (the article reports three decimals). The raw per-seed output files are not part of this repository, and the library versions of those runs were not recorded. The run log shows Python 3.13 (the original experiment used Python 3.12.13). The notebook installed ultralytics and segmentation-models-pytorch with pip at run time without version pins; from the run date and the PyPI release history these were ultralytics 8.4.253 or 8.4.254 and segmentation-models-pytorch 0.6.0 (reconstructed, not logged). torch, numpy and opencv versions were not recorded (the Kaggle image of 16 November 2026, which also had Python 3.13, contained torch 2.11.0+cu130, numpy 2.1.3 and opencv 4.14.0).
- `configs/hybrid_config.json`: fusion parameters. `results/`: original GPU result file and the outputs of the scripts above, including the image-overlap check between the vessel and stenosis tasks.

## Data and weights
ARCADE (Popov et al.) is public; download it from its original source and follow its licence. Trained weights: https://doi.org/10.5281/zenodo.25544535. The scripts expect images under `/tmp/in/stenosis/{val,test}` and weights in a folder given by `CS_WEIGHTS`; edit the paths at the top of each script.

## Note
The results in `results/*.json` other than `results_original_gpu.json` were recomputed on a CPU (Ultralytics 8.4.225) and differ from the original GPU run (Ultralytics 8.4.197, Tesla T4) by about 0.005 mAP50.

## Licence
Code: MIT (placeholder, the authors should confirm). Model weights and any ARCADE-derived files follow the ARCADE licence.
