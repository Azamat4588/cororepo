# Segmentation-assisted weighted fusion of YOLO and U-Net detectors for coronary stenosis detection

Code and result files for the article by Quchqorov, Kurniawan, Masharipova and Choo Wou Onn.

## Contents
- `code/fusion_utils.py`: box fusion (proposed rule, conventional WBF, NMS, Soft-NMS), vessel-consistency gate, mask-to-box conversion, mAP evaluation, paired bootstrap.
- `code/01_predict_main.py`: runs YOLOv8n, the stenosis U-Net and the vessel U-Net on the ARCADE stenosis val/test images and caches the predictions.
- `code/02_experiments_main.py`: fusion comparison, cluster statistics, operating points, gate and mask-to-box sensitivity (reads the cache).
- `code/03_ensemble_bootstrap.py`: five-member ensemble and its paired bootstrap intervals.
- `configs/hybrid_config.json`: fusion parameters. `results/`: original GPU result file and the outputs of the scripts above, including the image-overlap check between the vessel and stenosis tasks.

## Data and weights
ARCADE (Popov et al.) is public; download it from its original source and follow its licence. Trained weights are deposited separately (see the archive DOI). The scripts expect images under `/tmp/in/stenosis/{val,test}` and weights in a folder given by `CS_WEIGHTS`; edit the paths at the top of each script.

## Note
The results in `results/*.json` other than `results_original_gpu.json` were recomputed on a CPU (Ultralytics 8.4.225) and differ from the original GPU run (Ultralytics 8.4.197, Tesla T4) by about 0.005 mAP50.

## Licence
Code: MIT (placeholder, the authors should confirm). Model weights and any ARCADE-derived files follow the ARCADE licence.
