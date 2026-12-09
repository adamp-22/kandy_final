# Phase 1 and Phase 2 extension

Gabor's notebooks: MobileNetV2 and ResNet18 trained and analysed on a different dataset of real and fake face photos. The images are used at 224 × 224 pixels instead of CIFAKE's 32 × 32, so this extension gives a feeling for how training and model behaviour look at a higher resolution. It is not part of the CIFAKE pipeline in `phase1/` and `phase2/`.

- `Phase1_MobileNetV2.ipynb`, `Phase1_ResNet18.ipynb`: training and Phase 1 analysis
- `Phase2_MobileNetV2.ipynb`, `Phase2_Resnet18.ipynb`: Phase 2 analysis
- `vis4ai_phase2_metrics.csv`, `vis4ai_phase2_resnet18_metrics.csv`: results written by the Phase 2 notebooks

To run them, set `DATASET_DIR` in each notebook to the local path of the face dataset.
