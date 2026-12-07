# Saved data used by the Phase 2 notebooks

These files let a reader run the Phase 2 notebooks without CIFAKE or the trained weights. The notebooks compute their tables and draw their plots from these arrays.

| File | Contents |
| --- | --- |
| `phase2_cohort.npz` | The fixed cohort: 2,000 validation images (1,000 FAKE, 1,000 REAL, NumPy seed 20261103) with labels, object classes and their validation row numbers. |
| `cnn_phase2_bundle.npz` | CNN measurements on the cohort: logits under six edits, Grad-CAM maps, low-/high-pass logits, layer-probe scores, logits for every training epoch, projection coordinates, t-SNE positions, nearest-neighbour indices into 10,000 training images (with their labels, object classes and gallery thumbnails), frequency-split gradients and first-layer weights. |
| `resnet_phase2_bundle.npz` | The same measurements for ResNet18 (without the first-layer weights). |

FAKE is label 0 and REAL is label 1; a negative REAL logit predicts FAKE. The six conditions are original, blur 0.6 px, resize 28 px, JPEG quality 60, Gaussian noise σ 0.10 and sharpen 200%, with the Phase 1 definitions. Each notebook's `RUN_ANALYSIS = True` path contains the code that produced its bundle.
