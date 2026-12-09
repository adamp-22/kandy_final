# Kandy

Can small image changes fool an AI-image detector, and what did the detector learn? We compare a CNN trained from scratch with a ResNet18 trained further on CIFAKE.

## Notebooks

**Phase 1: how do the models behave?** Open these in order:

1. [Data exploration](phase1/01_data_exploration.ipynb)
2. [CNN training and visualizations](phase1/02_cnn_training_and_visualization.ipynb)
3. [ResNet18 training and visualizations](phase1/03_resnet18_finetuning_and_visualization.ipynb)

The Phase 1 notebooks include training code, learning curves, model selection, and the results after changing the images.

**Phase 2: what did the models learn?**

1. [CNN: what it learned](phase2/01_cnn_what_it_learned.ipynb)
2. [ResNet18: what it learned](phase2/02_resnet18_what_it_learned.ipynb)

Both Phase 2 notebooks have the same sections, and every question comes from a Phase 1 result. Part A uses standard plots from the lectures and Lab 4: a partial dependence plot with ICE curves for low-/high-pass filtering, class × neuron heatmaps across layers with linear probes, the most class-selective neurons with their top images and saliency, nearest training neighbours, and every training checkpoint. Part B uses more complex views: a projection whose x-axis is the decision (checked against distances and K-means in the full space), a Jaccard matrix of active neurons, which frequencies the model's gradient reacts to, and a comparison of three explanation methods (Grad-CAM, input × gradient and occlusion). The ResNet18 notebook ends with a table comparing both models.

The saved outputs are visible on GitHub.

**Phase 1 and Phase 2 extension:** Gabor trained and analysed MobileNetV2 and ResNet18 on a different dataset of real and fake face photos, at 224 × 224 pixels instead of CIFAKE's 32 × 32. This gives us a feeling for how training and model behaviour look at a higher resolution. The notebooks are in [`phase_1_and_phase_2_extension/`](phase_1_and_phase_2_extension/README.md).

## Report and presentation

- [AI interaction records](ai-interactions/README.md): which parts were made with AI
- [Phase 1 AI-assisted visualization report](ai-interactions/ai_reflection_midpoint.md)
- [Phase 2 AI-assisted visualization report](ai-interactions/ai_reflection_phase2.md)
- [Phase 2 prompts for the AI-assisted plots](ai-interactions/ai_prompts_phase2.md)
- [Phase 1 five-minute presentation](presentations/Phase_1_5min.pptx)
- [Final ten-minute presentation](presentations/Final_10min.pdf)
- [Team information](team-info.json) and [workload split](workload.json)

## Running the notebooks

Install the packages with `python -m pip install -r requirements.txt`, then open the notebooks in Jupyter or VS Code.

Run All uses the saved results in `phase1/data/`. It does not need the full dataset or trained weights. [The data guide](phase1/data/README.md) explains the saved files.

To train again, download [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images). Put its `train/` and `test/` folders in `data/cifake/`, run `python phase1/prepare_data.py` from this folder, and set `RUN_TRAINING = True` in a model notebook. New runs save to their own folders. The submission plots continue to show the recorded experiment.

The Phase 2 notebooks read their saved measurements from `phase2/data/` ([data guide](phase2/data/README.md)). `RUN_ANALYSIS = True` recomputes them; this needs the prepared split and the recorded runs' weights with one checkpoint per epoch, which are not in this repository. Gradients are computed on the CPU, because the Apple GPU returned wrong gradients for larger batches.


## Team

| Name | GitHub |
| --- | --- |
| G.L. | [LordNassel](https://github.com/LordNassel) |
| Adam Parkanyi | [adamp-22](https://github.com/adamp-22) |
