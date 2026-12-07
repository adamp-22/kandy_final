# Phase II: AI interaction log (one session)

This log records **one actual AI-assisted session** on 7 December 2026, using Claude (Anthropic) in Claude Code. In that session the assistant wrote `phase2/01_cnn_what_it_learned.ipynb`, `phase2/02_resnet18_what_it_learned.ipynb`, `phase2/helpers.py` and the saved measurements in `phase2/data/`. **Both Part A ("standard visualizations") and Part B were produced in this session**, so neither part is work done without AI.

## Prompts

The student's requests in this session, verbatim:

> "okay and is the pahse 2 done as well"

The assistant compared the repository with the plan in the README and listed what was missing: frequency analysis, nearest neighbours, training checkpoints, measured object/background shares, the Phase II log and the final presentation.

> "okay please create for phase 2 a human -plot part like for pahse 1 and more compelx phase 2 visualizations"

The assistant read the Phase I notebooks, the assignment slides and lectures 02–05, then built the two notebooks with the same Part A / Part B structure as Phase I.

## Suggestions accepted, refined or rejected

| # | Step | Decision | Why |
| --- | --- | --- | --- |
| 1 | Reuse a fixed 2,000-image validation cohort and the exact Phase I edits | **Accepted** | The cohort's pixel checksum and all six conditions' logits matched the saved Phase I results exactly (zero difference), so Phase II numbers are comparable with Phase I. |
| 2 | Compute Grad-CAM and input gradients on the Apple GPU (MPS) | **Rejected after checking** | With batches of 50 or more, MPS returned all-zero or wrong gradients for most images. CPU gradients matched finite differences (correlation 0.994), so every gradient now runs on the CPU. Batches of 2 matched the CPU. |
| 3 | Measure "object vs. background" with Grad-CAM | **Refined** | CIFAKE has no object masks. We use the central 16×16 pixels as a stated object proxy and compare with the 25% expected from an even map. We do not claim object segmentation. |
| 4 | Show the representation with a plain PCA or t-SNE before and after the edit | **Refined** | Separate maps can move points for reasons unrelated to the edit (the same lesson as Phase I, B3). The main view is a decision-aligned projection whose x-axis is exactly the logit, so crossing x = 0 is crossing the threshold. t-SNE stays as a neighbourhood-only view, fitted once on originals and blurred images together, with the lecture's caveats. |
| 5 | Nearest neighbours with cosine distance | **Rejected** | Post-ReLU feature vectors can be all zero, and the final layer reads raw features linearly, so Euclidean distance matches what the classifier uses. |
| 6 | B3 first draft: scatter of each fake's high-frequency gradient share against its score after blur | **Rejected** | The relationship was weak (Spearman ρ = −0.23) and the summary share stayed near neutral (67–71% vs 66%). It looked like evidence without explaining much. |
| 7 | Replace it with path-integrated gradients split into frequency rings (Parseval's theorem) | **Accepted** | The ring contributions add up to the measured logit change for each edit; the CNN check was within 2–6%. This shows how many logit units of each edit's effect come from each scale. |
| 8 | Condition colours | **Refined** | REAL blue and FAKE vermillion stay reserved for labels. The five edits use a separate categorical palette that passed a colour-vision-deficiency validator. Its contrast warning is handled with direct labels and markers. |
| 9 | Interpreting an earlier ablation of CNN channel 11 | **Refined** | The frequency response shows that channel 11 is a coarse (low-frequency) filter. The text says the result is *consistent with* the B3 picture and that this role was not tested directly. |

## Failure patterns observed

- **Silent numerical errors.** Wrong GPU gradients still produce plausible-looking heatmaps and curves. Only an independent check (CPU against finite differences) exposed the problem.
- **Weak statistics presented as findings.** A single summary number (the high-frequency gradient share) varied little and nearly hid the effect; the full frequency profile and an exact decomposition were needed.
- **Over-reading a projection.** t-SNE gaps and cluster sizes invite conclusions the method cannot support; the text reads only neighbourhoods.
- **Over-reading one channel.** A large ablation effect tempts a story ("channel 11 is the shortcut") that its frequency response contradicts.

## Practices worth keeping

- Reproduce the previous phase's numbers before adding new analyses.
- Validate gradients against finite differences on the hardware you use.
- Prefer views whose axes have a stated meaning (logit, frequency, epoch) over unlabelled embeddings.
- Check that a decomposition adds up (completeness) before interpreting its parts.
- State the proxy, cohort size and seed beside every figure.
