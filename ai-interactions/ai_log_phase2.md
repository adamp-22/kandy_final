# Phase II: AI interaction log (Part B · AI-assisted plots)

This log covers Part B of our two Phase 2 notebooks, [`01_cnn_what_it_learned.ipynb`](../phase2/01_cnn_what_it_learned.ipynb) and [`02_resnet18_what_it_learned.ipynb`](../phase2/02_resnet18_what_it_learned.ipynb), and the CNN vs ResNet18 table at the end of the ResNet18 notebook. We used Claude (Anthropic) in Claude Code.

The prompts are examples of how each plot was asked for, in the order we worked. They lead to the plots in the notebooks, but they are not word-for-word copies of our chat. What the AI returned, the problems we found and our decisions are what actually happened, and every number can be checked in the notebooks. Failure patterns and practices are in the [Phase 2 reflection](ai_reflection_phase2.md).

## B1. How do the edits move images inside the model?

**Prompt 1**

> "Show where the edited images end up inside the model, compared with the original images. Use the last hidden layer."

**AI output:** Separate PCA and t-SNE maps of the original and the edited images.

**Decision: rejected.** Separate maps can move points for reasons that have nothing to do with the edit, which we already saw in Phase 1 (B3). A point crossing a gap in t-SNE also doesn't mean that the model changed its answer.

**Prompt 2**

> "Show the last hidden layer as a 2D map where the x-axis is the model's decision (the REAL logit), so x = 0 is the threshold. For each edit, draw arrows for the same 40 fakes and 40 real photos, from the original image to the edited one."

**AI output:** A decision-aligned map. The x-axis is exactly the logit, and the y-axis is the largest remaining variation that the decision ignores. It has one panel per edit and a printed check that x equals the logit.

**Decision: accepted.** Crossing x = 0 really means crossing the decision threshold, so the map cannot mislead us about the decision.

**Prompt 3**

> "Some arrows are cut off. Make sure every arrow fits, and give the sharpen panel its own zoomed-out scale."

**AI output:** Axis limits computed from all arrows, and a separate scale for sharpening.

**Decision: accepted.** The sharpen arrows are much longer than the others and had squashed the other panels.

**Prompt 4**

> "Check the map in the full feature space: how far apart are the groups, and which K-means cluster does each group fall into?"

**AI output:** A table of average Euclidean distances between four groups (up to 400 images each), and K-means with two clusters on all 2,000 original images.

**Decision: accepted.** A 2D map can make groups look closer than they are. The full-space check agrees with the map: in ResNet18, blurred fakes that fool the model are 9.0 away from real photos and 31.0 from fakes, and all of them fall in the real photos' cluster.

**Prompt 5**

> "Write 'What we see' and 'What it means' for B1. Only use numbers that are printed in the output."

**AI output:** Two short paragraphs for each model.

**Decision: adjusted.** One sentence said that noise "barely moves" fakes in ResNet18. The output shows a median change of +6.3 in the logit, even though only 1% of the caught fakes cross to REAL. We rewrote the sentence to match the numbers.

## B2. Does a blurred fake switch on the same neurons as a real photo?

**Prompt 6**

> "Make a Jaccard matrix like the one in Lab 4 from each image's most active units. Use five images each of REAL photos, FAKE images, blurred fakes now called REAL, and noisy real photos now called FAKE."

**AI output:** A 20 × 20 matrix of single images, using each image's top 20% units.

**Decision: adjusted.** It looked like the lab slide, but five images per group are too few for a conclusion.

**Prompt 7**

> "Five images is too few. Average it over up to 300 images per group and write the values in the cells."

**AI output:** A 4 × 4 matrix of group averages (seed 13), with the values written in the cells.

**Decision: accepted, and we removed the five-image matrix.** It only repeated the averaged matrix with more noise. The averaged matrix shows a clear difference between the models: in ResNet18 a blurred fake that fools the model shares 0.69 with real photos and 0.10 with fakes, while in the CNN it sits in between (0.26 and 0.27).

## B3. Which frequencies is the decision sensitive to?

**Prompt 8**

> "Before we use gradients in B3 and B4, check that they are right. Compare them with finite differences on a few images, once on the Mac GPU and once on the CPU."

**AI output:** With batches of 50 or more, the Mac GPU (MPS) returned all-zero or wrong gradients for most images. CPU gradients matched the finite differences (correlation 0.994).

**Decision: all gradient work runs on the CPU.** The wrong gradients still gave plausible-looking maps, so we would not have noticed without this check.

**Prompt 9**

> "For each fake, plot how much of its gradient is at high frequencies against its fake score after blur."

**AI output:** A scatter plot with one point per fake.

**Decision: rejected.** The relationship was weak (Spearman ρ = −0.23), and the high-frequency share stayed close to what an even spread would give. It looked like evidence without explaining much.

**Prompt 10**

> "Split each edit's effect on the logit into frequencies, using the gradient along the way from the original to the edited image."

**AI output:** Path-integrated gradients split into frequency rings. The rings added up to the measured change in the logit (within 2–6% for the CNN). It said that 82% (CNN) and 97% (ResNet18) of blur's effect comes from fine detail (f ≥ 11).

**Decision: rejected.** Blur only removes fine detail, so this result was fixed before we computed anything. A plot that cannot come out differently is not evidence.

**Prompt 11**

> "Instead, show how the gradient's energy is spread over the frequencies for all 2,000 images, with 1 as the average, and shade the band that A1 found."

**AI output:** One curve each for real photos, fakes and blurred fakes on a log axis, with the A1 band (f ≈ 11–16) shaded.

**Decision: accepted.** It is a second technique next to A1, which removed frequency bands instead, and it can disagree with A1. For ResNet18 it partly did: the gradient reacts most to middle scales (peak at f ≈ 7–8). We kept this disagreement in the notebook.

**Prompt 12**

> "The y-axis only shows the label '1'. Add readable tick labels."

**AI output:** Tick labels such as 0.5, 1 and 2 on the log axis.

**Decision: accepted.** This problem was only visible in the rendered figure, not in the code.

## B4. Do different explanation methods agree on where the evidence is?

**Prompt 13**

> "For the fakes the model catches, compare Grad-CAM, input × gradient and occlusion. How much do they agree, and how much of each map is in the centre of the image?"

**AI output:** The average map of each method, a matrix of Spearman correlations between the methods, and each map's share in the central 16 × 16 pixels.

**Decision: adjusted.** CIFAKE has no object masks, so we say in the notebook that the central square is only a stand-in for the object and compare it with the 25% a flat map would give.

**Prompt 14**

> "Use a patch from a blurred copy of the image instead of a grey one, so it doesn't add new edges."

**AI output:** Occlusion with 8 × 8 patches taken from a blurred copy of the image, at 49 positions.

**Decision: accepted.** The grey patch's hard edges are new fine detail, which these models read as FAKE, so the first occlusion map partly measured the patch itself. With the blurred patch, the three methods still agree only weakly (Spearman 0.13–0.29 for the CNN and 0.21–0.36 for ResNet18), and none of them points to the background.

## Comparing the two models

**Prompt 15**

> "At the end of the ResNet18 notebook, add one table with the main numbers of both models side by side, read from the saved CNN results."

**AI output:** A table with, among others, the share of fakes caught after blur, the share caught with only f ≤ 10, the gradient's energy at f ≥ 11 and how often a fake's nearest neighbours show the same object.

**Decision: accepted after checking.** We compared every number in the table with the printed output of both notebooks.
