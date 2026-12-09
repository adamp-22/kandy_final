# Phase II: AI-assisted visualization

This report covers Part B of our two Phase 2 notebooks, the AI-assisted plots for the CNN and ResNet18. Part B continues from Phase 1, where blur and resizing hid fakes and sharpening and noise made real photos look fake. In Phase 2 we wanted to see what happens inside the models when that happens.

The prompts below are concrete examples of how each plot can be requested. They match what the final code does, but they are not word-for-word copies of our chat. The changes, problems and numbers are what actually happened, and every number can be checked in the notebooks.

## Prompts and decisions per plot

### B1. Where do the edited images move inside the model?

> "Show the last hidden layer as a 2D map where the x-axis is the model's decision (the REAL logit), so x = 0 is the threshold. For each edit, draw arrows for the same 40 fakes and 40 real photos, from the original image to the edited one."

**Accept:** The decision-aligned map instead of PCA or t-SNE, with a built-in check that x really equals the logit. Crossing x = 0 really means crossing the decision threshold, so the projection cannot mislead us about the decision.

**Adjust:** The first version cut off some arrows, and the sharpen arrows were so long that they squashed the other panels.

> "Some arrows are cut off. Make sure every arrow fits, and give the sharpen panel its own zoomed-out scale."

**Add:** A check in the full feature space, because a 2D map can still make groups look closer than they are.

> "Check the map in the full feature space: how far apart are the groups, and which K-means cluster does each group fall into?"

**Reject:** An early sentence saying that noise "barely moves" fakes in ResNet18. The numbers showed a median change of +6.3 in the logit, even though only 1% of the caught fakes actually cross to REAL.

**Why this helps:** The arrows show the Phase 1 behaviour as movement across the decision line. After a 0.6 px blur, 62% (CNN) and 71% (ResNet18) of the caught fakes cross to REAL. In the full space, the blurred fakes that fool ResNet18 sit next to the real photos (distance 9.0, against 31.0 to the fakes), and all of them fall in the real photos' K-means cluster.

### B2. Does a blurred fake switch on the same neurons as a real photo?

> "Make a Jaccard matrix like the one in Lab 4 from each image's most active units. Use five images each of REAL photos, FAKE images, blurred fakes now called REAL, and noisy real photos now called FAKE."

**Adjust:** Five images per group are too few to trust, so we asked for averages as well.

> "Five images is too few. Average it over up to 300 images per group and write the values in the cells."

**Reject:** The five-image matrix, once the averaged one existed. It looked like the lab slide, but it only repeated the averaged matrix with more noise.

**Why this helps:** The two models differ here. In ResNet18, a blurred fake that fools the model uses almost the same units as a real photo (Jaccard 0.69 with real photos, 0.10 with fakes). In the CNN it sits in between (0.26 with real photos, 0.27 with fakes).

### B3. Which frequencies is the decision sensitive to?

> "Split each edit's effect on the logit into frequencies, using the gradient along the way from the original to the edited image."

**Reject:** This version. It said that 82% (CNN) and 97% (ResNet18) of blur's effect comes from fine detail (f ≥ 11). But blur only removes fine detail, so the result was largely fixed before we computed anything. A plot that cannot come out differently is not evidence.

> "Instead, show how the gradient's energy is spread over the frequencies for all 2,000 images, with 1 as the average, and shade the band that A1 found."

**Accept:** This version, because it is a second technique next to A1 (which removed frequency bands instead) and it can disagree with A1.

**Why this helps:** It did partly disagree. For the CNN both techniques point to f ≈ 11–16, although the gradient only mildly (about 1.3 times the average at f = 15). ResNet18's gradient reacts most to middle scales (peak at f ≈ 7–8), and only 56% of its energy is at f ≥ 11, where an even spread would give 66%. We kept this disagreement in the notebook instead of hiding it.

### B4. Do different explanation methods agree on where the evidence is?

> "For the fakes the model catches, compare Grad-CAM, input × gradient and occlusion. How much do they agree, and how much of each map is in the centre of the image?"

**Adjust:** The first occlusion version used a grey patch. Its hard edges are new fine detail, which these models read as FAKE, so the occlusion map partly measured the patch itself.

> "Use a patch from a blurred copy of the image instead of a grey one, so it doesn't add new edges."

Gradients from the Mac GPU (MPS) were also not reliable for batches, so all gradient work runs on the CPU.

**Why this helps:** The CIFAKE authors concluded from Grad-CAM that their detector looks at the background. Our three methods agree only weakly (Spearman 0.13–0.29 for the CNN, 0.21–0.36 for ResNet18), so one Grad-CAM picture would not have been a safe basis for that kind of conclusion. All three methods put more than 25% of the map in the centre (medians 28–34% for the CNN, 30–42% for ResNet18), which does not support the background idea. We can only say this roughly, because CIFAKE has no object masks.

## Failure patterns

- **Plots that look rigorous but can't fail.** The frequency split in B3 was mathematically correct and looked convincing, but its main result was guaranteed by how blur works.
- **Copying a reference layout too literally.** The five-image Jaccard matrix matched the lab slide but used too few images for a conclusion.
- **Small implementation details that create findings.** The grey occlusion patch added exactly the kind of detail the models react to.
- **Text that sounds right but doesn't match the numbers.** Some first explanations described the results more neatly than the printed output supported, such as noise "barely moving" fakes.
- **Problems that only show in the rendered figure.** Cut-off arrows and a log axis labelled only with "1" were not visible from the code.
- **Too much complexity at first.** The first version had more methods and longer code than the questions needed, so we asked for a simpler version.

## Practices worth keeping

- Say clearly in the prompt which layer, which images and which groups to use.
- Give every plot a check that it measures what we say it measures, like B1's logit check and the full-space distances next to the 2D map.
- Before keeping a plot, ask whether it could have shown the opposite.
- Use at least two techniques for the same question and keep their disagreements.
- Compare every number in the text with the printed output.
- Look at the rendered figures, not just the code.
- Keep the same images, seeds, models and thresholds in every plot so the results can be compared.
- Prefer the simpler plot when it answers the question.

## Analysis sources

- [CNN notebook: Part B](../phase2/01_cnn_what_it_learned.ipynb)
- [ResNet18 notebook: Part B and the CNN vs ResNet18 comparison](../phase2/02_resnet18_what_it_learned.ipynb)
