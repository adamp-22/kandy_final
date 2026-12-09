# Phase II: Prompts for the AI-assisted plots

These are the prompts for Part B of our two Phase 2 notebooks, [`01_cnn_what_it_learned.ipynb`](../phase2/01_cnn_what_it_learned.ipynb) and [`02_resnet18_what_it_learned.ipynb`](../phase2/02_resnet18_what_it_learned.ipynb), and for the CNN vs ResNet18 table at the end of the ResNet18 notebook.

Our AI agents in Claude Code formulated these prompts. They show how each plot was requested, in the order we worked, but they are not word-for-word copies of our chat. What we kept, changed or dropped, and why, is in the [Phase 2 reflection](ai_reflection_phase2.md).

## B1. How do the edits move images inside the model?

1. "Show the last hidden layer as a 2D map where the x-axis is the model's decision (the REAL logit), so x = 0 is the threshold. For each edit, draw arrows for the same 40 fakes and 40 real photos, from the original image to the edited one."
2. "Some arrows are cut off. Make sure every arrow fits, and give the sharpen panel its own zoomed-out scale."
3. "Check the map in the full feature space: how far apart are the groups, and which K-means cluster does each group fall into?"
4. "Write 'What we see' and 'What it means' for B1. Only use numbers that are printed in the output."

## B2. Does a blurred fake switch on the same neurons as a real photo?

5. "Make a Jaccard matrix like the one in Lab 4 from each image's most active units. Use five images each of REAL photos, FAKE images, blurred fakes now called REAL, and noisy real photos now called FAKE."
6. "Five images is too few. Average it over up to 300 images per group and write the values in the cells."

## B3. Which frequencies is the decision sensitive to?

7. "Before we use gradients in B3 and B4, check that they are right. Compare them with finite differences on a few images, once on the Mac GPU and once on the CPU."
8. "Split each edit's effect on the logit into frequencies, using the gradient along the way from the original to the edited image."
9. "Instead, show how the gradient's energy is spread over the frequencies for all 2,000 images, with 1 as the average, and shade the band that A1 found."
10. "The y-axis only shows the label '1'. Add readable tick labels."

## B4. Do different explanation methods agree on where the evidence is?

11. "For the fakes the model catches, compare Grad-CAM, input × gradient and occlusion. How much do they agree, and how much of each map is in the centre of the image?"
12. "Use a patch from a blurred copy of the image instead of a grey one, so it doesn't add new edges."

## Comparing the two models

13. "At the end of the ResNet18 notebook, add one table with the main numbers of both models side by side, read from the saved CNN results."
