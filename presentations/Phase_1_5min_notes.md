# Phase I presentation (midterm), five-minute talk

Converted from Phase_1_presentation_notes.txt (Desktop, Nov 11). Slides 1–13 are the talk. Slides 14–17 are backup figures, only if someone asks.
Brackets are quiet pointing or pause cues, not spoken text.

## Slide 1 · What fools an AI-image detector?

**0:00–0:14**

We trained two models to tell real photos from AI-generated images. Then we tested whether small image changes could fool them.

## Slide 2 · How we shared the work

**0:14–0:28**

After two members left, Gabor and I shared both parts: the standard plots on the left, and the AI-assisted analysis on the right.

## Slide 3 · A first look at the data

**0:28–0:51**

We started with CIFAKE. The examples on the left show how similar real and fake images can look.

[Point to the orange curve, then the overlap.]

On the right, the orange curve shows that fakes are often sharper. But the overlap means sharpness is only a clue.

## Slide 4 · Training and choosing the models

**0:51–1:18**

Next, we trained the CNN on the left from scratch and adapted a pretrained ResNet on the right. Grey shows training loss, and the coloured lines show validation loss.

[Pause at the vertical lines.]

We chose the lowest validation points, marked by these vertical lines, then kept both models fixed.

## Slide 5 · How we changed the images

**1:18–1:35**

We could now change the images and watch the models' answers. The table lists our edits. The last two rows combine blur with sharpening or weaker colour, helping us test possible explanations.

## Slide 6 · Part A: same image, different answers

**1:35–1:54**

Each row here follows one fake image.

[Follow a row from the original through blur and resizing.]

After blur or resizing, its fake score drops from almost one hundred percent to almost zero. The subject barely changes, but the model's answer changes completely.

## Slide 7 · Part A: blur and resizing hide many fakes

**1:54–2:22**

Was that just two unusual examples? These plots use all five thousand fakes. Blur is on the left and resizing on the right. Blue is the CNN, orange is ResNet.

[Follow the falling lines.]

Both lines drop sharply, so the problem affects many images. ResNet's better starting score does not protect it.

## Slide 8 · Part A: each image reacts differently

**2:22–2:43**

But the average hides different stories. Each grey line here follows one fake image. Orange shows the average.

[Point to the lines that turn upwards.]

Some scores drop, then rise again. So more blur does not always make an image look more real to the model.

## Slide 9 · Part A: do both edits fool the model?

**2:43–3:06**

We then asked whether both edits fool the same images. Each dot compares the two edits for one fake.

[Point to the bottom-left corner in both plots.]

In this corner, both edits fool the model. These large clusters show that many failures involve the same images.

## Slide 10 · Part B: does sharpness matter?

**3:06–3:35**

Our AI-assisted checks brought us back to sharpness. Look at the bars: detection drops after blur, then rises again after sharpening.

[Pause, then point to the real-photo results on the right.]

That looks promising, until we check the real photos. Sharpening makes many of them look fake too. Adding detail changes the answers, but does not simply make them better.

## Slide 11 · Part B: colour and different objects

**3:35–3:57**

We also tested colour. Each line here is a different object group. Moving right means weaker colour after blur.

[Follow the lines in the CNN plot.]

Some groups drop more, especially for the CNN. The check at the bottom shows that colour changes alone have much less effect.

## Slide 12 · Part B: a map of image features

**3:57–4:25**

Finally, PCA summarises brightness, contrast, colour and sharpness in one map. Left shows original predictions, right shows predictions after blur.

[Compare left with right.]

The dots stay fixed. Yellow means a high fake score, purple a low one. Many turn purple after blur, but mixed colours show that these measurements cannot explain every mistake.

## Slide 13 · What the results suggest

**4:25–5:00**

Putting the two sides together, fine detail seems to be a strong clue, with colour possibly playing a second role. But noise and the mixed PCA groups show that one simple rule is not enough.

[Pause before the final point.]

We tested small CIFAKE images and one run per model. Next, we need to look inside the models to check this possible explanation.

## Slide 14 · CNN: one image, four predictions

[Backup slide: only if someone asks.]

This is the CNN example in more detail. The top row is a fake image, and the bottom row is a real photo. Follow the columns from left to right. Blur and resizing hide the fake, while the last column shows sharpening making the real photo look fake. We picked these examples because their scores changed a lot.

## Slide 15 · ResNet18: one image, four predictions

[Backup slide: only if someone asks.]

Here we repeat the same kind of comparison for ResNet18. The top row is fake and the bottom row is real. Again, blur and resizing hide the fake, while sharpening makes the real photo look fake. These are selected examples, so we use the population plots to judge how common this is.

## Slide 16 · More tests: JPEG compression and noise

[Backup slide: only if someone asks.]

The left plot shows JPEG compression and the right plot shows noise. Solid lines show how many fakes we find. Dashed lines show real photos wrongly called fake. Look at the orange dashed line on the right: strong noise creates many false alarms for ResNet18. The two plots use different scales, so equal horizontal positions do not mean equally strong edits.

## Slide 17 · Sharpness after five kinds of edits

[Backup slide: only if someone asks.]

The top row shows the CNN and the bottom row shows ResNet18. Fake images are on the left and real photos on the right. Moving right means greater measured sharpness. Each colour is a different edit. Several edits follow a similar pattern, but the purple noise line behaves differently. That is why one sharpness number cannot explain the whole model.
