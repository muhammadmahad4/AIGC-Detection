# Learnings: how this project actually works (FAQ)

Plain-language explanations of what we are doing and why. Written for team members who have been
running commands without the full picture. Numbers are as of 22 Nov 2026.

1. [What is the task, in one minute?](#1-what-is-the-task-in-one-minute)
2. [How is a submission scored? (the metric)](#2-how-is-a-submission-scored-the-metric)
3. [Why do we upload a CSV and not the model? How can Kaggle score a text file?](#3-why-do-we-upload-a-csv-and-not-the-model-how-can-kaggle-score-a-text-file)
4. [Why can't we just write a fake CSV?](#4-why-cant-we-just-write-a-fake-csv)
5. [How is the hidden test set scored, and what decides the bonus?](#5-how-is-the-hidden-test-set-scored-and-what-decides-the-bonus)
6. [Why not use a ready-made segmentation model from Meta (or anyone) without training?](#6-why-not-use-a-ready-made-segmentation-model-without-training)
7. [How does training work at all?](#7-how-does-training-work-at-all)
8. [What did E001 do? (SegFormer)](#8-what-did-e001-do-segformer)
9. [What did E002 do, and why did it fail?](#9-what-did-e002-do-and-why-did-it-fail)
10. [What are flip TTA and cleanup?](#10-what-are-flip-tta-and-cleanup)
11. [How does Mahad's ResNet approach differ?](#11-how-does-mahads-resnet-approach-differ)
12. [How does Ashar's DINOv3 approach work?](#12-how-does-ashars-dinov3-approach-work)
13. [What is the MiT-B5 direction?](#13-what-is-the-mit-b5-direction)
14. [How does an ensemble work?](#14-how-does-an-ensemble-work)
15. [Why is our validation score higher than Kaggle?](#15-why-is-our-validation-score-higher-than-kaggle)
16. [Glossary](#16-glossary)
17. [How do ML, neural networks, transformers, SegFormer and MiT-B5 relate?](#17-how-do-ml-neural-networks-transformers-segformer-and-mit-b5-relate)
18. [Both SegFormer and DINOv3 are transformers: are both fine-tuned?](#18-both-segformer-and-dinov3-are-transformers-are-both-fine-tuned)
19. [How do we know MiT or DINOv3 is the best model? Could we try others?](#19-how-do-we-know-mit-or-dinov3-is-the-best-model-could-we-try-others)
20. [Are there options beyond CNNs and transformers?](#20-are-there-options-beyond-cnns-and-transformers)
21. [Why train on 4,000 images instead of all 5,000?](#21-why-train-on-4000-images-instead-of-all-5000)
22. [Is ImageNet a model? What does "pretrained on ImageNet-1k / 22k" mean?](#22-is-imagenet-a-model-what-does-pretrained-on-imagenet-1k--22k-mean)

---

## 1. What is the task, in one minute?

Someone took 6,000 real photos and used AI image editors to change a part of each one: add an
object, remove one, replace one. **Every image has exactly such an edited area.** For each image we
must output a **mask**: a black-and-white picture the same size as the photo, white where the pixels
were AI-edited, black where they are the original photo.

That is called **segmentation** (labelling every pixel), as opposed to **classification** (one label
per image, like "edited / not edited"). It is harder: the model must say *where*, pixel by pixel.

What we get:
- **5,000 training images** with their true masks (the "answers"), to learn from.
- **500 public test images** without masks: we predict them and Kaggle scores us.
- **500 hidden test images** we never see: the TA runs our final model on them (section 5).

## 2. How is a submission scored? (the metric)

For each image, Kaggle compares our mask with the true mask pixel by pixel:

- **IoU** (intersection over union) = pixels both masks mark as edited ÷ pixels either mask marks
  as edited. 1.0 = perfect overlap. Predicting too much *or* too little lowers it.
- **Recall** = share of the truly edited pixels that we marked. Only missing pixels lowers it.

Each image gets `0.7 × IoU + 0.3 × Recall`; the final score is the average over all images.
Consequences:
- **Every image counts the same**, however small the edit. A tiny edit we miss costs as much as a
  huge one.
- **An empty prediction scores 0** for that image (every image has an edit). Our code never outputs
  an empty mask.
- Recall counts twice (inside IoU and on its own), so slightly *over*-predicting is cheaper than
  under-predicting. That is why our best threshold is below 0.5.

## 3. Why do we upload a CSV and not the model? How can Kaggle score a text file?

Kaggle doesn't need our model; it only needs our **answers**. Kaggle secretly holds the true masks for
the 500 public test images. We run our model on those images ourselves, and upload what it predicted.
Kaggle decodes each of our masks and compares it with the true one (section 2).

The CSV is just a compact way to write 500 masks as text. Each row is one image:
```
ID,Predicted
005001,1234 5 2234 7 ...
```
The numbers are **run-length encoding (RLE)**: "starting at pixel 1234, the next 5 pixels are
edited; starting at pixel 2234, the next 7 are edited..." (pixels are counted down each column, then
the next column). A 2-megapixel mask becomes a few hundred numbers instead of 2 million.

This is how all Kaggle "predict the test set" competitions work: the leaderboard tests the
predictions, not the code.

## 4. Why can't we just write a fake CSV?

Technically we can write any CSV we want, but it only scores well if the masks match the true
masks, which we don't have. Writing good masks without a model would mean drawing the edits on
the 500 test images by hand. That is labelling the test set: against the competition rules and the
course's academic integrity rules, and it would be detected (our model, run by the TA, would not
reproduce those scores).

More importantly, **it would not help where it matters**. The bonus is decided on 500 hidden images
that we never see, by running our submitted model (section 5). A model that doesn't really work
scores badly there, whatever our Kaggle number says. The Kaggle leaderboard is a progress meter.

## 5. How is the hidden test set scored, and what decides the bonus?

At the end we submit on Canvas: `test.ipynb` (the TA's template with our model code filled in) and
`model.pth` (our trained weights). The TA:
1. runs `test.ipynb` on the **500 hidden images**, which produces a CSV in exactly the Kaggle format;
2. scores that CSV against the hidden true masks with the same metric.

The top 3 teams on *that* score get the 10% competition bonus. There is no private Kaggle
leaderboard (`manifest.json`: `"private_leaderboard": false`).

The hidden 500 are built exactly like the public 500 (250 images from the Grok editor, 250 from
Step1X). So **our public Kaggle score is the best predictor of our final hidden score**: expect it
to land within about ±0.01 of it.

## 6. Why not use a ready-made segmentation model without training?

Models like Meta's SAM ("Segment Anything") or Mask2Former segment **objects**: "this is a person,
this is a plant". They were never taught the idea "AI-edited vs real". An AI-added plant and a real
plant are both plants to them. Ask SAM for a mask and you get object outlines, not edit masks.

What actually separates edited pixels from real ones is subtle: slightly different noise and texture,
lighting that doesn't quite match, blending seams, the "fingerprint" of the generator. A model has
to *learn* to see that from examples, which is what the 5,000 training images are for.

What we *do* reuse is **pretrained weights**: models already trained on millions of ordinary images
(ImageNet, or DINOv3's huge image collection), which have learned general visual features (edges,
textures, shapes). We start from those and **fine-tune**: keep training them on our 5,000 images so
they learn the specific task. Starting from scratch with only 5,000 images would be much worse.

Off-the-shelf AI-edit detectors do exist in research papers, but they generalise poorly to editors
they weren't trained on (one 2026 paper reports about 41% IoU on unseen editors), far below what
fine-tuning on this exact dataset gives (95%+ on our validation images).

## 7. How does training work at all?

A neural network is a big function with millions of adjustable numbers (**weights**). Training:
1. Show it a batch of images (8 crops of 768×768 pixels for us).
2. It outputs, for every pixel, a probability that the pixel is edited.
3. A **loss** measures how wrong that is compared with the true mask (we use BCE + Dice, two
   standard ways to score pixel-wise mistakes).
4. Calculus (backpropagation) works out how to nudge every weight to reduce the loss; the
   **optimizer** (AdamW) makes the nudge. The size of the nudge is the **learning rate**.
5. Repeat. One pass over all 4,000 training images is an **epoch**. E001 ran 30 epochs, about
   2.5 hours on the A40 GPU.

**Validation:** we keep 1,000 of the 5,000 training images aside (fold 0, from
`evaluation/folds_v1.csv`) and never train on them. Scoring the model on them tells us how it does on
images it hasn't memorised. That's the "val score". The other folds exist so that later we can rotate
which 1,000 are held out.

**Threshold:** the model outputs probabilities (0 to 1). To make a black-and-white mask we pick a
cut-off: pixels above it are "edited". We try several cut-offs on validation and keep the best
(0.4 for E001).

## 8. What did E001 do? (SegFormer)

**The model: SegFormer MiT-B3** (NVIDIA, 2021), a transformer designed for segmentation.
- **Encoder** (MiT, "Mix Transformer"): looks at the image at 4 scales, from fine (1/4 of the
  input size) to coarse (1/32). Fine scales see small details like texture and noise; coarse scales
  see context like "does this object belong in this scene". It works at any image size, which matters
  because our photos range from 0.3 to 16.6 megapixels.
- **Decoder**: a small network that merges the 4 scales into one probability map and enlarges it to
  full size.
- Starts from ImageNet-pretrained weights.

**How we trained it** (`attempts/segformer`):
- **Never shrink the images.** Shrinking blurs exactly the pixel-level traces edits leave behind. We
  cut random 768×768 **crops** at full resolution instead.
- 70% of crops are centred near the edit, because edits are small (median 4.8% of the image) and
  random crops would mostly show untouched pixels.
- Only flips and 90° rotations as **augmentation** (random changes to training images so the model
  doesn't memorise them); these don't alter pixel detail.
- **EMA**: we keep a smoothed average of the weights over training and use that copy; it's usually
  a bit better than the raw weights.

**How we predict:** the full image is covered with overlapping 768×768 tiles (a **sliding
window**), each tile is predicted, and the tiles are blended into one full-size probability map.

**Result:** validation 0.9628, Kaggle 0.94034 (0.94104 with flip TTA, section 10).

## 9. What did E002 do, and why did it fail?

**Idea:** the test images come from editors (Grok, Step1X) that may differ from the training
editors. Maybe E001 learned shortcuts tied to the training editors, like an exact texture at an exact
scale, or typical colours. E002 made those shortcuts unreliable during training: each crop was
randomly **zoomed** 0.75 to 1.25× and its **colours** shifted ±10%, forcing the model to use sturdier
clues.

**Result:** worse everywhere: validation 0.9509 (−0.012), Kaggle 0.93375 (−0.007).

**What we learned:** zooming resamples pixels and blurs the fine traces, and those fine traces are
useful on the test editors too. So the model is *not* mainly relying on editor-specific shortcuts;
degrading the image just removes real signal. This ruled out a hypothesis, which is useful for the
report, and points the other way: **more detail and more capacity** (sections 13, 14).

## 10. What are flip TTA and cleanup?

Both change only how we turn a trained model into predictions. No retraining.

- **Flip TTA** (test-time augmentation): predict each image twice, once normally and once mirrored
  left-to-right, flip the second prediction back, and average the two. Random little mistakes
  partly cancel out. Validation +0.0017, Kaggle +0.0007. Free, so it's now our default.
- **Cleanup**: drop small predicted regions (under 5% the size of the largest region), on the theory
  that they're false alarms. Validation −0.003, Kaggle −0.001: those small regions are mostly real
  pieces of the edit. Dropped.

## 11. How does Mahad's ResNet approach differ?

*Written without having seen Mahad's code: corrections welcome.*

**ResNet** (Microsoft, 2015) is a classic **convolutional neural network (CNN)**. A CNN slides small
filters (e.g. 3×3 pixels) over the image, layer after layer; early layers detect edges and textures,
later layers detect larger shapes. ResNet's trick is "skip connections" that let very deep networks
train well. ResNet-50 means 50 layers.

On its own ResNet is a *classifier* (one label per image). For segmentation it's used as the
**encoder** inside a segmentation architecture such as **U-Net** or **FPN**: the encoder shrinks the
image into features, and a decoder enlarges them back to a full-size mask, with shortcut connections
from the encoder's fine layers so details survive.

How it differs from SegFormer:
- **CNN vs transformer**: a CNN sees local neighbourhoods and builds up context slowly through depth;
  a transformer's attention lets every region compare itself with every other region early on.
  Useful here, because "does this region belong in this photo" is a global question.
- **Typical reasons a first CNN attempt scores lower (around 0.89)**: resizing whole images to a
  small fixed size like 512×512 (destroys the fine traces), lower input resolution, a fixed 0.5
  threshold, or not handling empty predictions. These are fixable, and the architecture itself can
  do well.
- **Why it's still valuable**: CNNs make *different* mistakes from transformers, which is exactly
  what makes an ensemble work (section 14).

## 12. How does Ashar's DINOv3 approach work?

**DINOv3** (Meta, 2025) is a **vision transformer (ViT)** trained without any labels on over a
billion images (**self-supervised learning**: it learns by comparing different views of the same
image). Its features are among the strongest general-purpose image features available.

How a ViT sees an image: it cuts the image into **patches** of 16×16 pixels, turns each patch into a
vector, and lets all patches exchange information through attention layers. Output: one feature
vector per patch.

The approach (from a 2026 paper, "DINOv3 Beats Specialized Detectors", which reported large gains on
image-forgery benchmarks):
- **Freeze** the big DINOv3 model (don't change its weights): it already knows images very well.
- Add **LoRA** ("low-rank adaptation"): small extra weight matrices inside the attention layers.
  Only these (about 9M numbers, vs 300M in the frozen model) are trained. It adapts the model to our
  task cheaply and without wrecking what it already knows, which works well with only 5,000 images.
- Add a light **decoder** (a few convolution layers) that turns patch features into a mask and
  enlarges it to full size.

Differences from SegFormer:
- **Much stronger starting knowledge** (billion-image self-supervised vs ImageNet-supervised).
- **Coarser detail**: one feature per 16×16 patch (1/16 resolution) vs SegFormer's finest scale of
  1/4. Mask edges come out blurrier unless the decoder compensates or the input is large.
- **Heavier**: ViT-L is about 300M parameters, so it needs more GPU memory and time per image.

## 13. What is the MiT-B5 direction?

Same architecture as E001 (SegFormer), **bigger encoder**. The MiT family B0 to B5 differs mainly in
how many transformer layers sit at the third scale: B3 has 18, **B5 has 40**. Parameters: B3 44.6M,
B5 about 82M. Same pretraining (ImageNet).

Why try it: E002 showed that degrading the input hurts, so the remaining lever inside our pipeline is
**capacity**: a larger pretrained model can learn subtler clues and tends to generalise better to
new data. Our A40 GPU has about 35 GB of unused memory, so it fits. Cost: roughly 1.7× slower, about
4.5 hours for a 30-epoch run.

## 14. How does an ensemble work?

Train several different models, run all of them on each image, and **average their probability
maps** pixel by pixel before thresholding. If model A wrongly marks a region and models B and C
don't, the average for that region drops below the threshold and the mistake disappears. Mistakes
cancel when they are **independent**: different models making different mistakes.

That is why three different families are valuable: SegFormer (hierarchical transformer), ResNet (CNN)
and DINOv3 (plain ViT with very different pretraining). Even a weaker model can improve the ensemble
if its mistakes are different. We tune the averaging weights and the threshold on the fold-0
validation images. The TA confirmed an ensemble inside `model.pth` is allowed.

For this to work, every model must save its predictions the same way: one 8-bit grayscale PNG per
image, named by image ID, full resolution, for the 1,000 fold-0 validation images and the 500 test
images (what `predict.py --save-probs` writes).

## 15. Why is our validation score higher than Kaggle?

Validation 0.963 vs Kaggle 0.940. What we checked (details: `evaluation/analysis/README.md`):
- **Not a bug**: the submission code reproduces the validation score exactly.
- **Not leakage** (near-duplicate photos split across training and validation): only 2 pairs found.
- **Not different photos**: sizes, compression, brightness and colours match.
- **Not low confidence**: the model is as sure on test as on validation; it is *confidently wrong*
  more often on test.
- **Not small false regions** (cleanup didn't help), **not editor-specific shortcuts** (E002 didn't
  help).

So the test editors' edits are harder for the model in ways we can't see without test labels.
Validation still **ranks** changes correctly (in all three tests so far, val and Kaggle moved in the
same direction), so we use it to screen ideas and spend Kaggle submissions only on candidates.

## 16. Glossary

| Term | Meaning |
|---|---|
| Mask | Black-and-white image: white = AI-edited pixel |
| Segmentation | Labelling every pixel (vs classification: one label per image) |
| IoU, Recall | Overlap measures, see section 2 |
| RLE | Run-length encoding: masks written as "start length" number pairs |
| Encoder / decoder | Encoder turns the image into features; decoder turns features into the mask |
| Pretrained | Weights already trained on another large dataset, used as a starting point |
| Fine-tuning | Continuing to train pretrained weights on our task |
| Epoch | One pass over all training images |
| Loss | Number measuring how wrong the predictions are; training lowers it |
| Learning rate | Size of each weight update |
| Augmentation | Random changes to training images (flips, rotations, ...) so the model generalises |
| Validation / fold | Held-out training images used to measure performance honestly |
| Threshold | Probability cut-off that turns probabilities into a mask |
| TTA | Test-time augmentation: average predictions over flipped copies |
| EMA | Smoothed running average of the weights, used for predictions |
| Sliding window | Predicting a big image tile by tile and blending the tiles |
| CNN | Convolutional neural network (e.g. ResNet): local filters stacked in layers |
| Transformer / ViT | Network using attention so all image regions can interact |
| LoRA | Training small add-on matrices instead of the whole big model |
| Ensemble | Averaging several models' predictions |
| Checkpoint | Saved weights (`.pth`, `.pt`) |
| Public / hidden test set | 500 images scored on Kaggle / 500 images scored by the TA at the end |

## 17. How do ML, neural networks, transformers, SegFormer and MiT-B5 relate?

A nested hierarchy, from general to specific:

```
Machine learning          programs that learn patterns from examples instead of hand-written rules
└─ Neural networks        ML models made of layers of adjustable numbers (weights); "deep learning"
   ├─ CNNs                one design (architecture): small filters slide over the image
   │  └─ ResNet           a specific CNN (Mahad)
   └─ Transformers        another architecture, built around "attention": every part can look at every other part
      ├─ ViT              transformer for images: cuts the image into patches
      │  └─ DINOv3        a ViT pretrained by Meta on a billion images (Ashar)
      └─ SegFormer        a transformer designed for segmentation (Omer)
         └─ MiT-B0 … B5   size options of SegFormer's encoder: B3 = E001/E002, B5 = bigger
```

- A **transformer** is a type (architecture) of neural network, invented in 2017 for text (ChatGPT
  and Claude are transformers) and adapted to images around 2020.
- **SegFormer** is one specific transformer model.
- **MiT-B5** is not a different kind of transformer: it is the largest size of SegFormer's encoder
  (MiT = "Mix Transformer"). B3 and B5 work the same way; B5 has more layers.

Car analogy: vehicles > cars > sedans > a specific model, and B3 vs B5 are two engine sizes of it.

## 18. Both SegFormer and DINOv3 are transformers: are both fine-tuned?

Yes. Both start from a pretrained model and keep training it on our 5,000 images. They differ in
which pretrained model and in how much of it is trained:

| | SegFormer (Omer, E001-E003) | DINOv3 + LoRA (Ashar) |
|---|---|---|
| Starting point | MiT encoder pretrained on ImageNet (1.3M labelled images) | DINOv3 ViT pretrained on over a billion unlabelled images |
| What is trained | **Everything**: all 44.6M (B3) or 82M (B5) weights. "Full fine-tuning" | **Only small add-ons**: the 300M-weight model is frozen; LoRA adapters (about 9M) and the decoder learn. "Parameter-efficient fine-tuning" |
| Protecting pretrained knowledge | Lower learning rate for the encoder (6e-5) than the new decoder (3e-4) | Freezing: the pretrained part cannot change |

Why: SegFormer is small enough that training all of it is fast and stable with 5,000 images.
DINOv3 ViT-L is about 7 times bigger; training all of it on 5,000 images is slow, memory-hungry and
tends to overwrite what made it good, and the paper this approach comes from found LoRA beats full
fine-tuning on small datasets. Neither starts from scratch.

## 19. How do we know MiT or DINOv3 is the best model? Could we try others?

We don't. Nobody can know without testing every option on this dataset. Both were chosen as strong,
evidence-backed bets that are practical to run:

- **MiT (SegFormer):** in LocateEdit-Bench (2026), the closest published benchmark to our task,
  plain SegFormer beat specialised forensic models, and the runner-up (Mesorch) uses SegFormer's
  encoder too. Pretrained weights are in a standard library and a run takes about 2.5 hours.
- **DINOv3 + LoRA:** "DINOv3 Beats Specialized Detectors" (2026) reported large gains on forgery
  benchmarks with this exact setup, and found LoRA works best with small datasets.

Caveat: those benchmarks use different data and editors. Our own validation (0.963) vs test (0.940)
gap shows how much that matters.

Other options we could try, by swapping only the encoder in an otherwise identical recipe and
comparing on fold 0:

| Option | What it is | Why it might help |
|---|---|---|
| Swin Transformer + U-Net/UPerNet | Hierarchical transformer with a different attention design | Different family, keeps fine-detail stages |
| ConvNeXt + U-Net | Modernised CNN that competes with transformers | Strong local texture, suits small edits |
| SAM / SAM 2 encoder, fine-tuned | Meta's segmentation model | Very sharp boundaries (our weak spot on small edits); heavy |
| DINOv2 | DINOv3's predecessor | Fallback if DINOv3 access or memory is a problem |

Priority (22 Nov): with about 14 days and one shared GPU, at most 1-2 backbone swaps are affordable.
Fixing small-edit precision (73% of E001's lost points come from edits under 5% of the image) and the
ensemble (which gains most from *different* families) come first.

## 20. Are there options beyond CNNs and transformers?

Other model families exist, but none is a good bet this late:

| Option | What it is | Verdict |
|---|---|---|
| State-space models (Mamba, VMamba, VM-UNet) | Newer architecture (2024) treating images as long sequences in linear time | Different, but immature: few pretrained weights, weak tooling |
| Hybrid CNN + transformer (MaxViT, CoAtNet) | Convolutions for local detail, attention for context | Really a mix of the families we already have |
| Classical forensics (noise inconsistency, sensor colour-filter traces, error-level analysis) | Hand-made detectors, no learning | Weak alone; error-level analysis needs JPEG and our images are lossless. Useful as extra input to a deep model |
| Classical ML (random forests, SVMs on patch features) | Lecture-style methods | Far weaker for pixel masks; possible report baseline |
| Generative reconstruction (e.g. diffusion reconstruction error) | AI-made regions reconstruct "too well" | Very heavy; test editors aren't models we can run |
| Vision-language models (FakeShield, ManipShield) | Multimodal chat models that explain and localise edits | Heavy, rough pixel precision |

More promising: changes that work with any model:
1. **Noise-residual input ("forensic stream")**: add high-pass-filtered copies of the image as extra
   input channels, as specialised detectors (MVSS-Net, TruFor) do. Fits E002's finding that fine
   pixel detail carries the signal.
2. **Training data from more editors** (allowed by the TA): public datasets such as DiffSeg30k, or
   our own synthetic edits made by inpainting real photos with open models. Attacks the
   validation-vs-test editor gap directly.
3. **Careful pseudo-labelling on the test images** (only the most confident predictions).

Recommendation (22 Nov): no third model family. If investing beyond the current plan, external data
from more editors has the highest potential, then the noise-residual input.

## 21. Why train on 4,000 images instead of all 5,000?

We train on folds 1-4 (4,000 images) and keep fold 0 (1,000) aside to measure the score honestly
(the logs show `train=4000 val=1000`). Without held-out images we couldn't compare runs or choose the
threshold and checkpoint.

Using all 5,000 adds 25% more data. The gain from extra data shrinks as data grows (each doubling
helps less than the last), so for a pretrained model already at 0.96 this typically buys a few
thousandths: worth having, but not drastic.

Plan:
1. Find the best recipe with the 4,000 / 1,000 split.
2. Retrain that exact recipe on all 5,000, reusing the threshold and epoch count from fold 0.
3. Submit that model (it can't be validated; Kaggle checks it).

Alternative: a **5-fold ensemble**. Train 5 models, each holding out a different fold, and average
them. Every image trains 4 of the 5 models, every model keeps an honest validation score, and the
averaging adds its own gain. Cost: 5 full runs (12+ hours for B3, about 22 for B5) on the shared GPU,
so only for the final model if time allows.

## 22. Is ImageNet a model? What does "pretrained on ImageNet-1k / 22k" mean?

**ImageNet is a dataset**, not a model: millions of photos, each labelled with what it shows
("dog", "car", "mushroom"...).
- **ImageNet-1k**: the commonly used subset, about 1.28 million photos in 1,000 categories.
- **ImageNet-22k**: the full set, about 14 million photos in about 21,000 categories.

"Pretrained on ImageNet" means the model was first trained to recognise those photos, which teaches
it general visual features (edges, textures, shapes, objects), before we fine-tune it on our task.
Any architecture can be pretrained on it:

| Model | Family | Pretraining |
|---|---|---|
| MiT (SegFormer encoder, E001-E005) | Transformer | ImageNet-1k |
| ResNet (Mahad) | CNN | ImageNet-1k |
| ConvNeXt (possible E006) | CNN (modern) | ImageNet-22k available: about 10x more images |
| DINOv3 (Ashar) | Transformer (ViT) | Not ImageNet: over a billion unlabelled images, self-supervised |

E003 showed that a bigger pretrained encoder transfers much better to the unseen test editors; more
or better pretraining data is the next thing to test along that axis.
