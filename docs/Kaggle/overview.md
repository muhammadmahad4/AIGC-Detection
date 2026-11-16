# AI-Edited Image Localization (CS4487 CityU)

## Overview
The goal of this competition is to identify and localize AI-edited regions in images through pixel-level binary segmentation.

Given an RGB image, participants are required to predict a binary mask indicating which pixels have been modified by AI. The figure below illustrates an example of a locally edited image and its corresponding segmentation mask.

![image](image.png)

## Description

### Dataset
The dataset consists of 5,000 training images and 1,000 test images.

- Input: An RGB image that may contain AI-generated or AI-edited regions.
- Output: A segmentation mask identifying AI-edited pixels.
- Annotations: Ground-truth masks are stored using Run-Length Encoding (RLE), which represents consecutive AI-edited pixels as pairs of starting positions and run lengths.

### Group

Participants may form teams of up to five students.

## Evaluation

Submissions are evaluated using a weighted combination of mean Intersection over Union (mIoU) and mean Recall (mRecall) for pixel-level AI-edited region localization. The final evaluation score is defined as


$$\mathrm{Score} = 0.7 \times \mathrm{mIoU} + 0.3 \times \mathrm{mRecall}.$$


For each test image, the predicted binary mask is compared with the ground-truth mask, where 1 indicates an AI-edited pixel and 0 indicates an unedited pixel. The two evaluation metrics are defined as

$$\mathrm{IoU} = \frac{TP}{TP + FP + FN}$$
$$\mathrm{Recall} = \frac{TP}{TP + FN}$$

where TP, FP, and FN denote the numbers of true-positive, false-positive, and false-negative pixels, respectively. Both metrics are computed independently for each image and then averaged over the test set. If both masks are empty, IoU and Recall are defined as 1. If only one mask is empty, both metrics are defined as 0. Higher scores indicate better localization performance.

## Submission File

For each image in the test set, participants must submit a predicted binary segmentation mask encoded using Run-Length Encoding (RLE). The submission file must be in CSV format, with the following structure:

```
ID,Predicted
image_001,120 30 500 20
image_002,
image_003,250 15 900 45
```

Each RLE string consists of pairs of starting positions and run lengths representing AI-edited pixels. Masks are flattened in column-major order using 1-based indexing. An empty string represents a mask with no predicted AI-edited pixels (e.g., image_002). The decoded mask must match the spatial dimensions of the corresponding test image.