# Dataset Description

This dataset is designed for pixel-level localization of AI-edited regions in RGB images. It contains 5,000 training images and 1,000 test images, of which 500 test images are publicly available and the remaining 500 are reserved for private evaluation.

The dataset can be downloaded from Google Drive.

## Dataset Structure

The dataset is organized as follows:

- train/images/: 5,000 training images stored in lossless WebP format.
- train.csv: Training annotations containing image identifiers, RLE-encoded segmentation masks, image heights, and image widths.
- test/images/: 500 publicly available test images without ground-truth annotations.
- test.csv: Metadata for the public test images, with empty annotations and Usage=Public.
- sample_submission.csv: An empty submission template illustrating the required prediction format.

The remaining 500 test images are reserved for private evaluation and are not distributed to participants.

## Annotation Format

Ground-truth segmentation masks are provided as binary PNG images and Run-Length Encoded (RLE) annotations.

Each RLE annotation consists of pairs of starting positions and run lengths, representing consecutive AI-edited pixels.

For example, 3 4 10 2 indicates two runs starting at positions 3 and 10, with lengths 4 and 2, respectively.

Masks are flattened in column-major order using 1-based indexing. An empty RLE string indicates that no pixels are AI-edited.

## Submission Format

Participants must submit a CSV file containing two columns:

- ID: Unique image identifier.
- Predicted: RLE-encoded predicted segmentation mask.

Example:

```
ID,Predicted
image_001,120 30 500 20
image_002,250 15 900 45
image_003,
```

All predictions must use the same RLE convention as the training annotations.

The submitted predictions must correspond to all required test image identifiers in the provided submission template.


