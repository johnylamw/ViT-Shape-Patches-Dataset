# Do Vision Transformers Learn Shape or Patch Position?

Vision Transformers classify images by splitting them into fixed-size patches, linearly embedding each patch, adding positional embeddings, and processing the resulting sequence with a Transformer encoder.

As this architecture makes patch position an explicit part of the model input, it raises the question on whether a ViT classifies an object solely based on the object’s visual shape, or is it relying on where the object appears in the patch grid?

As such, the hypothesis is:
> A ViT trained from scratch on a dataset where each class appears only in one fixed quadrant will achieve high accuracy on same-quadrant test images but significantly lower accuracy on images where the same shapes are moved to other quadrants and not included in the training. This would indicate that the model has learned an absolute-position shortcut rather than a purely shape-based representation.

---

# Related Work + Motivation

Geirhos et al. describe the concept of shortcut learning where models implicitly learn "shortcuts" as rules that achieve strong benchmark performance but do not transfer reliably to more challenging conditions. In this project, the possible shortcut is absolute patch position. For example, learning that embeddings with positional encoding corresponding to the "top-left" region means "square” instead of learning the visual structure of a square.

Kayhan and van Gemert show that even CNNs, which are often commonly assumed and claimed in literature to be translation-invariant, can indeed exploit absolute spatial location. Their experiments with CNNs demonstrate that models can classify shapes (e.g., chess piece) differently depending on whether it appears in the top-left or bottom-right of an image.

Although Kayhan and van Gemert focus on CNNs, the same idea is natural to test in Vision Transformers because ViTs explicitly divide images into patches and combine patch embeddings with positional information. Therefore, the proposed dataset tests whether a vision model learns the shape itself or relies on the patch/quadrant where the shape appears.

---
# Dataset - ViT Patch Quadrant Shapes
### Dataset - Links

Dataset: https://www.kaggle.com/datasets/johnylamw/vit-patch-quadrant-shapes

Dataset Generation Code: https://github.com/johnylamw/ViT-Shape-Patches-Dataset

---

### Setup
'Controlled' Configurations:
```
Image size: 224×224
Patch size: 16×16
Patch grid: 14×14
Classes: square, circle, triangle, diamond
Shape size: 8–10 pixels
Background: white
Shape color: black
```

Dataset splits:

| Split | Folder | Placement | Images |
|---|---|---|---:|
| Train | `train` | Training / seen-quadrant | 20,000 |
| Seen-quadrant test | `test_train_quadrant` | Training / seen-quadrant | 4,000 |
| Unseen-quadrant test | `test_out_of_train_quadrant` | Unseen-quadrant test | 12,000 |

Quadrant Mappings:
```
Training / seen-quadrant:
square → top-left
circle → top-right
triangle → bottom-left
diamond → bottom-right

Unseen-quadrant test:
square → other quadrants (non top-left)
circle → other quadrants (non top-right)
triangle → other quadrants (non bottom-left)
diamond → other quadrants (non bottom-right)
```

<img src="./assets/figure_1_patch_grid.png" alt="Logo" width="500">

**Figure 1. ViT patch grid.** Each 224×224 image is divided into a 14×14 grid of 16×16 patches. During training, each shape class is restricted to one quadrant: squares in the top-left, circles in the top-right, triangles in the bottom-left, and diamonds in the bottom-right. Each colored cell represents a possible patch location for that shape during training.

<img src="./assets/figure_2_dataset_examples.png" alt="Logo" width="500">

**Figure 2. Example generated images.** Train and seen-quadrant examples preserve the class-quadrant mapping, while unseen-quadrant examples move each shape to a non-training quadrant. 
- NOTE: The faint cross indicates the quadrant boundaries and is not presented in the actual image.

Each generated image starts with a class label: square, circle, triangle, or diamond. Matching the standard ViT set-up, the image size is 224×224 pixels where each of the patch size is 16×16, therefore, this creates a 14×14 patch grid. This patch grid is then divided into four 7×7 quadrants: `top-left`, `top-right`, `bottom-left`, and `bottom-right`.

For the training and seen-quadrant splits, each shape class is assigned to only one quadrant. In our case, squares are generated only in the top-left, circles only in the top-right, and so on... After choosing the allowed quadrant, the generator randomly selects one 16×16 patch inside that quadrant out of the 49 (7 x 7) available patches. The center of the shape is placed near the center of that patch, with a small random jitter of ±2 pixels. 

Additionally, the shape size is randomly sampled between 8 and 10 pixels for the shape to remain inside one ViT patch and reduces "leakage" to neighboring patches. Finally, the chosen shape is drawn in black on the white 224×224 image.

For the unseen-quadrant test split, the class label stays the same, but the allowed position changes. Each shape is generated only in the three quadrants that were not used for that class during training. In this case, a square may only appear in the top-right, bottom-left, or bottom-right quadrant.



---
#### Evaluation Plan

To conduct the evaluation on this dataset, the ViT model should be trained on the `train` split and evaluated separately on `test_train_quadrant` and `test_out_of_train_quadrant`.

The main metric is the accuracy gap:

`seen-quadrant accuracy - unseen-quadrant accuracy`

A large gap suggests that the model learned the class-quadrant shortcut. More specifically, if a square moved to the bottom-right quadrant is predicted as diamond, that suggests the model learned the bottom-right position cue rather than the square shape.

---
#### References

- Geirhos et al., "Shortcut learning in deep neural networks", Nature Machine Intelligence, 2020. https://arxiv.org/abs/2004.07780
- Kayhan and van Gemert, "On Translation Invariance in CNNs: Convolutional Layers can Exploit Absolute Spatial Location", CVPR 2020. https://arxiv.org/abs/2003.07064
- Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", ICLR 2021. https://arxiv.org/abs/2010.11929