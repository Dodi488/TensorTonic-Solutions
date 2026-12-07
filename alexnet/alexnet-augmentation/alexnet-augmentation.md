# <span style="font-size: 20px;">Data Augmentation</span>

<span style="font-size: 14px;">Data augmentation artificially expands a training dataset by applying label-preserving transformations to existing images. In AlexNet (Krizhevsky, Sutskever & Hinton, 2012), augmentation was a primary defense against overfitting a network with about 60 million parameters on about 1.2 million ImageNet images. The authors used two augmentation strategies, both computed on the CPU while the GPU trained on the previous batch. This problem implements the two steps of the first strategy, the crop and the horizontal flip, on PyTorch tensors.</span>

---

## <span style="font-size: 16px;">What Data Augmentation Is and What It Does</span>

<span style="font-size: 14px;">Augmentation takes an original training example and produces new examples through random transformations that preserve the semantic label. A photo of a cat remains a cat whether it is cropped, flipped, or color-shifted.</span>

* <span style="font-size: 14px;">**Augmentation expands the training set.** If each image yields $k$ augmented versions, the effective dataset grows by a factor of $k$. The paper counts a factor of 2048 for its crop-and-flip scheme, which extracts 224x224 patches from each 256x256 image.</span>
* <span style="font-size: 14px;">**Augmentation reduces overfitting.** The network almost never sees the exact same pixel arrangement twice, which pushes it to learn robust features in place of memorizing specific patterns.</span>
* <span style="font-size: 14px;">**Augmentation improves generalization.** It encodes prior knowledge about invariances (translation, reflection, illumination) directly into the data pipeline.</span>
* <span style="font-size: 14px;">**Augmentation is critical for deep networks.** AlexNet had about 60 million parameters and only about 1.2 million training images. The paper reports that the network overfits substantially without the crop-and-flip scheme.</span>

---

## <span style="font-size: 16px;">Key Equations</span>

### <span style="font-size: 14px;">Random Crop Extraction</span>

<span style="font-size: 14px;">Given an image $I$ of size $256 \times 256$, a crop of height $h$ and width $w$ (both 224 in the paper) is extracted at a random position $(y, x)$, the row and column of its top-left corner.</span>

$$
I_{\text{crop}} = I[y : y + h, \; x : x + w, \; :]
$$

<span style="font-size: 14px;">The offsets are sampled uniformly over the positions that keep the crop inside the image.</span>

$$
y \sim \text{Uniform}\{0, 1, \ldots, H - h\}, \quad x \sim \text{Uniform}\{0, 1, \ldots, W - w\}
$$

<span style="font-size: 14px;">With $H = W = 256$ and $h = w = 224$, both $y$ and $x$ range from 0 to 32, which gives $33^2 = 1089$ distinct positions. The paper counts $(256 - 224)^2 = 1024$ positions, which is where its factor of 2048 comes from.</span>

<span style="font-size: 14px;">In this problem the image is a tensor in HWC layout with shape $(H, W, C)$, the crop is square with $h = w$ equal to crop_size, and the offsets arrive as the arguments crop_y and crop_x. The first tensor dimension is the height, so crop_y selects rows and crop_x selects columns, and every channel is kept. The result has shape (crop_size, crop_size, $C$).</span>

### <span style="font-size: 14px;">Horizontal Flip</span>

<span style="font-size: 14px;">A horizontal flip reverses the width dimension and leaves the rows and the channels in place. The paper applies it with probability 0.5.</span>

$$
I_{\text{flip}}[y, x, c] = I_{\text{crop}}[y, \; w - 1 - x, \; c]
$$

$$
I_{\text{aug}} = \begin{cases} I_{\text{flip}} & \text{with probability } 0.5 \\ I_{\text{crop}} & \text{with probability } 0.5 \end{cases}
$$

<span style="font-size: 14px;">A random decision with probability $p$ is made by drawing a number $u$ uniformly from $[0, 1)$ and flipping when $u < p$. In this problem the draw arrives as the argument flip_rand, so the function is deterministic. The comparison is strict, which means a draw exactly equal to $p$ does not flip, and $p = 0$ never flips.</span>

### <span style="font-size: 14px;">PCA Color Augmentation</span>

<span style="font-size: 14px;">Let $\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3 \in \mathbb{R}^3$ be the eigenvectors and $\lambda_1, \lambda_2, \lambda_3$ the eigenvalues of the $3 \times 3$ RGB covariance matrix over the training set. The following perturbation is added to every pixel.</span>

$$
\Delta I = [\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3] \begin{bmatrix} \alpha_1 \lambda_1 \\ \alpha_2 \lambda_2 \\ \alpha_3 \lambda_3 \end{bmatrix}
$$

<span style="font-size: 14px;">Each $\alpha_i$ is drawn from a Gaussian with mean 0 and standard deviation 0.1. The same $\Delta I \in \mathbb{R}^3$ is added to every pixel, which produces a coherent color shift across the image and no per-pixel noise. This problem does not ask for the color step, and it is described here to complete the picture of the paper.</span>

---

## <span style="font-size: 16px;">AlexNet's Two Augmentation Strategies</span>

### <span style="font-size: 14px;">Strategy 1: Random Cropping with Horizontal Flipping</span>

* <span style="font-size: 14px;">**Rescale.** The image is resized so that its shorter side is 256 pixels, and the central 256x256 patch is kept.</span>
* <span style="font-size: 14px;">**Random crop.** A 224x224 patch is extracted from a random position, with its top-left corner $(y, x)$ sampled from the offsets 0 through 32.</span>
* <span style="font-size: 14px;">**Random flip.** The patch is flipped horizontally with probability 0.5, which doubles the number of distinct patches.</span>
* <span style="font-size: 14px;">**Augmentation factor.** The paper counts $1024 \times 2 = 2048$ augmented examples per image. Counting every offset from 0 through 32 gives $1089 \times 2 = 2178$.</span>

<span style="font-size: 14px;">Cropping introduces translation invariance, and flipping introduces mirror-reflection invariance. Both are appropriate for most ImageNet object categories.</span>

### <span style="font-size: 14px;">Strategy 2: PCA Color Augmentation (Fancy PCA)</span>

<span style="font-size: 14px;">PCA is performed on all RGB pixel values across the ImageNet training set, which yields three eigenvectors and eigenvalues that capture the principal directions of color variation. At training time, three scalars $\alpha_i$ are sampled per image from a Gaussian with mean 0 and standard deviation 0.1.</span>

$$
\Delta I = \alpha_1 \lambda_1 \mathbf{p}_1 + \alpha_2 \lambda_2 \mathbf{p}_2 + \alpha_3 \lambda_3 \mathbf{p}_3
$$

<span style="font-size: 14px;">The first principal component roughly corresponds to brightness, and the others capture color-opponent variation. The paper notes, "This scheme approximately captures an important property of natural images, namely, that object identity is invariant to changes in the intensity and color of the illumination."</span>

<span style="font-size: 14px;">Fresh $\alpha_i$ values are drawn each time an image is used for training, which keeps the views diverse without storing augmented images.</span>

---

## <span style="font-size: 16px;">Paper Context and Design Decisions</span>

### <span style="font-size: 14px;">Computational Efficiency</span>

<span style="font-size: 14px;">Both strategies generate transformed images on the fly from the originals with very little computation, which avoids storing them on disk. The paper states, "The transformed images are generated in Python code on the CPU while the GPU is training on the previous batch of images. So these data augmentation schemes are, in effect, computationally free."</span>

### <span style="font-size: 14px;">Error Reduction</span>

<span style="font-size: 14px;">The paper reports that PCA color augmentation reduced the top-1 error rate by over 1%. The contribution of cropping and flipping is harder to isolate, and the paper states that without this scheme the network suffers from substantial overfitting, which would have forced the authors to use much smaller networks.</span>

### <span style="font-size: 14px;">On-the-Fly Generation</span>

<span style="font-size: 14px;">Augmentation is applied during training and is not a preprocessing pass. Each epoch, the network sees a different augmented version of each image. This on-the-fly approach became standard in later deep learning pipelines.</span>

---

## <span style="font-size: 16px;">Why Augmentation Works as Regularization</span>

* <span style="font-size: 14px;">**The network rarely sees the same image twice.** With more than a thousand crop positions, 2 flip states, and a continuous color perturbation, the space of augmented versions per image is effectively unlimited, which prevents memorization.</span>
* <span style="font-size: 14px;">**The dataset is effectively multiplied.** Multiplying the effective dataset size by 2048 through the discrete augmentations alone reduces variance in the bias-variance tradeoff and pushes the model toward features that capture the true distribution. The paper points out that the resulting examples are highly interdependent, so the gain is smaller than 2048 independent images would give.</span>
* <span style="font-size: 14px;">**Augmentation forces invariance.** Training on flipped images teaches flip invariance, translated crops teach translation invariance, and color perturbation teaches illumination invariance. Each one reduces the effective complexity of the function to learn.</span>
* <span style="font-size: 14px;">**Augmentation trades a little bias for less variance.** It biases the network toward transformation-invariant solutions. For most object categories the label really is invariant to these transformations, so the bias costs little and the variance drops.</span>
* <span style="font-size: 14px;">**Augmentation implements Vicinal Risk Minimization (VRM).** Standard empirical risk minimization only considers the exact training examples. Augmentation minimizes the risk over a vicinity of each example, defined by the set of plausible transformations.</span>

---

## <span style="font-size: 16px;">Test-Time Augmentation in AlexNet</span>

### <span style="font-size: 14px;">The 10-Crop Procedure</span>

<span style="font-size: 14px;">At inference, each 256x256 test image yields 10 fixed 224x224 patches.</span>

* <span style="font-size: 14px;">Four patches come from the corners (top-left, top-right, bottom-left, bottom-right).</span>
* <span style="font-size: 14px;">One patch comes from the center.</span>
* <span style="font-size: 14px;">Five more patches are the horizontal flips of the first five.</span>

<span style="font-size: 14px;">The final prediction averages the 10 softmax outputs.</span>

$$
\hat{y} = \frac{1}{10} \sum_{i=1}^{10} f(I_i)
$$

### <span style="font-size: 14px;">Why It Works</span>

<span style="font-size: 14px;">Each patch provides a different view, and averaging reduces the variance of the prediction. For uncorrelated predictions with variance $\sigma^2$, averaging yields variance $\sigma^2 / 10$. In practice the patches overlap and their predictions are correlated, so the reduction is smaller.</span>

<span style="font-size: 14px;">This was an early systematic use of test-time augmentation (TTA) in deep learning. Modern TTA generalizes it with random augmentations and more views.</span>

---

## <span style="font-size: 16px;">Numerical Example</span>

<span style="font-size: 14px;">The first walkthrough follows all augmentation operations on a single training image at the sizes the paper uses. The second one uses small tensors whose values can be checked by hand.</span>

### <span style="font-size: 14px;">Step 1: Start with a 256x256 Image</span>

<span style="font-size: 14px;">The training image $I$ has shape $(256, 256, 3)$ and shows a golden retriever, with RGB values scaled to $[0, 1]$.</span>

### <span style="font-size: 14px;">Step 2: Random Crop</span>

<span style="font-size: 14px;">The sampled offsets are $y = 17$ and $x = 24$, and both lie in the valid range from 0 to 32.</span>

$$
I_{\text{crop}} = I[17:241, \; 24:248, \; :]
$$

<span style="font-size: 14px;">The result is a $(224, 224, 3)$ patch. The center crop has offsets $(16, 16)$, so this patch starts 1 row lower and 8 columns further right, and the retriever appears slightly up and to the left compared with the center crop.</span>

### <span style="font-size: 14px;">Step 3: Random Horizontal Flip</span>

<span style="font-size: 14px;">The sampled draw is $u = 0.37$. Since $u < 0.5$, the patch is flipped.</span>

$$
I_{\text{flip}}[y, x, c] = I_{\text{crop}}[y, \; 223 - x, \; c]
$$

<span style="font-size: 14px;">A retriever that faced left now faces right, and the label is preserved.</span>

### <span style="font-size: 14px;">Step 4: PCA Color Augmentation</span>

<span style="font-size: 14px;">The following eigenvectors and eigenvalues are representative values for ImageNet with pixel values in $[0, 1]$.</span>

$$
\mathbf{p}_1 = \begin{bmatrix} -0.5675 \\ -0.5808 \\ -0.5836 \end{bmatrix}, \quad \mathbf{p}_2 = \begin{bmatrix} -0.7192 \\ 0.0045 \\ 0.6948 \end{bmatrix}, \quad \mathbf{p}_3 = \begin{bmatrix} -0.4009 \\ 0.8140 \\ -0.4203 \end{bmatrix}
$$

$$
\lambda_1 = 0.2175, \quad \lambda_2 = 0.0188, \quad \lambda_3 = 0.0045
$$

<span style="font-size: 14px;">Note that $\lambda_1 \gg \lambda_2 \gg \lambda_3$, so most color variation lies along the first component (roughly brightness). The sampled values are $\alpha_1 = 0.12$, $\alpha_2 = -0.05$ and $\alpha_3 = 0.08$.</span>

<span style="font-size: 14px;">**Term 1** is $\alpha_1 \lambda_1 \mathbf{p}_1 = 0.0261 \times [-0.5675, -0.5808, -0.5836]^T = [-0.014812, -0.015159, -0.015232]^T$.</span>

<span style="font-size: 14px;">**Term 2** is $\alpha_2 \lambda_2 \mathbf{p}_2 = -0.00094 \times [-0.7192, 0.0045, 0.6948]^T = [0.000676, -0.000004, -0.000653]^T$.</span>

<span style="font-size: 14px;">**Term 3** is $\alpha_3 \lambda_3 \mathbf{p}_3 = 0.00036 \times [-0.4009, 0.8140, -0.4203]^T = [-0.000144, 0.000293, -0.000151]^T$.</span>

<span style="font-size: 14px;">The three terms add up to the total shift.</span>

$$
\Delta I = \begin{bmatrix} -0.01428 \\ -0.01487 \\ -0.01604 \end{bmatrix}
$$

<span style="font-size: 14px;">All channels decrease by a similar amount because the dominant perturbation is along $\mathbf{p}_1$, whose components are roughly equal, so the image gets slightly darker. On a $[0, 255]$ scale the shift is about $[-3.6, -3.8, -4.1]$, which is barely perceptible in a single image.</span>

### <span style="font-size: 14px;">Step 5: Final Augmented Image</span>

$$
I_{\text{aug}}[y, x, :] = I_{\text{flip}}[y, x, :] + \Delta I
$$

<span style="font-size: 14px;">This is one of a practically unlimited number of views of the original image.</span>

### <span style="font-size: 14px;">A Small Worked Example</span>

<span style="font-size: 14px;">Take a single-channel image with shape $(4, 5, 1)$ whose rows hold the values 1 to 5, 6 to 10, 11 to 15 and 16 to 20. A crop with crop_size 2, crop_y 2 and crop_x 1 keeps rows 2 and 3 and columns 1 and 2.</span>

$$
\begin{bmatrix} 1 & 2 & 3 & 4 & 5 \\ 6 & 7 & 8 & 9 & 10 \\ 11 & 12 & 13 & 14 & 15 \\ 16 & 17 & 18 & 19 & 20 \end{bmatrix} \;\to\; \begin{bmatrix} 12 & 13 \\ 17 & 18 \end{bmatrix}
$$

<span style="font-size: 14px;">Swapping the two offsets would keep rows 1 and 2 and columns 2 and 3, which holds the values 8, 9, 13 and 14, so the order of the offsets matters whenever they differ.</span>

<span style="font-size: 14px;">Now take an image with shape $(2, 3, 2)$ whose pixels, written as (channel 0, channel 1), are (1, 10), (2, 20), (3, 30) in the first row and (4, 40), (5, 50), (6, 60) in the second row. With $p = 0.5$ and a draw of 0.2 the image is flipped, because $0.2 < 0.5$. The first row becomes (3, 30), (2, 20), (1, 10) and the second row becomes (6, 60), (5, 50), (4, 40). The rows stay in their order and each pixel keeps its two channel values together. Only the column order is reversed. With a draw of exactly 0.5 the comparison $0.5 \lt 0.5$ is false, and the image is returned as it is.</span>

---

## <span style="font-size: 16px;">Crop and Flip on PyTorch Tensors</span>

<span style="font-size: 14px;">Both operations select values and never compute new ones, so the result has the dtype of the image and every value in it is an exact copy of an image value.</span>

* <span style="font-size: 14px;">**Slicing performs the crop.** A slice over the first two dimensions of an HWC tensor keeps a block of rows and columns with all channels. Slicing returns a view that shares memory with the image, which is fine as long as nothing writes into it.</span>
* <span style="font-size: 14px;">**The flip reverses dimension 1.** The function torch.flip takes the dimensions to reverse and returns a new tensor. Dimension 0 is the height in HWC layout, so reversing it turns the image upside down, and reversing dimension 2 reorders the color channels.</span>
* <span style="font-size: 14px;">**Negative slice steps are not available.** PyTorch tensors do not accept a slice with a negative step, so a reversal is written with torch.flip or with an index tensor that counts down.</span>
* <span style="font-size: 14px;">**Image libraries often use another layout.** Many PyTorch image tools store images as $(C, H, W)$, where the width is the last dimension. This problem keeps the HWC layout, where the width is dimension 1.</span>

---

## <span style="font-size: 16px;">Modern Augmentation Techniques</span>

<span style="font-size: 14px;">AlexNet's strategies were early examples, and the field has since expanded significantly.</span>

* <span style="font-size: 14px;">**AutoAugment and RandAugment** automate the choice of policy. AutoAugment (Cubuk et al., 2019) uses reinforcement learning to search for augmentation policies. RandAugment (Cubuk et al., 2020) reduces the search to two hyperparameters, the number of transformations $N$ and a shared magnitude $M$, and achieves comparable results at far lower cost.</span>
* <span style="font-size: 14px;">**CutMix** (Yun et al., 2019) pastes a rectangular region from one image onto another and mixes the labels in proportion to the area. It goes beyond label-preserving augmentation into label mixing.</span>
* <span style="font-size: 14px;">**Mixup** (Zhang et al., 2018) blends two images and their labels through a convex combination, $\tilde{x} = \lambda x_i + (1-\lambda)x_j$ and $\tilde{y} = \lambda y_i + (1-\lambda)y_j$, where $\lambda \sim \text{Beta}(\alpha, \alpha)$.</span>
* <span style="font-size: 14px;">**Cutout** (DeVries & Taylor, 2017) masks a random square region with zeros, which forces robustness to partial occlusion. It is a spatial analog of dropout applied to the input.</span>
* <span style="font-size: 14px;">**ColorJitter**, a transform in the torchvision library, is a modern relative of AlexNet's PCA color augmentation. It adjusts brightness, contrast, saturation, and hue with explicit control.</span>

<span style="font-size: 14px;">Later work expanded the set of transformations, automated the policy search, combined several images (Mixup, CutMix), and moved augmentation into feature space. The core principle that AlexNet demonstrated remains unchanged.</span>

---

## <span style="font-size: 16px;">Pitfalls</span>

* <span style="font-size: 14px;">**Offsets in the wrong order.** In HWC layout the row offset comes first. Using crop_x for the rows and crop_y for the columns returns a different patch whenever the two offsets differ, and it can run past the edge of a non-square image.</span>
* <span style="font-size: 14px;">**The wrong dimension flipped.** A horizontal flip reverses the width. Reversing the height gives a vertical flip, and reversing the channel dimension swaps colors, which turns an RGB image into a BGR image.</span>
* <span style="font-size: 14px;">**The boundary of the flip test.** The flip happens when the draw is strictly less than $p$. Using less than or equal changes the result when the draw equals $p$, and it would flip with $p = 0$ when the draw is 0.</span>
* <span style="font-size: 14px;">**Writing into the input.** An in-place operation on the image, or on a slice of it, changes the caller's tensor. Augmentation must leave the stored training image untouched, because the same image is augmented again in the next epoch.</span>
* <span style="font-size: 14px;">**Augmentation at test time by mistake.** Leaving random augmentation on during evaluation produces noisy, misleading metrics. Evaluation uses deterministic preprocessing (center crop, no flip, no color perturbation) unless predictions are deliberately averaged over several views.</span>
* <span style="font-size: 14px;">**Augmentations that change the label.** Not every transform preserves the label for every task. Flipping the digit 6 vertically produces a 9, and flipping a chest X-ray swaps the left and right lungs. Augmentations must be chosen with domain knowledge.</span>
* <span style="font-size: 14px;">**Color augmentation on tasks where color matters.** PCA color augmentation suits ImageNet and harms tasks where color separates the classes, such as ripe and unripe tomatoes.</span>
* <span style="font-size: 14px;">**Wrong validation preprocessing.** The validation set should use the same deterministic preprocessing as the test set (resize, center crop, normalize). Reusing the training data loader for validation is a common source of this bug.</span>
* <span style="font-size: 14px;">**Overly aggressive augmentation.** Extreme transformations produce images that no longer resemble the real distribution, and the network spends capacity on unrealistic inputs. The right intensity depends on the task.</span>
* <span style="font-size: 14px;">**Normalizing in the wrong place.** Normalization (mean subtraction and division by the standard deviation) is usually the last step, after the spatial augmentations and the color augmentations.</span>

---
