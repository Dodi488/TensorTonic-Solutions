# <span style="font-size: 20px;">Overlapping Max Pooling</span>

<span style="font-size: 14px;">Pooling is a downsampling operation in CNNs that reduces spatial dimensions of feature maps by summarizing local regions into single values. In AlexNet (Krizhevsky, Sutskever, and Hinton, 2012), overlapping max pooling was a deliberate architectural choice that contributed to the network's landmark top-5 error rate of 15.3% on ILSVRC-2012.</span>

---

## <span style="font-size: 16px;">What Pooling Does</span>

<span style="font-size: 14px;">Pooling slides a fixed-size window across an input feature map and computes a single summary value per position, producing a smaller output that retains the most important information while discarding fine-grained spatial detail.</span>

<span style="font-size: 14px;">Pooling serves four purposes.</span>

* <span style="font-size: 14px;">**Spatial downsampling.** Pooling reduces height and width, which decreases the number of activations for subsequent layers. In AlexNet, the three pooling layers take the feature maps from 55x55 down to 6x6.</span>
* <span style="font-size: 14px;">**Translation invariance.** Small spatial shifts produce similar pooled outputs, helping generalization.</span>
* <span style="font-size: 14px;">**Reduced computational cost.** Smaller feature maps mean fewer operations in subsequent layers.</span>
* <span style="font-size: 14px;">**Control of overfitting.** Summarizing local regions acts as regularization. The AlexNet paper notes overlapping pooling made the model "slightly more difficult to overfit."</span>

<span style="font-size: 14px;">Pooling operates independently per channel and per sample, so the channel count and the batch size are unchanged. Only the spatial dimensions (height and width) are reduced.</span>

---

## <span style="font-size: 16px;">Max Pooling vs Average Pooling</span>

### <span style="font-size: 14px;">Max Pooling</span>

<span style="font-size: 14px;">Max pooling selects the largest value from each $k \times k$ window. With stride $s$, the window for output position $(i, j)$ starts at row $i \cdot s$ and column $j \cdot s$ of one channel $x$.</span>

$$
y_{i,j} = \max_{0 \leq m < k, \; 0 \leq q < k} x_{i \cdot s+m, \; j \cdot s+q}
$$

<span style="font-size: 14px;">The comparison uses the signed values, so a window that holds only negative numbers returns its least negative entry. During backpropagation, the gradient flows only to the position that held the maximum, and all other positions receive zero gradient.</span>

### <span style="font-size: 14px;">Average Pooling</span>

<span style="font-size: 14px;">Average pooling computes the arithmetic mean of all values within each window.</span>

$$
y_{i,j} = \frac{1}{k^2} \sum_{m=0}^{k-1} \sum_{q=0}^{k-1} x_{i \cdot s+m, \; j \cdot s+q}
$$

<span style="font-size: 14px;">During backpropagation it distributes the gradient equally to all positions in the window.</span>

### <span style="font-size: 14px;">Why AlexNet Used Max Pooling</span>

* <span style="font-size: 14px;">**It preserves the strongest activations.** After ReLU, the most informative signal is the magnitude of the strongest activation. Average pooling dilutes it by blending in weaker or zero activations.</span>
* <span style="font-size: 14px;">**It focuses the gradient.** Gradients flow only through the max position, strengthening the most discriminative features.</span>
* <span style="font-size: 14px;">**It is robust to sparse activations.** After ReLU, many activations are zero. Max pooling ignores the zeros whenever the window holds a positive value, while average pooling is dragged down by them.</span>
* <span style="font-size: 14px;">**It performed well in practice.** Max pooling was the common choice for image classification networks of that era.</span>

---

## <span style="font-size: 16px;">Key Equations</span>

### <span style="font-size: 14px;">Output Dimension Formula</span>

<span style="font-size: 14px;">For input size $H_{in} \times W_{in}$, kernel size $k$, and stride $s$ with no padding, the output sizes are as follows.</span>

$$
H_{out} = \left\lfloor \frac{H_{in} - k}{s} \right\rfloor + 1
$$

$$
W_{out} = \left\lfloor \frac{W_{in} - k}{s} \right\rfloor + 1
$$

<span style="font-size: 14px;">AlexNet pooling always uses padding $p = 0$, and this problem does too. The convolution formula includes a $+2p$ term in the numerator, which has no counterpart here. The floor means that only windows that fit completely inside the input are used, so when $H_{in} - k$ is not divisible by $s$, the last rows are not covered by any window. For $H_{in} = 6$, $k = 3$ and $s = 2$ the output height is $\lfloor 3/2 \rfloor + 1 = 2$, and the windows cover rows 0 to 2 and rows 2 to 4, which leaves row 5 unused.</span>

### <span style="font-size: 14px;">Max Pooling Operation</span>

<span style="font-size: 14px;">This problem stores activations in NHWC layout, $(B, H, W, C)$, with the channel dimension last. For input $X$, the output for sample $b$ at position $(i, j)$ and channel $c$ is given below.</span>

$$
Y_{b,i,j,c} = \max_{0 \leq m < k, \; 0 \leq q < k} X_{b, \; i \cdot s + m, \; j \cdot s + q, \; c}
$$

<span style="font-size: 14px;">The sample index $b$ and the channel index $c$ are the same in input and output, since pooling operates on every sample and every channel independently.</span>

### <span style="font-size: 14px;">Full Output Shape</span>

<span style="font-size: 14px;">An input of shape $(B, H_{in}, W_{in}, C)$ produces an output of the following shape.</span>

$$
(B, \; H_{out}, \; W_{out}, \; C)
$$

<span style="font-size: 14px;">Batch size $B$ and channel count $C$ are unchanged. Only the spatial dimensions $H$ and $W$ are reduced, which is a key distinction from convolutional layers, where the number of filters sets the output channel count.</span>

---

## <span style="font-size: 16px;">Tensor Layout in PyTorch</span>

<span style="font-size: 14px;">PyTorch's pooling function torch.nn.functional.max_pool2d assumes a channels-first layout, $(B, C, H, W)$, and always pools over the last two dimensions. An NHWC tensor therefore has to be permuted with the dimension order (0, 3, 1, 2) before the call, and the result has to be permuted back with the order (0, 2, 3, 1) so that the output is NHWC again.</span>

<span style="font-size: 14px;">If the NHWC tensor is passed in directly, the function treats $H$ as the channel count and pools over $W$ and $C$. An input of shape $(1, 27, 27, 96)$ with $k = 3$ and $s = 2$ then comes back with shape $(1, 27, 13, 47)$ instead of $(1, 13, 13, 96)$.</span>

<span style="font-size: 14px;">Three settings of that function matter here. Its stride defaults to the kernel size, so leaving the stride out gives non-overlapping windows, and a 27x27 map pooled with $k = 3$ comes out as 9x9 instead of 13x13. Its padding defaults to 0, which matches this problem, while a padding of 1 would turn 27x27 into 14x14. Its ceil mode is off by default, which matches the floor in the output size formula, while ceil mode would add a partial window and turn an input height of 6 with $k = 3$ and $s = 2$ into 3 output rows instead of 2.</span>

<span style="font-size: 14px;">The function in this problem is also named max_pool2d. Importing the functional module under the name F and calling it as F.max_pool2d keeps the two apart, while importing the library function by its bare name would be overwritten by the new definition.</span>

<span style="font-size: 14px;">Max pooling only selects values and performs no arithmetic on them, so the output holds exact copies of input entries and keeps the dtype of the input. A float32 input gives a float32 output and a float64 input gives a float64 output.</span>

---

## <span style="font-size: 16px;">Overlapping vs Non-Overlapping Pooling</span>

### <span style="font-size: 14px;">Non-Overlapping Pooling</span>

<span style="font-size: 14px;">When $s = k$, adjacent windows tile the input without sharing pixels. A common choice is $k = 2, s = 2$, which halves both spatial dimensions. Each covered input pixel contributes to exactly one output value.</span>

### <span style="font-size: 14px;">Overlapping Pooling</span>

<span style="font-size: 14px;">When $s < k$, adjacent windows share pixels. The overlap is $k - s$ pixels along each spatial dimension. AlexNet uses $k = 3, s = 2$, giving 1 pixel of overlap.</span>

<span style="font-size: 14px;">Consider a one-dimensional input with positions $[0, 1, 2, 3, 4]$, $k=3$ and $s=2$.</span>

* <span style="font-size: 14px;">**Window 1** covers positions $[0, 1, 2]$.</span>
* <span style="font-size: 14px;">**Window 2** covers positions $[2, 3, 4]$.</span>

<span style="font-size: 14px;">Position 2 is shared by both windows, so it is the overlapping pixel.</span>

### <span style="font-size: 14px;">Why Overlapping Pooling Helps</span>

<span style="font-size: 14px;">Shared pixels create information redundancy, acting as a mild regularizer that produces a smoother representation and makes it harder to memorize exact spatial configurations.</span>

<span style="font-size: 14px;">It also provides gentler downsampling. A window of $k=3$ with $s=3$ turns 27x27 into 9x9, while $k=3$ with $s=2$ yields 13x13, which preserves more spatial resolution.</span>

---

## <span style="font-size: 16px;">Paper Context and Design Decisions</span>

### <span style="font-size: 14px;">What the Paper Says</span>

<span style="font-size: 14px;">Krizhevsky et al. (2012) state, "We generally observe that models with overlapping pooling find it slightly more difficult to overfit." This was significant because overfitting was a major concern for AlexNet's ~60 million parameters trained on only 1.2 million images.</span>

### <span style="font-size: 14px;">Measured Error Reduction</span>

<span style="font-size: 14px;">Switching from non-overlapping ($k=2, s=2$) to overlapping ($k=3, s=2$) reduced top-1 error by 0.4% and top-5 error by 0.3%. These fractions mattered in ILSVRC where top entries were separated by less than 1%.</span>

### <span style="font-size: 14px;">Where Pooling Is Applied in AlexNet</span>

<span style="font-size: 14px;">Pooling follows only three of the five convolutional layers.</span>

* <span style="font-size: 14px;">**Conv1** is followed by Pool1.</span>
* <span style="font-size: 14px;">**Conv2** is followed by Pool2.</span>
* <span style="font-size: 14px;">**Conv3** has no pooling after it.</span>
* <span style="font-size: 14px;">**Conv4** has no pooling after it.</span>
* <span style="font-size: 14px;">**Conv5** is followed by Pool5.</span>

<span style="font-size: 14px;">Pooling is omitted after Conv3 and Conv4, where the feature maps are already small (13x13), so the three layers Conv3, Conv4 and Conv5 all work at that resolution.</span>

### <span style="font-size: 14px;">Regularization Role</span>

<span style="font-size: 14px;">Overlapping pooling was one of several regularization techniques in AlexNet, alongside data augmentation (random crops, flips, PCA color augmentation) and dropout in FC layers. Each contributed a small but additive improvement.</span>

---

## <span style="font-size: 16px;">Where Pooling Fits in the AlexNet Pipeline</span>

<span style="font-size: 14px;">Each convolutional block follows the order **Conv -> ReLU -> (optional LRN) -> (optional Pool)**. LRN is applied after Conv1 and Conv2, and pooling is applied after Conv1, Conv2, and Conv5.</span>

### <span style="font-size: 14px;">Full Spatial Dimension Trace</span>

<span style="font-size: 14px;">All pooling layers use $k = 3, s = 2$.</span>

<span style="font-size: 14px;">**The input** has size $224 \times 224 \times 3$.</span>

<span style="font-size: 14px;">**Conv1** has 96 filters of size $11 \times 11$ with stride 4 and no padding.</span>

$$
H_{out} = \left\lfloor \frac{224 - 11}{4} \right\rfloor + 1 = 54
$$

<span style="font-size: 14px;">The paper reports 55x55 feature maps, which is the size an input of 227x227 gives, since $\lfloor (227 - 11)/4 \rfloor + 1 = 55$. The trace below follows the paper and continues from $55 \times 55 \times 96$.</span>

<span style="font-size: 14px;">**Pool1** uses $k = 3, s = 2$.</span>

$$
H_{out} = \left\lfloor \frac{55 - 3}{2} \right\rfloor + 1 = 27
$$

<span style="font-size: 14px;">**The output of Pool1** has size $27 \times 27 \times 96$.</span>

<span style="font-size: 14px;">**Conv2** has 256 filters of size $5 \times 5$ with stride 1 and padding 2, and its output has size $27 \times 27 \times 256$.</span>

<span style="font-size: 14px;">**Pool2** uses $k = 3, s = 2$.</span>

$$
H_{out} = \left\lfloor \frac{27 - 3}{2} \right\rfloor + 1 = 13
$$

<span style="font-size: 14px;">**The output of Pool2** has size $13 \times 13 \times 256$.</span>

<span style="font-size: 14px;">**Conv3** has 384 filters of size $3 \times 3$ with stride 1 and padding 1, and its output has size $13 \times 13 \times 384$ (no pooling).</span>

<span style="font-size: 14px;">**Conv4** has 384 filters of size $3 \times 3$ with stride 1 and padding 1, and its output has size $13 \times 13 \times 384$ (no pooling).</span>

<span style="font-size: 14px;">**Conv5** has 256 filters of size $3 \times 3$ with stride 1 and padding 1, and its output has size $13 \times 13 \times 256$.</span>

<span style="font-size: 14px;">**Pool5** uses $k = 3, s = 2$.</span>

$$
H_{out} = \left\lfloor \frac{13 - 3}{2} \right\rfloor + 1 = 6
$$

<span style="font-size: 14px;">**The output of Pool5** has size $6 \times 6 \times 256$.</span>

<span style="font-size: 14px;">This output is flattened to $6 \times 6 \times 256 = 9216$ values, which feed FC6 (4096) -> FC7 (4096) -> FC8 (1000 classes) with softmax.</span>

---

## <span style="font-size: 16px;">Numerical Example</span>

<span style="font-size: 14px;">Overlapping max pooling with $k = 3, s = 2$ on a 5x5 single-channel feature map.</span>

### <span style="font-size: 14px;">Input Feature Map (5x5)</span>

$$
X = \begin{bmatrix} 1 & 3 & 2 & 7 & 4 \\ 5 & 6 & 8 & 1 & 3 \\ 2 & 9 & 4 & 6 & 5 \\ 3 & 1 & 7 & 2 & 8 \\ 4 & 5 & 3 & 9 & 1 \end{bmatrix}
$$

### <span style="font-size: 14px;">Output Dimensions</span>

$$
H_{out} = \left\lfloor \frac{5 - 3}{2} \right\rfloor + 1 = 2
$$

<span style="font-size: 14px;">Output is $2 \times 2$ with 4 pooling windows.</span>

### <span style="font-size: 14px;">Window Positions and Their Contents</span>

<span style="font-size: 14px;">**Window (0, 0)** covers rows 0 to 2 and columns 0 to 2.</span>

$$
W_{0,0} = \begin{bmatrix} 1 & 3 & 2 \\ 5 & 6 & 8 \\ 2 & 9 & 4 \end{bmatrix}
$$

<span style="font-size: 14px;">$\max(W_{0,0}) = 9$</span>

<span style="font-size: 14px;">**Window (0, 1)** covers rows 0 to 2 and columns 2 to 4.</span>

$$
W_{0,1} = \begin{bmatrix} 2 & 7 & 4 \\ 8 & 1 & 3 \\ 4 & 6 & 5 \end{bmatrix}
$$

<span style="font-size: 14px;">$\max(W_{0,1}) = 8$</span>

<span style="font-size: 14px;">**Window (1, 0)** covers rows 2 to 4 and columns 0 to 2.</span>

$$
W_{1,0} = \begin{bmatrix} 2 & 9 & 4 \\ 3 & 1 & 7 \\ 4 & 5 & 3 \end{bmatrix}
$$

<span style="font-size: 14px;">$\max(W_{1,0}) = 9$</span>

<span style="font-size: 14px;">**Window (1, 1)** covers rows 2 to 4 and columns 2 to 4.</span>

$$
W_{1,1} = \begin{bmatrix} 4 & 6 & 5 \\ 7 & 2 & 8 \\ 3 & 9 & 1 \end{bmatrix}
$$

<span style="font-size: 14px;">$\max(W_{1,1}) = 9$</span>

### <span style="font-size: 14px;">Output Feature Map (2x2)</span>

$$
Y = \begin{bmatrix} 9 & 8 \\ 9 & 9 \end{bmatrix}
$$

### <span style="font-size: 14px;">Identifying the Overlap Regions</span>

* <span style="font-size: 14px;">**Windows (0, 0) and (0, 1)** share column 2 in rows 0 to 2, which holds the values $(0,2)=2$, $(1,2)=8$ and $(2,2)=4$.</span>
* <span style="font-size: 14px;">**Windows (0, 0) and (1, 0)** share row 2 in columns 0 to 2, which holds the values $(2,0)=2$, $(2,1)=9$ and $(2,2)=4$.</span>
* <span style="font-size: 14px;">**Windows (1, 0) and (1, 1)** share column 2 in rows 2 to 4, which holds the values $(2,2)=4$, $(3,2)=7$ and $(4,2)=3$.</span>
* <span style="font-size: 14px;">**Windows (0, 1) and (1, 1)** share row 2 in columns 2 to 4, which holds the values $(2,2)=4$, $(2,3)=6$ and $(2,4)=5$.</span>
* <span style="font-size: 14px;">**All four windows** share the pixel $(2,2)=4$.</span>

<span style="font-size: 14px;">The shared value $(2,1)=9$ is the maximum of both window (0, 0) and window (1, 0), which is why 9 appears twice in the first output column. With non-overlapping $k = 2, s = 2$, no pixel would appear in more than one window.</span>

---

## <span style="font-size: 16px;">Pooling in Modern Architectures</span>

### <span style="font-size: 14px;">Strided Convolutions Replacing Pooling</span>

<span style="font-size: 14px;">Springenberg et al. (2015) showed max pooling can be replaced by stride-2 convolutions without accuracy loss. ResNet (He et al., 2015) adopted this. The advantage: downsampling becomes learnable rather than fixed.</span>

### <span style="font-size: 14px;">Global Average Pooling</span>

<span style="font-size: 14px;">Lin et al. (2014) introduced GAP as a replacement for FC layers. It computes the spatial average per channel, outputting a vector of length $C$ from a $C \times H \times W$ feature map. This dramatically reduces parameters and was adopted by GoogLeNet (Szegedy et al., 2015) and ResNet.</span>

### <span style="font-size: 14px;">Adaptive Pooling in PyTorch</span>

<span style="font-size: 14px;">PyTorch's adaptive pooling layers, nn.AdaptiveMaxPool2d and nn.AdaptiveAvgPool2d, take the desired output size in place of a kernel size and stride. For example, nn.AdaptiveAvgPool2d((1, 1)) implements GAP regardless of input size.</span>

### <span style="font-size: 14px;">Why Pooling Is Less Common in Modern Designs</span>

* <span style="font-size: 14px;">**Information loss.** Max pooling permanently discards spatial info, harming tasks requiring fine-grained detail (detection, segmentation).</span>
* <span style="font-size: 14px;">**Learnable alternatives.** Strided convolutions achieve the same reduction while learning optimal downsampling via backpropagation.</span>
* <span style="font-size: 14px;">**Architectural simplicity.** Modern architectures favor uniform building blocks.</span>
* <span style="font-size: 14px;">**Attention mechanisms.** Hierarchical vision transformers such as Swin reduce resolution with patch merging in place of pooling.</span>

<span style="font-size: 14px;">Despite these trends, GAP before the final classifier remains common, and max pooling persists in lightweight edge models.</span>

---

## <span style="font-size: 16px;">Pitfalls</span>

### <span style="font-size: 14px;">Confusing the Pooling Output Formula with the Convolution Output Formula</span>

<span style="font-size: 14px;">AlexNet pooling uses no padding, so the correct formula is the one below.</span>

$$
H_{out} = \left\lfloor \frac{H_{in} - k}{s} \right\rfloor + 1
$$

<span style="font-size: 14px;">Do not add a $+2p$ term as for convolution. This error propagates through the network, causing dimension mismatches.</span>

### <span style="font-size: 14px;">Forgetting That Pooling Preserves the Channel Count</span>

<span style="font-size: 14px;">Pooling operates per channel and does not change channel count. An input of size $27 \times 27 \times 96$ with $k=3, s=2$ produces $13 \times 13 \times 96$. Convolution differs, because its output channel count equals the number of filters.</span>

### <span style="font-size: 14px;">Off-by-One Errors with Overlapping Windows</span>

<span style="font-size: 14px;">The floor operation and $+1$ are easy to forget. Take $H_{in}=13, k=3, s=2$ as an example.</span>

$$
H_{out} = \left\lfloor \frac{13 - 3}{2} \right\rfloor + 1 = 6
$$

<span style="font-size: 14px;">Forgetting $+1$ gives 5 instead of 6. Also, overlap width is $k - s$ pixels (1 pixel for $k=3, s=2$), not 2.</span>

### <span style="font-size: 14px;">Taking the Maximum of Absolute Values</span>

<span style="font-size: 14px;">Max pooling compares signed values. For a window that holds $-5$, $-2$, $-7$ and $-3$ the result is $-2$. Taking the maximum of the absolute values would give 7, and picking the entry with the largest magnitude would give $-7$. Inside AlexNet the inputs to pooling come after ReLU and are never negative, but the operation itself is defined for any real values.</span>

### <span style="font-size: 14px;">Assuming Pooling Has Learnable Parameters</span>

<span style="font-size: 14px;">Max and average pooling have zero learnable parameters. When counting AlexNet's ~60M parameters, pooling contributes zero. Behavior is fixed once $k$ and $s$ are chosen.</span>

### <span style="font-size: 14px;">Ignoring That Pooling Discards Spatial Information Permanently</span>

<span style="font-size: 14px;">Max pooling is not invertible, because the locations and values of non-max elements are permanently lost.</span>

* <span style="font-size: 14px;">**For classification** this is acceptable, since the final prediction only needs to know what is in the image.</span>
* <span style="font-size: 14px;">**For segmentation and detection** it is a problem. Architectures like U-Net and FPN use skip connections to recover the discarded spatial information.</span>
* <span style="font-size: 14px;">**For unpooling** the max indices have to be stored during the forward pass, which adds memory overhead.</span>

---