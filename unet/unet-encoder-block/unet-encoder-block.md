# <span style="font-size: 20px;">Encoder Block</span>

<span style="font-size: 14px;">The encoder block is the fundamental repeating unit of the contracting path in U-Net (Ronneberger, Fischer, and Brox, 2015), the fully convolutional network that set new benchmarks for biomedical image segmentation. Each encoder block applies two 3x3 convolutions, each followed by ReLU, and then a 2x2 max pooling operation, progressively reducing spatial resolution while increasing feature channels. The original paper uses unpadded convolutions, while this problem, like most modern implementations, uses same zero padding so that the convolutions keep height and width and only the pooling step changes the spatial size.</span>

---

## <span style="font-size: 16px;">What It Is</span>

<span style="font-size: 14px;">The encoder block is the building block of U-Net's **contracting path**, the left half of the U-shaped architecture. Each encoder block performs three operations in sequence.</span>

* <span style="font-size: 14px;">The **first convolution with bias and ReLU** extracts local features from the input and maps its $C_{in}$ channels to $C_1$ channels.</span>
* <span style="font-size: 14px;">The **second convolution with bias and ReLU** refines those features and maps $C_1$ channels to $C_2$ channels. In the paper both convolutions of a block produce the same number of channels, and in this problem the supplied kernels decide $C_1$ and $C_2$.</span>
* <span style="font-size: 14px;">The **2x2 max pooling with stride 2** halves the height and width, which serves as the downsampling step that increases the receptive field for the next block.</span>

<span style="font-size: 14px;">Critically, the encoder block produces **two outputs**, the pooled tensor (input to the next block) and the pre-pool feature map (saved as a **skip connection** for the decoder). The paper states that the contracting path "consists of the repeated application of two 3x3 convolutions (unpadded convolutions), each followed by a rectified linear unit (ReLU) and a 2x2 max pooling operation with stride 2 for downsampling." There are four such encoder blocks in the standard U-Net.</span>

---

## <span style="font-size: 16px;">Key Equations</span>

<span style="font-size: 14px;">This problem stores activations in NHWC layout, so the input $X$ has shape $(B, H, W, C_{in})$, and it stores a kernel $K$ as $(k, k, C_{in}, C_{out})$. A convolution layer in a neural network computes a cross-correlation, which slides the kernel over the padded input without flipping it, and then adds one bias value per output channel:</span>

$$
\operatorname{Conv}_K(X)_{b,i,j,o} = \sum_{u=0}^{k-1}\sum_{v=0}^{k-1}\sum_{c=1}^{C_{in}} \tilde{X}_{b,\,i+u,\,j+v,\,c}\,K_{u,v,c,o} + \beta_o
$$

<span style="font-size: 14px;">Here, $\tilde{X}$ is the input with $p$ rows or columns of zeros added on each side of the height and width axes, and $\beta$ is the bias. The encoder block applies this twice and then pools:</span>

$$
S = \operatorname{ReLU}\left(\operatorname{Conv}_{K_2}(\operatorname{ReLU}(\operatorname{Conv}_{K_1}(X)))\right), \qquad P_{b,i,j,c} = \max_{0 \le u, v \le 1} S_{b,\,2i+u,\,2j+v,\,c}
$$

<span style="font-size: 14px;">The spatial output size of a convolution is governed by the standard formula:</span>

$$
H_{out} = \left\lfloor \frac{H_{in} + 2p - k}{s} \right\rfloor + 1
$$

<span style="font-size: 14px;">where $H_{in}$ is the input height, $p$ is padding, $k$ is kernel size, and $s$ is stride. The original U-Net uses $k = 3$, $p = 0$ (unpadded, or valid, mode), and $s = 1$, which gives $H_{out} = H_{in} - 2$. This problem uses same padding, $p = \lfloor k/2 \rfloor$ with an odd $k$ and $s = 1$. Substituting $k = 2p + 1$:</span>

$$
H_{out} = \left\lfloor \frac{H_{in} + 2p - (2p + 1)}{1} \right\rfloor + 1 = H_{in}
$$

<span style="font-size: 14px;">So every same-padded convolution keeps the height, and the same formula keeps the width $W$. A 3x3 kernel uses $p = 1$ and a 1x1 kernel uses $p = 0$.</span>

<span style="font-size: 14px;">For max pooling with kernel size 2 and stride 2:</span>

$$
H_{out} = \left\lfloor \frac{H_{in}}{2} \right\rfloor
$$

<span style="font-size: 14px;">This problem only uses even $H$ and $W$, so pooling halves them exactly. Putting the full encoder block together, the shape transformation in this problem is:</span>

$$
\begin{array}{rcl}
\text{Input} & : & (B,\; H,\; W,\; C_{in}) \\
\xrightarrow{\text{Conv }K_1} & : & (B,\; H,\; W,\; C_1) \\
\xrightarrow{\text{Conv }K_2} & : & (B,\; H,\; W,\; C_2) \quad \leftarrow \text{skip connection} \\
\xrightarrow{\text{MaxPool }2{\times}2} & : & \left(B,\; \frac{H}{2},\; \frac{W}{2},\; C_2\right)
\end{array}
$$

<span style="font-size: 14px;">The channel dimension changes only at the convolutions. Max pooling preserves channels entirely, because it operates only on the spatial dimensions.</span>

---

## <span style="font-size: 16px;">Unpadded and Same-Padded Convolutions</span>

<span style="font-size: 14px;">The original U-Net uses **valid convolutions** ($p = 0$), meaning the kernel is only applied where it fully overlaps the input. No fabricated border values are introduced, so every output pixel is computed from real data. In biomedical imaging, where each output pixel is a segmentation decision, this avoids border artifacts that could corrupt cell boundary classifications.</span>

<span style="font-size: 14px;">The tradeoff is spatial shrinkage at every convolution layer. Each unpadded 3x3 convolution removes one pixel from every side, so each encoder block removes 4 rows and 4 columns at its own resolution before it pools. This compounds through the bottleneck and decoder, and a 572x572 input produces only a 388x388 output (92 pixels lost per side).</span>

<span style="font-size: 14px;">This shrinkage directly affects skip connections. With valid convolutions, encoder feature maps are spatially larger than the corresponding decoder maps, so the decoder must **center-crop** encoder features before concatenation. Modern U-Net implementations switch to same padding ($p = 1$ for a 3x3 kernel) to avoid most of this bookkeeping. The zeros added around the border are treated as real input by the kernel, so a border pixel sees fewer real neighbors than an interior pixel. For a 3x3 kernel at a corner, only 4 of the 9 kernel positions land on real pixels.</span>

<span style="font-size: 14px;">This problem follows the same-padded convention. Both convolutions pad the height and width axes by $\lfloor k/2 \rfloor$ zeros on each side, so the skip tensor has the same height and width as the input, and only max pooling halves them.</span>

---

## <span style="font-size: 16px;">The Two Outputs</span>

<span style="font-size: 14px;">Every encoder block produces two tensors, and both are essential for U-Net to function.</span>

<span style="font-size: 14px;">**The pooled tensor** is the output after max pooling. It has halved spatial dimensions and serves as the input to the next encoder block (or to the bottleneck, for the last encoder block). This tensor carries information deeper into the network, where each successive block operates at lower resolution but captures broader context.</span>

<span style="font-size: 14px;">**The pre-pool feature map** is the output after the second convolution and its ReLU, before max pooling. This tensor is saved and later used as a **skip connection** in the expanding path. It retains the full spatial resolution at that encoder level, preserving fine-grained localization information that pooling would discard.</span>

<span style="font-size: 14px;">Without skip connections, the decoder would have to reconstruct spatial detail entirely from the low-resolution bottleneck, and fine details would be lost. Skip connections give the decoder direct access to the encoder's high-resolution features. During decoding, each decoder block upsamples its input, then crops and concatenates the matching encoder skip connection along the channel axis. The paper describes this as combining "high resolution features from the contracting path" with "the upsampled output."</span>

<span style="font-size: 14px;">In practice, an implementation that returns only the pooled tensor, or that pools before saving the skip tensor, will silently break the decoder. Both outputs are required at every encoder level.</span>

---

## <span style="font-size: 16px;">Convolution Layout in PyTorch</span>

<span style="font-size: 14px;">PyTorch's two-dimensional convolution function, torch.nn.functional.conv2d, also computes the unflipped cross-correlation defined above, but it expects a channels-first input of shape $(B, C_{in}, H, W)$ and a weight of shape $(C_{out}, C_{in}, k, k)$. The NHWC input therefore has to be permuted with the dimension order (0, 3, 1, 2), and the $(k, k, C_{in}, C_{out})$ kernel with the order (3, 2, 0, 1). The padding argument of the function adds the same zeros as $\tilde{X}$, and the result is permuted back with the order (0, 2, 3, 1).</span>

<span style="font-size: 14px;">A reshape of the kernel to $(C_{out}, C_{in}, k, k)$ produces the right shape with the wrong values, because a reshape keeps the memory order of the elements and only regroups them, while a permute moves each value to its new position. A permute with the order (3, 2, 1, 0) also has the right shape when the kernel is square, but it transposes the two spatial axes. Both mistakes run without an error whenever the shapes allow it and give wrong results unless the kernel happens to be symmetric.</span>

<span style="font-size: 14px;">An equivalent route builds the patches directly. torch.nn.functional.unfold collects every $k \times k \times C_{in}$ patch of the padded channels-first input as one column, and multiplying those columns by the kernel flattened in the same (channel, row, column) order gives the convolution as one matrix product.</span>

---

## <span style="font-size: 16px;">The Channel Progression</span>

<span style="font-size: 14px;">The original U-Net follows a strict channel doubling pattern through the encoder. Starting from the input image (typically 1 channel for grayscale biomedical images), the four encoder blocks produce progressively more feature channels.</span>

* <span style="font-size: 14px;">Encoder block 1 maps $1 \to 64$ channels, turning raw pixel intensity into 64 feature maps that capture edges, gradients, and local textures.</span>
* <span style="font-size: 14px;">Encoder block 2 maps $64 \to 128$ channels and combines low-level features into corners, junctions, and texture patches.</span>
* <span style="font-size: 14px;">Encoder block 3 maps $128 \to 256$ channels and represents larger-scale structures like cell parts and tissue boundaries.</span>
* <span style="font-size: 14px;">Encoder block 4 maps $256 \to 512$ channels and captures the most abstract spatial features before the bottleneck.</span>

<span style="font-size: 14px;">After the four encoder blocks, the bottleneck operates at $512 \to 1024$ channels. The decoder then reverses the pattern, $1024 \to 512 \to 256 \to 128 \to 64$.</span>

<span style="font-size: 14px;">The doubling strategy is a deliberate tradeoff. Convolution weight count scales with $C_{in} \times C_{out} \times k^2$, so doubling both channel counts roughly quadruples the weights of a block. Reducing spatial size by $2\times$ in each dimension reduces feature map area by $4\times$, so the number of multiply-adds per block stays roughly constant from one level to the next. The first block's jump ($1 \to 64$) is where the network transitions from raw pixels to learned representations, and the subsequent doublings follow the standard VGGNet pattern.</span>

---

## <span style="font-size: 16px;">Paper Context</span>

<span style="font-size: 14px;">U-Net was introduced by Ronneberger, Fischer, and Brox in "U-Net: Convolutional Networks for Biomedical Image Segmentation" (2015). The paper addressed biomedical imaging, where training data is extremely scarce yet segmentation demands pixel-level precision. Building on the fully convolutional network (FCN) of Long et al. (2015), U-Net's key contribution was the symmetric encoder-decoder structure with skip connections at every level, dramatically improving localization accuracy.</span>

<span style="font-size: 14px;">The contracting path follows what Ronneberger et al. describe as "the typical architecture of a convolutional network." The design mirrors VGGNet's pattern of stacking 3x3 convolutions with 2x2 max pooling. Small 3x3 kernels match the VGGNet observation that stacking small kernels reaches the same receptive field as one large kernel with fewer parameters and more nonlinearities.</span>

<span style="font-size: 14px;">U-Net won the ISBI cell tracking challenge 2015 by a large margin (IOU 0.9203 on PhC-U373, 0.7756 on DIC-HeLa) with very limited training data. The paper also introduced the **overlap-tile strategy**. Because unpadded convolutions make the output smaller than the input, adjacent tiles must overlap so the output covers the full image without gaps.</span>

---

## <span style="font-size: 16px;">Numerical Example</span>

<span style="font-size: 14px;">Take one image with $H = W = 2$ and a single channel, which is the first public test of this problem:</span>

$$
X = \begin{bmatrix} 1 & -1 \\ 2 & 0.5 \end{bmatrix}
$$

<span style="font-size: 14px;">kernel1 is a 1x1 kernel of shape $(1, 1, 1, 2)$ with values $[2, -1]$ and bias1 is $[0, 0.5]$, so the first convolution maps each pixel value $x$ to the two channels $(2x,\; -x + 0.5)$. With $k = 1$, the padding is $\lfloor 1/2 \rfloor = 0$.</span>

* <span style="font-size: 14px;">The pixel $1$ gives $(2, -0.5)$, which ReLU turns into $(2, 0)$.</span>
* <span style="font-size: 14px;">The pixel $-1$ gives $(-2, 1.5)$, which ReLU turns into $(0, 1.5)$.</span>
* <span style="font-size: 14px;">The pixel $2$ gives $(4, -1.5)$, which ReLU turns into $(4, 0)$.</span>
* <span style="font-size: 14px;">The pixel $0.5$ gives $(1, 0)$, which ReLU leaves unchanged.</span>

<span style="font-size: 14px;">kernel2 has shape $(1, 1, 2, 1)$ with values $[0.5, 1]$ and bias2 is $[0.1]$, so the second convolution computes $0.5\,h_0 + 1 \cdot h_1 + 0.1$ for the two first-stage channels $h_0$ and $h_1$:</span>

$$
0.5 \cdot 2 + 0 + 0.1 = 1.1, \quad 0.5 \cdot 0 + 1.5 + 0.1 = 1.6, \quad 0.5 \cdot 4 + 0 + 0.1 = 2.1, \quad 0.5 \cdot 1 + 0 + 0.1 = 0.6
$$

<span style="font-size: 14px;">All four values are positive, so the second ReLU leaves them unchanged, and the skip tensor and the pooled tensor are:</span>

$$
S = \begin{bmatrix} 1.1 & 1.6 \\ 2.1 & 0.6 \end{bmatrix}, \qquad P = \max(1.1, 1.6, 2.1, 0.6) = 2.1
$$

<span style="font-size: 14px;">So skip has shape $(1, 2, 2, 1)$ and pooled has shape $(1, 1, 1, 1)$. Without the first ReLU, the top-left pixel would give $0.5 \cdot 2 - 0.5 + 0.1 = 0.6$ instead of $1.1$, which shows why the activation after each convolution matters.</span>

---

## <span style="font-size: 16px;">The Contracting Path in Full</span>

<span style="font-size: 14px;">In the original paper, the standard input is 572x572x1 (grayscale, single channel), and each block applies two 3x3 unpadded convolutions (minus 2 each) and then a 2x2 max pool (divide by 2). Tracing the full contracting path through all four encoder blocks gives:</span>

$$
(1,\; 572,\; 572,\; 1) \xrightarrow{\text{conv}} (1,\; 570,\; 570,\; 64) \xrightarrow{\text{conv}} (1,\; 568,\; 568,\; 64) \xrightarrow{\text{pool}} (1,\; 284,\; 284,\; 64)
$$

$$
(1,\; 284,\; 284,\; 64) \xrightarrow{\text{conv}} (1,\; 282,\; 282,\; 128) \xrightarrow{\text{conv}} (1,\; 280,\; 280,\; 128) \xrightarrow{\text{pool}} (1,\; 140,\; 140,\; 128)
$$

$$
(1,\; 140,\; 140,\; 128) \xrightarrow{\text{conv}} (1,\; 138,\; 138,\; 256) \xrightarrow{\text{conv}} (1,\; 136,\; 136,\; 256) \xrightarrow{\text{pool}} (1,\; 68,\; 68,\; 256)
$$

$$
(1,\; 68,\; 68,\; 256) \xrightarrow{\text{conv}} (1,\; 66,\; 66,\; 512) \xrightarrow{\text{conv}} (1,\; 64,\; 64,\; 512) \xrightarrow{\text{pool}} (1,\; 32,\; 32,\; 512)
$$

<span style="font-size: 14px;">The pooled output of encoder block 4, $(1, 32, 32, 512)$, becomes the input to the bottleneck. The four skip connections at sizes $(568, 568)$, $(280, 280)$, $(136, 136)$, and $(64, 64)$ are later center-cropped and concatenated with the corresponding decoder blocks. The size 572 was chosen so all spatial dimensions remain even at every pooling stage, $568 \to 284$, $280 \to 140$, $136 \to 68$, and $64 \to 32$. If the input were 570, the first pool would yield $(570-4)/2 = 283$ (odd), causing rounding problems at subsequent pooling steps.</span>

<span style="font-size: 14px;">With same padding, as in this problem, only the pooling steps change the spatial size, so four blocks need a height and width divisible by $2^4 = 16$. A 512x512 input gives skip connections at $(512, 512)$, $(256, 256)$, $(128, 128)$, and $(64, 64)$, and a bottleneck input of $(1, 32, 32, 512)$. A 572x572 input would no longer work cleanly, because the second pooling would produce $286 / 2 = 143$ and the third would face an odd size.</span>

---

## <span style="font-size: 16px;">Pitfalls</span>

* <span style="font-size: 14px;">**Forgetting the skip connection output.** The encoder block must return two tensors, the pooled tensor for the next block and the pre-pool feature map for the skip connection. An implementation that only returns the pooled output, or that pools before saving the skip tensor, will silently break the decoder, which needs the full-resolution skip tensor for the crop-and-concatenate step.</span>

* <span style="font-size: 14px;">**Forgetting the padding.** Without padding, each 3x3 convolution reduces each spatial dimension by $k - 1 = 2$, because $H_{out} = H_{in} - k + 1$. This problem pads by $\lfloor k/2 \rfloor$ on each side, so a 3x3 kernel needs a padding of 1 and the skip tensor keeps the input height and width. Getting this wrong by even 1 pixel compounds across layers and causes shape mismatches deeper in the network.</span>

* <span style="font-size: 14px;">**Permuting the kernel incorrectly.** The kernel arrives as $(k, k, C_{in}, C_{out})$, and torch.nn.functional.conv2d needs $(C_{out}, C_{in}, k, k)$. Only the permute order (3, 2, 0, 1) moves every value to the right place. A reshape, or a permute that swaps the two spatial axes, keeps a valid shape and silently computes a different convolution. Flipping the kernel turns the cross-correlation into a true mathematical convolution, which is also wrong here.</span>

* <span style="font-size: 14px;">**Missing an activation.** ReLU follows each convolution after its bias has been added. Dropping the first ReLU lets negative first-stage values leak into the second convolution, and dropping the second ReLU lets negative values reach the skip and pooled tensors.</span>

* <span style="font-size: 14px;">**Using average pooling.** U-Net downsamples with max pooling, which keeps the strongest response in every 2x2 window. Averaging the window gives the same shape with different values.</span>

* <span style="font-size: 14px;">**Assuming pooling changes channels.** Max pooling operates independently on each channel, taking the maximum value in each $2 \times 2$ spatial window. It does not change the number of channels. The channel count changes only at the convolution layers.</span>

* <span style="font-size: 14px;">**Odd spatial dimensions before pooling.** If the spatial dimension before a 2x2 max pool is odd (for example 283), floor division applies, $\lfloor 283/2 \rfloor = 141$, discarding one row or column. This asymmetric loss compounds through subsequent blocks. The original U-Net avoids this by choosing input size 572, and this problem only uses even $H$ and $W$.</span>

* <span style="font-size: 14px;">**Confusing valid padding with same padding.** The original U-Net uses valid padding ($p = 0$), where each 3x3 convolution shrinks spatial dimensions by 2. Modern reimplementations, and this problem, use same padding. Mixing the two conventions, with valid padding in the encoder but same-padding assumptions in the decoder, produces shape mismatches that crash at concatenation.</span>

* <span style="font-size: 14px;">**Mixing up the channel counts.** The first kernel maps $C_{in} \to C_1$ and the second maps $C_1 \to C_2$, so each bias has the length of its own kernel's output channels. The skip and pooled tensors both have $C_2$ channels.</span>

* <span style="font-size: 14px;">**Forgetting that skip and decoder sizes can differ.** In the original paper, unpadded convolutions in the bottleneck and decoder make the encoder's skip connection spatially larger than the decoder feature map it is concatenated with. For example, encoder block 4 saves a skip of $(64, 64)$, but the matching decoder map is $(56, 56)$. The skip must be center-cropped before concatenation, and forgetting this crop produces misaligned features.</span>

---
