# <span style="font-size: 20px;">Decoder Block</span>

<span style="font-size: 14px;">The decoder block is the fundamental building block of U-Net's expanding path. It reverses the encoder's spatial compression by upsampling feature maps, fusing them with high-resolution skip connections from the contracting path, and refining the result through two convolutions. Each decoder block recovers spatial detail that the encoder discarded, enabling the network to produce precise, pixel-level segmentation masks.</span>

---

## <span style="font-size: 16px;">What It Is</span>

<span style="font-size: 14px;">The expanding path of U-Net is the mirror image of the contracting path. Where the encoder compresses spatial dimensions and increases channel depth, the decoder does the opposite. It expands spatial dimensions and decreases channel depth. The decoder block is the repeating unit that accomplishes this expansion.</span>

<span style="font-size: 14px;">In this problem, each decoder block performs three operations in sequence:</span>

* <span style="font-size: 14px;">**Upsample and project.** Every spatial value is repeated twice along height and twice along width (nearest neighbor upsampling), which doubles the spatial size. A per-pixel channel projection with $W_{\mathrm{up}}$ and $b_{\mathrm{up}}$ followed by ReLU then sets the number of decoder channels.</span>
* <span style="font-size: 14px;">**Crop and concatenate.** The encoder skip tensor is center-cropped to the upsampled height and width, then concatenated along the channel axis with the skip channels first and the decoder channels second.</span>
* <span style="font-size: 14px;">**Two same-padded convolutions.** Each convolution uses zero padding of $\lfloor k/2 \rfloor$ on every border, stride 1 and a bias, so height and width do not change. Each is followed by ReLU.</span>

<span style="font-size: 14px;">The original paper follows the same three steps with two differences. Its up-convolution is a learned 2x2 convolution applied after upsampling, where this problem uses a 1x1 projection, and its convolutions are unpadded, so every convolution shrinks the feature map. The sections on the paper below show those shapes.</span>

<span style="font-size: 14px;">The decoder block is how U-Net combines deep, semantically rich features from the bottleneck with fine-grained spatial detail from the encoder. Without it, the network would have semantic understanding but no spatial precision.</span>

---

## <span style="font-size: 16px;">Key Equations</span>

<span style="font-size: 14px;">Let the decoder input $X$ have shape $(B, H, W, C)$ and the encoder skip tensor $S$ have shape $(B, H_s, W_s, C_s)$ with $H_s \ge 2H$ and $W_s \ge 2W$. All tensors use the NHWC layout, so the channel axis is last.</span>

<span style="font-size: 14px;">**Step 1, upsampling.** Each value is copied into a 2 by 2 block.</span>

$$
\operatorname{Upsample}(X)_{b,i,j,c} = X_{b,\lfloor i/2 \rfloor,\lfloor j/2 \rfloor,c}, \qquad (B, H, W, C) \to (B, 2H, 2W, C)
$$

<span style="font-size: 14px;">**Step 2, projection.** With $W_{\mathrm{up}}$ of shape $(C, C_{\mathrm{up}})$ and $b_{\mathrm{up}}$ of shape $(C_{\mathrm{up}},)$, every pixel's channel vector is multiplied by the same matrix.</span>

$$
U = \operatorname{ReLU}(\operatorname{Upsample}(X)W_{\mathrm{up}} + b_{\mathrm{up}}), \qquad (B, 2H, 2W, C) \to (B, 2H, 2W, C_{\mathrm{up}})
$$

<span style="font-size: 14px;">Because the projection acts on each pixel separately, projecting before or after the repetition gives the same $U$.</span>

<span style="font-size: 14px;">**Step 3, center crop.** The crop starts at the offsets</span>

$$
r_0 = \left\lfloor \frac{H_s - 2H}{2} \right\rfloor, \qquad c_0 = \left\lfloor \frac{W_s - 2W}{2} \right\rfloor
$$

<span style="font-size: 14px;">and keeps rows $r_0$ to $r_0 + 2H - 1$ and columns $c_0$ to $c_0 + 2W - 1$. When a difference is odd, the extra row or column is dropped from the bottom or right.</span>

<span style="font-size: 14px;">**Step 4, concatenation.** The cropped skip tensor comes first.</span>

$$
M = \operatorname{Concat}(\operatorname{CenterCrop}(S), U), \qquad (B, 2H, 2W, C_s + C_{\mathrm{up}})
$$

<span style="font-size: 14px;">**Step 5, two convolutions.** A kernel $K$ has shape $(k, k, C_{\mathrm{in}}, C_{\mathrm{out}})$ with an odd $k$, and a bias $c$ has shape $(C_{\mathrm{out}},)$. With $Z^{\mathrm{pad}}$ the input padded by $\lfloor k/2 \rfloor$ zeros on every border, one convolution followed by ReLU is</span>

$$
\operatorname{ConvReLU}_{K,c}(Z)_{b,i,j,o} = \operatorname{ReLU}\left(c_o + \sum_{p=0}^{k-1}\sum_{q=0}^{k-1}\sum_{m} Z^{\mathrm{pad}}_{b,i+p,j+q,m} K_{p,q,m,o}\right)
$$

<span style="font-size: 14px;">This is a cross-correlation, so the kernel is not flipped. The decoder output is</span>

$$
Y = \operatorname{ConvReLU}_{K_2,c_2}(\operatorname{ConvReLU}_{K_1,c_1}(M)), \qquad (B, 2H, 2W, C_{\mathrm{out}})
$$

<span style="font-size: 14px;">With padding $\lfloor k/2 \rfloor$ and stride 1, the output height is $H_{\mathrm{out}} = H_{\mathrm{in}} + 2\lfloor k/2 \rfloor - k + 1 = H_{\mathrm{in}}$ for odd $k$. The paper's unpadded convolutions use $H_{\mathrm{out}} = H_{\mathrm{in}} - k + 1$ instead, which is $H_{\mathrm{in}} - 2$ for $k = 3$.</span>

---

## <span style="font-size: 16px;">The Three Operations</span>

### <span style="font-size: 14px;">Operation 1: Upsampling and Projection</span>

<span style="font-size: 14px;">Nearest neighbor upsampling copies each value of $X$ into a 2 by 2 block of the output, so a map of size $H \times W$ becomes $2H \times 2W$ and every channel keeps its values. The upsampled map has no new information yet, and the projection that follows is the learned part. It multiplies every pixel's channel vector by $W_{\mathrm{up}}$, adds $b_{\mathrm{up}}$ and applies ReLU, which maps $C$ channels to $C_{\mathrm{up}}$ channels.</span>

<span style="font-size: 14px;">The paper describes this step as an upsampling of the feature map followed by a 2x2 convolution, the "up-convolution", which halves the number of channels. A transposed convolution with kernel size 2 and stride 2 gives the same output size:</span>

$$
H_{out} = (H_{in} - 1) \times s + k = (H_{in} - 1) \times 2 + 2 = 2H_{in}
$$

<span style="font-size: 14px;">This problem keeps the doubling and the channel change and replaces the 2x2 kernel with a 1x1 projection, so each output pixel depends only on the single input pixel it was copied from.</span>

<span style="font-size: 14px;">Bilinear interpolation is a different upsampling rule. It blends neighboring values, so a row $[1, -2]$ becomes $[1, 0.25, -1.25, -2]$ under bilinear interpolation with scale factor 2, while repetition gives $[1, 1, -2, -2]$. Only repetition matches this problem.</span>

### <span style="font-size: 14px;">Operation 2: Crop and Concatenate</span>

<span style="font-size: 14px;">After upsampling, the decoder feature map must be merged with the corresponding encoder feature map. The encoder map carries spatial detail (edges, textures, fine boundaries) that was lost during max pooling. The decoder map carries semantic context built up through the bottleneck.</span>

<span style="font-size: 14px;">In the paper, the encoder feature map is always spatially larger than the upsampled decoder map because unpadded convolutions shrink spatial dimensions at every stage. In this problem the convolutions are padded, but the skip tensor may still be larger than $2H \times 2W$, and the crop handles that case.</span>

<span style="font-size: 14px;">The crop is centered: it starts at $r_0 = \lfloor (H_s - 2H)/2 \rfloor$ and $c_0 = \lfloor (W_s - 2W)/2 \rfloor$, so equal numbers of pixels are removed from opposite borders when the difference is even. When the difference is odd, one more row is removed from the bottom than from the top, or one more column from the right than from the left. A crop that starts at row 0 and column 0 keeps the wrong region whenever the skip tensor is larger than the upsampled map.</span>

<span style="font-size: 14px;">After cropping, the two maps have identical spatial dimensions and are concatenated along the channel axis. The skip channels come first and the decoder channels second, and the first convolution kernel's input channels follow that order. Concatenation keeps both feature sets as separate channel groups and lets the subsequent convolutions learn how to combine them.</span>

### <span style="font-size: 14px;">Operation 3: Two Same-Padded Convolutions</span>

<span style="font-size: 14px;">The concatenated feature map passes through two consecutive convolutions, each with its own bias and each followed by ReLU. These convolutions serve two purposes:</span>

* <span style="font-size: 14px;">**Feature integration.** They learn to combine the encoder's spatial detail with the decoder's semantic context from the concatenated channels.</span>
* <span style="font-size: 14px;">**Channel reduction.** They map from $C_s + C_{\mathrm{up}}$ input channels to the channel count the next decoder block expects.</span>

<span style="font-size: 14px;">Each kernel is stored as $(k, k, C_{\mathrm{in}}, C_{\mathrm{out}})$, matching the NHWC layout of the activations. The convolution pads height and width with $\lfloor k/2 \rfloor$ zeros, slides the kernel with stride 1 and computes a cross-correlation, so the output keeps the height and width of its input. PyTorch's built-in two-dimensional convolution also computes a cross-correlation, but it expects channels-first activations of shape $(B, C, H, W)$ and weights of shape $(C_{\mathrm{out}}, C_{\mathrm{in}}, k, k)$, so both the activations and the kernel have to be rearranged before it can be used.</span>

---

## <span style="font-size: 16px;">The Skip Connection Integration</span>

<span style="font-size: 14px;">The skip connection is U-Net's defining architectural innovation. Without it, the decoder would reconstruct spatial detail from the bottleneck alone, producing blurry segmentation boundaries. With skip connections, the decoder has direct access to the encoder's high-resolution feature maps at every scale.</span>

<span style="font-size: 14px;">At each encoder level, the feature map after the two convolutions (but before max pooling) is saved. This pre-pooling map preserves fine spatial detail that max pooling would destroy. When the decoder reaches the corresponding level, this saved map is retrieved and merged by cropping and concatenation.</span>

<span style="font-size: 14px;">The paper describes this step as a concatenation with the correspondingly cropped feature map from the contracting path. The word "correspondingly" means each decoder level is matched with its mirror encoder level. Level 1 of the decoder receives the skip from encoder level 4, level 2 from level 3, and so on, symmetric across the bottleneck.</span>

<span style="font-size: 14px;">U-Net uses concatenation rather than element-wise addition (as in ResNet). Concatenation preserves both feature sets as separate channel groups. Addition forces features into the same representational space immediately. Concatenation gives the subsequent convolutions more raw material, at the cost of temporarily doubling the channel count.</span>

---

## <span style="font-size: 16px;">Paper Context</span>

<span style="font-size: 14px;">U-Net was introduced by Ronneberger, Fischer, and Brox (2015) for biomedical image segmentation. The core insight was that medical segmentation requires both semantic understanding (what is this tissue?) and precise spatial localization (where exactly is the boundary?). The encoder-decoder structure with skip connections delivers both.</span>

<span style="font-size: 14px;">The expanding path mirrors the contracting path. Four encoder blocks with two 3x3 convolutions and max pooling are matched by four decoder blocks with an up-convolution, a crop and concatenation, and two 3x3 convolutions. The channel progression reverses:</span>

* <span style="font-size: 14px;">The contracting path goes 1 -> 64 -> 128 -> 256 -> 512 -> 1024 at the bottleneck.</span>
* <span style="font-size: 14px;">The expanding path goes 1024 -> 512 -> 256 -> 128 -> 64.</span>

<span style="font-size: 14px;">Each decoder block's up-convolution halves the channels, the skip connection doubles them through concatenation, and the two convolutions restore them to the target count. The symmetry is precise, because the channels at each decoder level match the corresponding encoder level.</span>

<span style="font-size: 14px;">U-Net achieved state-of-the-art results on the ISBI cell tracking challenge with only 30 annotated training images. The skip connections were critical to this data efficiency, because by reusing encoder features directly, the decoder avoided relearning spatial patterns from scratch.</span>

---

## <span style="font-size: 16px;">Numerical Example</span>

<span style="font-size: 14px;">Take the first example of this problem, with $B = 1$. The decoder input is a single pixel $X = [[[[1]]]]$ with one channel, the skip tensor $S$ has shape $(1, 2, 2, 1)$ with rows $[0.5, 1]$ and $[-0.5, 2]$, $W_{\mathrm{up}} = [[2]]$ and $b_{\mathrm{up}} = [0]$.</span>

<span style="font-size: 14px;">Upsampling copies the single value into a 2 by 2 block of ones, and the projection gives $\operatorname{ReLU}(2 \times 1 + 0) = 2$ at every pixel, so $U$ has shape $(1, 2, 2, 1)$ and holds the value 2 everywhere.</span>

<span style="font-size: 14px;">The skip tensor already has the upsampled size, so both crop offsets are $\lfloor (2 - 2)/2 \rfloor = 0$ and the crop keeps all of $S$. Concatenation puts the skip channel first, so the merged tensor $M$ has shape $(1, 2, 2, 2)$ with pixel vectors $[0.5, 2]$, $[1, 2]$, $[-0.5, 2]$ and $[2, 2]$ in row-major order.</span>

<span style="font-size: 14px;">The first kernel is 1x1 with weights $0.5$ for the skip channel and $1$ for the decoder channel, and its bias is $0.1$. The top-left pixel becomes $\operatorname{ReLU}(0.5 \times 0.5 + 1 \times 2 + 0.1) = 2.35$, and the other three become $2.6$, $1.85$ and $3.1$.</span>

<span style="font-size: 14px;">The second kernel is a single weight $1$ with bias $-0.2$, so each value drops by $0.2$ and stays positive through ReLU:</span>

$$
Y = \begin{bmatrix} 2.15 & 2.4 \\ 1.65 & 2.9 \end{bmatrix}
$$

<span style="font-size: 14px;">The output has shape $(1, 2, 2, 1)$, the same height and width as the upsampled map.</span>

<span style="font-size: 14px;">The third example uses a 3x3 first kernel, which shows how padding and the kernel layout work. There $X = [[[[1, 0], [-2, 1]]]]$ has shape $(1, 1, 2, 2)$, $W_{\mathrm{up}} = [[1], [0.5]]$ and $b_{\mathrm{up}} = [0.5]$. The two decoder pixels project to $1 + 0 + 0.5 = 1.5$ and $-2 + 0.5 + 0.5 = -1$, and ReLU turns the second into 0, so each row of $U$ is $[1.5, 1.5, 0, 0]$. The skip tensor has shape $(1, 4, 5, 1)$, so the offsets are $r_0 = \lfloor (4 - 2)/2 \rfloor = 1$ and $c_0 = \lfloor (5 - 4)/2 \rfloor = 0$. The crop keeps rows 1 and 2 and columns 0 to 3, which are $[1, 2, -1, 0]$ and $[0, 1, 1, -2]$, and the odd column difference drops the last column.</span>

<span style="font-size: 14px;">For output row 0 and column 1, the 3x3 window covers rows $-1$ to $1$ and columns $0$ to $2$ of $M$. Row $-1$ is zero padding. In row 0 the merged pixel vectors are $[1, 1.5]$, $[2, 1.5]$ and $[-1, 0]$, and the middle row of the kernel has skip weights $[0, 1, 0.5]$ and decoder weights $[1, 0, 0]$, which contribute $1.5 + 2 - 0.5 = 3$. In row 1 the vectors are $[0, 1.5]$, $[1, 1.5]$ and $[1, 0]$, and the bottom row of the kernel has skip weights $[0, -1, 0]$ and decoder weights $[0, 0, 1]$, which contribute $-1$. Adding the bias $0.5$ gives</span>

$$
\operatorname{ReLU}(3 - 1 + 0.5) = 2.5
$$

<span style="font-size: 14px;">The second kernel is 1x1 with weights $[1, -1]$ and bias $[0, 1]$, so this pixel's output is $[\operatorname{ReLU}(2.5), \operatorname{ReLU}(1 - 2.5)] = [2.5, 0]$.</span>

---

## <span style="font-size: 16px;">The Expanding Path in Full</span>

<span style="font-size: 14px;">All four decoder blocks of the original paper traced end to end. The paper uses a 2x2 up-convolution and unpadded 3x3 convolutions, so these shapes differ from this problem's padded version. Spatial values follow the original paper's $572 \times 572$ input, starting from the bottleneck output $(1, 28, 28, 1024)$.</span>

<span style="font-size: 14px;">Decoder block 1 receives the encoder skip $(1, 64, 64, 512)$:</span>

* <span style="font-size: 14px;">The up-convolution maps $(1, 28, 28, 1024) \to (1, 56, 56, 512)$.</span>
* <span style="font-size: 14px;">The crop removes $(64 - 56)/2 = 4$ pixels per side, mapping $(1, 64, 64, 512) \to (1, 56, 56, 512)$.</span>
* <span style="font-size: 14px;">The concatenation gives $(1, 56, 56, 1024)$.</span>
* <span style="font-size: 14px;">The first convolution maps $(1, 56, 56, 1024) \to (1, 54, 54, 512)$.</span>
* <span style="font-size: 14px;">The second convolution maps $(1, 54, 54, 512) \to (1, 52, 52, 512)$.</span>

<span style="font-size: 14px;">Decoder block 2 receives the encoder skip $(1, 136, 136, 256)$:</span>

* <span style="font-size: 14px;">The up-convolution maps $(1, 52, 52, 512) \to (1, 104, 104, 256)$.</span>
* <span style="font-size: 14px;">The crop maps $(1, 136, 136, 256) \to (1, 104, 104, 256)$.</span>
* <span style="font-size: 14px;">The concatenation gives $(1, 104, 104, 512)$.</span>
* <span style="font-size: 14px;">The first convolution maps $(1, 104, 104, 512) \to (1, 102, 102, 256)$.</span>
* <span style="font-size: 14px;">The second convolution maps $(1, 102, 102, 256) \to (1, 100, 100, 256)$.</span>

<span style="font-size: 14px;">Decoder block 3 receives the encoder skip $(1, 280, 280, 128)$:</span>

* <span style="font-size: 14px;">The up-convolution maps $(1, 100, 100, 256) \to (1, 200, 200, 128)$.</span>
* <span style="font-size: 14px;">The crop maps $(1, 280, 280, 128) \to (1, 200, 200, 128)$.</span>
* <span style="font-size: 14px;">The concatenation gives $(1, 200, 200, 256)$.</span>
* <span style="font-size: 14px;">The first convolution maps $(1, 200, 200, 256) \to (1, 198, 198, 128)$.</span>
* <span style="font-size: 14px;">The second convolution maps $(1, 198, 198, 128) \to (1, 196, 196, 128)$.</span>

<span style="font-size: 14px;">Decoder block 4 receives the encoder skip $(1, 568, 568, 64)$:</span>

* <span style="font-size: 14px;">The up-convolution maps $(1, 196, 196, 128) \to (1, 392, 392, 64)$.</span>
* <span style="font-size: 14px;">The crop maps $(1, 568, 568, 64) \to (1, 392, 392, 64)$.</span>
* <span style="font-size: 14px;">The concatenation gives $(1, 392, 392, 128)$.</span>
* <span style="font-size: 14px;">The first convolution maps $(1, 392, 392, 128) \to (1, 390, 390, 64)$.</span>
* <span style="font-size: 14px;">The second convolution maps $(1, 390, 390, 64) \to (1, 388, 388, 64)$.</span>

<span style="font-size: 14px;">The final output $(1, 388, 388, 64)$ feeds into a $1 \times 1$ convolution that maps 64 channels to the number of segmentation classes. The output is $388 \times 388$, smaller than the $572 \times 572$ input, because of the unpadded convolutions throughout the network. With the same-padded convolutions of this problem, each decoder block exactly doubles the height and width of its input.</span>

---

## <span style="font-size: 16px;">Pitfalls</span>

<span style="font-size: 14px;">**1. Upsampling with the wrong rule.** This problem repeats each value into a 2 by 2 block. Bilinear interpolation, or a transposed convolution with a different kernel or stride, gives different values or a different output size, and those errors cascade through the rest of the block.</span>

<span style="font-size: 14px;">**2. Forgetting the ReLU after the projection.** The projected tensor is $\operatorname{ReLU}(\operatorname{Upsample}(X)W_{\mathrm{up}} + b_{\mathrm{up}})$. Leaving out the ReLU lets negative decoder features into the concatenation, and the convolutions then produce different outputs.</span>

<span style="font-size: 14px;">**3. Cropping from the wrong place.** The crop applies to the skip tensor (not the decoder map) and must be centered. Starting at row 0 and column 0 keeps the wrong region, and rounding an odd difference up instead of down shifts the crop by one row or column.</span>

<span style="font-size: 14px;">**4. Concatenating in the wrong order or along the wrong axis.** Concatenation happens along the last axis with the skip channels first. If both maps are $(1, 56, 56, 512)$, the result is $(1, 56, 56, 1024)$. Concatenating along height would give $(1, 112, 56, 512)$, and putting the decoder channels first pairs every kernel weight with the wrong channel.</span>

<span style="font-size: 14px;">**5. Mixing up the kernel layout.** The kernels are stored as $(k, k, C_{\mathrm{in}}, C_{\mathrm{out}})$, while PyTorch's convolution expects $(C_{\mathrm{out}}, C_{\mathrm{in}}, k, k)$. Moving the axes in the wrong order either fails on the shapes or swaps the two spatial axes of the kernel, which transposes every 3x3 window. The activations must also move to channels-first before the convolution and back to NHWC after it.</span>

<span style="font-size: 14px;">**6. Forgetting the padding.** Without zero padding of $\lfloor k/2 \rfloor$, each convolution with $k = 3$ shrinks the height and width by 2, which is the paper's unpadded behavior and not this problem's.</span>

<span style="font-size: 14px;">**7. Applying operations in the wrong order.** The sequence must be upsampling and projection, then cropping and concatenation, then the two convolutions. Applying the convolutions before the skip connection or concatenating before upsampling produces an entirely different block.</span>

---
