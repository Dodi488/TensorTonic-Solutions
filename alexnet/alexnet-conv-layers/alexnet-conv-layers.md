# <span style="font-size: 20px;">AlexNet Convolution Layers</span>

<span style="font-size: 14px;">A **convolutional layer** applies learnable filters to an input tensor, producing feature maps that detect local spatial patterns (edges, textures, shapes). Krizhevsky et al. (2012) used five convolutional layers as the backbone of AlexNet, the model that won ImageNet LSVRC-2012 and reignited modern deep learning.</span>

---

## <span style="font-size: 16px;">What a Convolution Layer Does</span>

<span style="font-size: 14px;">A convolutional layer slides a small filter (**kernel**) across an input tensor. At every position, the filter computes a dot product with the input patch it covers, producing a single scalar. Repeating this across all valid positions generates a 2D **feature map** (or **activation map**).</span>

* <span style="font-size: 14px;">**Multiple filters.** Each filter detects one type of pattern. With $F$ filters, the output has $F$ channels.</span>
* <span style="font-size: 14px;">**Multi-channel input.** Each filter spans all input channels. A filter applied to $C_{in}$ input channels has shape $k \times k \times C_{in}$, so one output value sums over the window and over every input channel.</span>
* <span style="font-size: 14px;">**Parameters.** The layer has $F$ filters plus $F$ bias terms (one per filter). The bias of a filter is added to every value of its feature map.</span>

---

## <span style="font-size: 16px;">The Computation in This Problem</span>

<span style="font-size: 14px;">This problem stores every image batch in NHWC layout, so the input image has shape $(B, H, W, C_{in})$ with the channels last. The kernel $K$ has shape $(K_h, K_w, C_{in}, C_{out})$, indexed by kernel row, kernel column, input channel and output channel, and the bias $b$ has shape $(C_{out},)$. The number of filters $F$ from the previous section is $C_{out}$. Before the kernel slides, $p$ rows of zeros are added above and below the image and $p$ columns of zeros are added on its left and right. Call the padded tensor $\tilde{x}$. The output at batch item $n$, output location $(i, j)$ and output channel $o$ is</span>

$$
\texttt{out}[n, i, j, o] = b[o] + \sum_{u=0}^{K_h-1} \sum_{v=0}^{K_w-1} \sum_{c=0}^{C_{in}-1} \tilde{x}[n, \, i s + u, \, j s + v, \, c] \, K[u, v, c, o]
$$

<span style="font-size: 14px;">The window for output location $(i, j)$ starts at row $i s$ and column $j s$ of the padded tensor, so the stride $s$ multiplies the output index. The kernel is used as stored, without flipping it, which makes this a cross-correlation. Deep learning libraries call it a convolution, and PyTorch's convolution computes exactly this sum. The kernel height $K_h$ and the kernel width $K_w$ can differ.</span>

<span style="font-size: 14px;">In AlexNet every convolution is followed by ReLU. The function in this problem returns the sum itself, before any activation, so negative values stay negative.</span>

---

## <span style="font-size: 16px;">The Output Dimension Formula</span>

<span style="font-size: 14px;">For each spatial axis, the output size is</span>

$$
H_{out} = \lfloor \frac{H_{in} + 2p - k}{s} \rfloor + 1
$$

* <span style="font-size: 14px;">$H_{in}$ is the input spatial dimension.</span>
* <span style="font-size: 14px;">$k$ is the kernel size along that axis, which is $K_h$ for the height and $K_w$ for the width when the kernel is not square.</span>
* <span style="font-size: 14px;">$s$ is the stride (pixels the kernel moves between applications).</span>
* <span style="font-size: 14px;">$p$ is the padding (zero-pixels added to each side before convolution).</span>

<span style="font-size: 14px;">After padding, the effective input size is $H_{in} + 2p$. The kernel's furthest valid start position is $H_{in} + 2p - k$. Dividing by the stride gives the number of steps, and adding 1 accounts for the initial position. The floor discards any leftover pixels that don't fit a complete kernel window, so a last window that would reach past the padded input is dropped.</span>

<span style="font-size: 14px;">The full output tensor has shape</span>

$$
(B, H_{out}, W_{out}, F)
$$

<span style="font-size: 14px;">where $B$ is the batch size. The width formula is identical with $W_{in}$ substituted for $H_{in}$.</span>

---

## <span style="font-size: 16px;">The PyTorch Layout</span>

<span style="font-size: 14px;">PyTorch's two-dimensional convolution expects the channels first. Its input has shape $(B, C_{in}, H, W)$ and its weight has shape $(C_{out}, C_{in}, K_h, K_w)$, while this problem stores the image as $(B, H, W, C_{in})$ and the kernel as $(K_h, K_w, C_{in}, C_{out})$. The image is moved to channels first with permute(0, 3, 1, 2). The kernel needs permute(3, 2, 0, 1), which puts output channels first, input channels second, and keeps the kernel rows before the kernel columns. The result comes back as $(B, C_{out}, H_{out}, W_{out})$ and is moved to channels last with permute(0, 2, 3, 1).</span>

<span style="font-size: 14px;">The kernel permute is the easy place to slip. Writing permute(3, 2, 1, 0) swaps the kernel rows with the kernel columns, so a square kernel is silently transposed and a rectangular kernel gives the wrong output size. A reshape to $(C_{out}, C_{in}, K_h, K_w)$ has the right shape and scrambles the weights completely.</span>

<span style="font-size: 14px;">PyTorch's convolution takes the bias, the stride and the padding as arguments. It applies the stride and the padding to both height and width, pads with zeros on both sides, and drops a last window that does not fit, which is the floor in the output size formula.</span>

---

## <span style="font-size: 16px;">What Each Parameter Controls</span>

### <span style="font-size: 14px;">Kernel Size</span>

<span style="font-size: 14px;">Kernel size $k$ defines the local neighborhood each filter sees. Larger kernels have a larger **receptive field** but more parameters ($k^2 \times C_{in}$ per filter). AlexNet uses $11 \times 11$ in Conv1 (to capture large-scale edges and color gradients from raw pixels) and progressively smaller kernels ($5 \times 5$, then $3 \times 3$) in deeper layers where each position already represents a large image region.</span>

### <span style="font-size: 14px;">Stride</span>

<span style="font-size: 14px;">Stride $s$ controls how far the kernel moves between applications. Stride 1 produces maximum output size; stride 4 reduces output size by roughly 4x per spatial dimension. Unlike pooling, strided convolution downsamples while learning features. AlexNet's stride 4 in Conv1 aggressively reduces $224 \times 224$ to $55 \times 55$ in one layer, a pragmatic choice for the GPUs available in 2012.</span>

### <span style="font-size: 14px;">Padding</span>

<span style="font-size: 14px;">Padding adds zero-rows and zero-columns around the input border. Without it, each layer shrinks spatial dimensions by $k - 1$ pixels (at stride 1).</span>

* <span style="font-size: 14px;">**Valid padding** uses $p = 0$, so nothing is added and the output is smaller than the input.</span>
* <span style="font-size: 14px;">**Same padding** chooses $p$ so that the output size equals $\lceil H_{in} / s \rceil$, which preserves the dimensions at stride 1.</span>

<span style="font-size: 14px;">AlexNet uses specific per-layer values, which are padding 2 for Conv1 and Conv2 and padding 1 for Conv3-5.</span>

### <span style="font-size: 14px;">Number of Filters</span>

<span style="font-size: 14px;">The number of filters $F$ determines feature diversity. More filters give more capacity and more parameters. AlexNet uses 96 -> 256 -> 384 -> 384 -> 256 filters across Conv1-5. This pattern of increasing channels while decreasing spatial size is a hallmark of CNN architectures, because the network compensates for the falling resolution with more feature channels.</span>

---

## <span style="font-size: 16px;">AlexNet's Five Convolutional Layers</span>

<span style="font-size: 14px;">AlexNet has five convolutional layers followed by three fully connected layers. The complete convolutional stack is listed below.</span>

* <span style="font-size: 14px;">**Conv1** has 96 filters with an $11 \times 11$ kernel, stride 4 and padding 2. It maps an input of $(224, 224, 3)$ to an output of $(55, 55, 96)$. ReLU, LRN and max pooling ($3 \times 3$, stride 2) follow and give $(27, 27, 96)$.</span>
* <span style="font-size: 14px;">**Conv2** has 256 filters with a $5 \times 5$ kernel, stride 1 and padding 2. It maps an input of $(27, 27, 96)$ to an output of $(27, 27, 256)$. ReLU, LRN and max pooling ($3 \times 3$, stride 2) follow and give $(13, 13, 256)$.</span>
* <span style="font-size: 14px;">**Conv3** has 384 filters with a $3 \times 3$ kernel, stride 1 and padding 1. It maps an input of $(13, 13, 256)$ to an output of $(13, 13, 384)$, followed by ReLU only (no LRN, no pooling).</span>
* <span style="font-size: 14px;">**Conv4** has 384 filters with a $3 \times 3$ kernel, stride 1 and padding 1. It maps an input of $(13, 13, 384)$ to an output of $(13, 13, 384)$, followed by ReLU only.</span>
* <span style="font-size: 14px;">**Conv5** has 256 filters with a $3 \times 3$ kernel, stride 1 and padding 1. It maps an input of $(13, 13, 384)$ to an output of $(13, 13, 256)$. ReLU and max pooling ($3 \times 3$, stride 2) follow and give $(6, 6, 256)$.</span>

<span style="font-size: 14px;">After Conv5 pooling, the output is flattened to $6 \times 6 \times 256 = 9{,}216$ elements feeding the fully connected layers. The conv layers contain most of the computation but a minority of the parameters, and the FC layers contain the majority of parameters.</span>

---

## <span style="font-size: 16px;">The Paper's Design Decisions</span>

### <span style="font-size: 14px;">Why $11 \times 11$ Kernels in the First Layer</span>

<span style="font-size: 14px;">Conv1 operates on raw RGB pixels. An $11 \times 11$ kernel covers 121 pixels per channel, which is large enough to detect oriented edges, color blobs, and texture gradients. Smaller kernels would have too narrow a view at this stage. Combined with stride 4, adjacent output positions have overlapping receptive fields ($11 - 4 = 7$ pixel overlap), downsampling from $224 \times 224$ to $55 \times 55$ in one layer.</span>

### <span style="font-size: 14px;">Why Smaller Kernels in Deeper Layers</span>

<span style="font-size: 14px;">By Conv3-5, each spatial position's **effective receptive field** already covers a large image region (each pixel summarizes many original pixels from prior layers). A $3 \times 3$ kernel at this depth is sufficient to combine high-level features.</span>

### <span style="font-size: 14px;">GPU Memory Constraints in 2012</span>

<span style="font-size: 14px;">AlexNet was split across two GTX 580 GPUs (3 GB each). Each GPU handled half the filters in most layers. Conv3 is an exception because it receives all 256 channels from both GPUs, while Conv4 and Conv5 connect only within the same GPU. This hardware-specific optimization influenced the filter counts (96, 256, 384, 384, 256) but is no longer relevant with modern GPUs.</span>

### <span style="font-size: 14px;">The Role of LRN and Pooling Between Layers</span>

<span style="font-size: 14px;">**Local Response Normalization (LRN)** after Conv1 and Conv2 normalizes neuron responses by dividing by summed squared responses of neighbors across adjacent feature maps. The paper reports LRN reduces top-1 error by 1.4% and top-5 by 1.2%. Later architectures (VGGNet, ResNet) found LRN unnecessary and replaced it with Batch Normalization.</span>

<span style="font-size: 14px;">**Max pooling** ($3 \times 3$, stride 2) after Conv1, Conv2, and Conv5 uses **overlapping pooling** (pool 3, stride 2). Krizhevsky et al. report this reduces top-1 error by 0.4% and top-5 by 0.3% vs. non-overlapping pooling.</span>

---

## <span style="font-size: 16px;">Parameter Count</span>

<span style="font-size: 14px;">The number of parameters in one convolutional layer is</span>

$$
\text{params} = F \times (k^2 \times C_{in} + 1)
$$

<span style="font-size: 14px;">The $+1$ accounts for one bias per filter. The AlexNet layers give the counts below, with every filter connected to all input channels of its layer, which ignores the two-GPU split.</span>

* <span style="font-size: 14px;">**Conv1** has $96 \times (11^2 \times 3 + 1) = 96 \times 364 = 34{,}944$ parameters.</span>
* <span style="font-size: 14px;">**Conv2** has $256 \times (5^2 \times 96 + 1) = 256 \times 2{,}401 = 614{,}656$ parameters.</span>
* <span style="font-size: 14px;">**Conv3** has $384 \times (3^2 \times 256 + 1) = 384 \times 2{,}305 = 885{,}120$ parameters.</span>
* <span style="font-size: 14px;">**Conv4** has $384 \times (3^2 \times 384 + 1) = 384 \times 3{,}457 = 1{,}327{,}488$ parameters.</span>
* <span style="font-size: 14px;">**Conv5** has $256 \times (3^2 \times 384 + 1) = 256 \times 3{,}457 = 884{,}992$ parameters.</span>

<span style="font-size: 14px;">Together the conv layers hold about $3.7$ million parameters. By comparison, the first FC layer alone has $9{,}216 \times 4{,}096 = 37{,}748{,}736$ parameters (roughly 10x all conv layers combined). This illustrates that conv layers are parameter-efficient due to weight sharing across spatial positions.</span>

---

## <span style="font-size: 16px;">Computational Cost (FLOPs)</span>

<span style="font-size: 14px;">The number of floating point operations (FLOPs) in one convolutional layer is approximately</span>

$$
\text{FLOPs} \approx 2 \times H_{out} \times W_{out} \times F \times k^2 \times C_{in}
$$

<span style="font-size: 14px;">The factor of 2 accounts for multiply-accumulate operations. Conv1 gives</span>

$$
\text{FLOPs}_{\text{Conv1}} \approx 2 \times 55 \times 55 \times 96 \times 11^2 \times 3 \approx 211 \text{ million}
$$

<span style="font-size: 14px;">Conv layers dominate computation (~90% of total FLOPs) while FC layers dominate parameter count. This asymmetry is characteristic of CNNs.</span>

---

## <span style="font-size: 16px;">Numerical Example: Conv1 Shape Computation</span>

<span style="font-size: 14px;">The input is a batch of 2 RGB images, each $224 \times 224$, so the tensor shape is $(2, 224, 224, 3)$. Conv1 uses $k = 11$, $s = 4$, $p = 2$ and $F = 96$.</span>

<span style="font-size: 14px;">1. **After padding.** Each spatial axis has $224 + 2 \times 2 = 228$ entries.</span>

<span style="font-size: 14px;">2. **Valid kernel placements.** The available span is $228 - 11 = 217$, which allows $\lfloor 217 / 4 \rfloor = 54$ steps. Adding the starting position gives $54 + 1 = 55$.</span>

<span style="font-size: 14px;">3. **Formula verification.** The formula gives $H_{out} = \lfloor \frac{224 + 4 - 11}{4} \rfloor + 1 = \lfloor \frac{217}{4} \rfloor + 1 = 54 + 1 = 55$.</span>

<span style="font-size: 14px;">4. **Width.** The input is square, so $W_{out} = 55$ as well.</span>

<span style="font-size: 14px;">5. **Output channels.** There are $C_{out} = 96$ of them.</span>

<span style="font-size: 14px;">6. **Final output shape.** The output is $(2, 55, 55, 96)$.</span>

<span style="font-size: 14px;">7. **Parameters.** The layer has $96 \times (11 \times 11 \times 3 + 1) = 96 \times 364 = 34{,}944$ parameters.</span>

---

## <span style="font-size: 16px;">Numerical Example: Tracing Through All Five Layers</span>

<span style="font-size: 14px;">The trace starts from an input of shape $(1, 224, 224, 3)$.</span>

### <span style="font-size: 14px;">Conv1</span>

<span style="font-size: 14px;">Conv1 uses $k = 11$, $s = 4$, $p = 2$ and $F = 96$.</span>

$$
H_{out} = \lfloor \frac{224 + 4 - 11}{4} \rfloor + 1 = 55
$$

<span style="font-size: 14px;">The output is $(1, 55, 55, 96)$. ReLU, LRN and max pooling ($k_p = 3$, $s_p = 2$) follow, and the pooled size is</span>

$$
H_{pool} = \lfloor \frac{55 - 3}{2} \rfloor + 1 = 27
$$

<span style="font-size: 14px;">After pooling the shape is $(1, 27, 27, 96)$.</span>

### <span style="font-size: 14px;">Conv2</span>

<span style="font-size: 14px;">Conv2 uses $k = 5$, $s = 1$, $p = 2$ and $F = 256$.</span>

$$
H_{out} = \lfloor \frac{27 + 4 - 5}{1} \rfloor + 1 = 27
$$

<span style="font-size: 14px;">The output is $(1, 27, 27, 256)$. ReLU, LRN and max pooling ($k_p = 3$, $s_p = 2$) follow, and the pooled size is</span>

$$
H_{pool} = \lfloor \frac{27 - 3}{2} \rfloor + 1 = 13
$$

<span style="font-size: 14px;">After pooling the shape is $(1, 13, 13, 256)$.</span>

### <span style="font-size: 14px;">Conv3</span>

<span style="font-size: 14px;">This layer uses $k = 3$, $s = 1$, $p = 1$ and $F = 384$.</span>

$$
H_{out} = \lfloor \frac{13 + 2 - 3}{1} \rfloor + 1 = 13
$$

<span style="font-size: 14px;">The output is $(1, 13, 13, 384)$, followed by ReLU only.</span>

### <span style="font-size: 14px;">Conv4</span>

<span style="font-size: 14px;">This layer uses $k = 3$, $s = 1$, $p = 1$ and $F = 384$.</span>

$$
H_{out} = \lfloor \frac{13 + 2 - 3}{1} \rfloor + 1 = 13
$$

<span style="font-size: 14px;">The output is $(1, 13, 13, 384)$, followed by ReLU only.</span>

### <span style="font-size: 14px;">Conv5</span>

<span style="font-size: 14px;">Conv5 uses $k = 3$, $s = 1$, $p = 1$ and $F = 256$.</span>

$$
H_{out} = \lfloor \frac{13 + 2 - 3}{1} \rfloor + 1 = 13
$$

<span style="font-size: 14px;">The output is $(1, 13, 13, 256)$. ReLU and max pooling ($k_p = 3$, $s_p = 2$) follow, and the pooled size is</span>

$$
H_{pool} = \lfloor \frac{13 - 3}{2} \rfloor + 1 = 6
$$

<span style="font-size: 14px;">After pooling the shape is $(1, 6, 6, 256)$, which is flattened to $(1, 9216)$ before the FC layers.</span>

<span style="font-size: 14px;">The spatial size follows $224 \to 55 \to 27 \to 27 \to 13 \to 13 \to 13 \to 13 \to 6$. Aggressive downsampling happens in Conv1 (stride 4) and the three pooling stages. Conv2 through Conv5 use same-padding at stride 1, so the convolutions themselves preserve the spatial size.</span>

---

## <span style="font-size: 16px;">Numerical Example: Computing the Values</span>

<span style="font-size: 14px;">The shape examples above say nothing about the numbers inside the output. Take one image with $H = 3$, $W = 4$ and one channel:</span>

$$
x[0, :, :, 0] = \begin{pmatrix} 1 & 2 & 0 & -1 \\ 3 & -2 & 1 & 2 \\ 0 & 1 & 4 & -3 \end{pmatrix}
$$

<span style="font-size: 14px;">The kernel $K$ has shape $(2, 2, 1, 2)$, so $K_h = K_w = 2$, $C_{in} = 1$ and $C_{out} = 2$. Its two output channels hold these $2 \times 2$ grids, indexed by kernel row $u$ and kernel column $v$:</span>

$$
K[:, :, 0, 0] = \begin{pmatrix} 1 & 2 \\ 0 & -1 \end{pmatrix}, \qquad K[:, :, 0, 1] = \begin{pmatrix} 0 & 1 \\ -2 & 1 \end{pmatrix}
$$

<span style="font-size: 14px;">The bias is $b = (1, -0.5)$, the stride is $s = 2$ and the padding is $p = 1$. Padding turns the $3 \times 4$ image into a $5 \times 6$ grid with a border of zeros:</span>

$$
\tilde{x}[0, :, :, 0] = \begin{pmatrix} 0 & 0 & 0 & 0 & 0 & 0 \\ 0 & 1 & 2 & 0 & -1 & 0 \\ 0 & 3 & -2 & 1 & 2 & 0 \\ 0 & 0 & 1 & 4 & -3 & 0 \\ 0 & 0 & 0 & 0 & 0 & 0 \end{pmatrix}
$$

<span style="font-size: 14px;">The output sizes are $H_{out} = \lfloor (3 + 2 - 2) / 2 \rfloor + 1 = \lfloor 1.5 \rfloor + 1 = 2$ and $W_{out} = \lfloor (4 + 2 - 2) / 2 \rfloor + 1 = 3$. Windows start at rows 0 and 2 and at columns 0, 2 and 4 of $\tilde{x}$. A window starting at row 4 would need rows 4 and 5, and $\tilde{x}$ only has rows 0 to 4, so that window is dropped.</span>

<span style="font-size: 14px;">Output location $(i, j) = (1, 1)$ reads rows 2 to 3 and columns 2 to 3 of $\tilde{x}$. For output channel 0, the window is multiplied entry by entry with $K[:, :, 0, 0]$, summed, and shifted by $b[0] = 1$:</span>

$$
\texttt{out}[0, 1, 1, 0] = \begin{pmatrix} -2 & 1 \\ 1 & 4 \end{pmatrix} \odot \begin{pmatrix} 1 & 2 \\ 0 & -1 \end{pmatrix} \text{ summed} + 1 = (-2 + 2 + 0 - 4) + 1 = -3
$$

<span style="font-size: 14px;">For output channel 1, the same window is multiplied with $K[:, :, 0, 1]$ and shifted by $b[1] = -0.5$:</span>

$$
\texttt{out}[0, 1, 1, 1] = \begin{pmatrix} -2 & 1 \\ 1 & 4 \end{pmatrix} \odot \begin{pmatrix} 0 & 1 \\ -2 & 1 \end{pmatrix} \text{ summed} - 0.5 = (0 + 1 - 2 + 4) - 0.5 = 2.5
$$

<span style="font-size: 14px;">Output location $(0, 1)$ reads rows 0 to 1 and columns 2 to 3, where the first row is padding. The window is $\begin{pmatrix} 0 & 0 \\ 2 & 0 \end{pmatrix}$, which gives $0 + 1 = 1$ for channel 0 and $2 \times (-2) - 0.5 = -4.5$ for channel 1. Repeating this at all six locations gives the full output of shape $(1, 2, 3, 2)$:</span>

$$
\texttt{out}[0, :, :, 0] = \begin{pmatrix} 0 & 1 & 1 \\ 7 & -3 & 3 \end{pmatrix}, \qquad \texttt{out}[0, :, :, 1] = \begin{pmatrix} 0.5 & -4.5 & 1.5 \\ 2.5 & 2.5 & 5.5 \end{pmatrix}
$$

<span style="font-size: 14px;">The values $-3$ and $-4.5$ stay negative because this function applies no activation. Flipping the kernel changes the answer. With $K[:, :, 0, 0]$ rotated by 180 degrees, the window at location $(1, 1)$ gives $(2 + 0 + 2 + 4) + 1 = 9$ where the correct value is $-3$.</span>

---

## <span style="font-size: 16px;">From AlexNet to Modern Convolutions</span>

### <span style="font-size: 14px;">VGGNet: Only $3 \times 3$ Kernels</span>

<span style="font-size: 14px;">Simonyan and Zisserman (2014) showed that stacking $3 \times 3$ layers matches large-kernel receptive fields with fewer parameters and more non-linearity. Two $3 \times 3$ layers have a $5 \times 5$ receptive field with $2 \times 9 = 18$ weights per pair of channels, compared with $25$ for one $5 \times 5$ kernel. Three $3 \times 3$ layers have a $7 \times 7$ receptive field with $27$ weights, compared with $49$. Covering the $11 \times 11$ field of AlexNet's first layer takes five $3 \times 3$ layers with $45$ weights, compared with $121$.</span>

### <span style="font-size: 14px;">ResNet: Residual Connections</span>

<span style="font-size: 14px;">He et al. (2015) introduced skip connections ($\text{output} = F(x) + x$), enabling training of 50-152 layer networks by addressing vanishing gradients. ResNet uses $1 \times 1$ convolutions for channel adjustment and a $7 \times 7$ first-layer kernel at stride 2 followed by $3 \times 3$ max pool.</span>

### <span style="font-size: 14px;">Depthwise Separable Convolutions</span>

<span style="font-size: 14px;">MobileNet (Howard et al., 2017) decomposed standard convolution into depthwise ($k \times k \times 1$ per channel) and pointwise ($1 \times 1 \times C_{in}$) convolutions. For AlexNet's Conv3, the standard convolution needs $384 \times 3^2 \times 256 = 884{,}736$ multiply-accumulate operations per output position, and the depthwise separable version needs $3^2 \times 256 + 256 \times 384 = 100{,}608$ (an 8.8x reduction).</span>

---

## <span style="font-size: 16px;">Pitfalls</span>

* <span style="font-size: 14px;">**Off-by-one in the output formula.** Forgetting the floor or the $+1$ in $\lfloor(H_{in} + 2p - k)/s\rfloor + 1$ produces incorrect shapes that crash subsequent layers with dimension mismatch errors.</span>
* <span style="font-size: 14px;">**Forgetting padding is added to both sides.** The formula uses $2p$, not $p$. Padding 2 means 2 pixels on each side (4 extra per axis). Using $p$ instead of $2p$ produces an output that is too small.</span>
* <span style="font-size: 14px;">**Confusing filter count with parameter count.** 96 filters does not mean 96 parameters. Each filter has $k^2 \times C_{in} + 1$ parameters. Conv1 has 96 filters but $34{,}944$ parameters.</span>
* <span style="font-size: 14px;">**Ignoring pooling between conv layers.** Conv1 outputs $(55, 55, 96)$ but Conv2 receives $(27, 27, 96)$ due to max pooling. Skipping the pooling step gives wrong input shapes for the next layer.</span>
* <span style="font-size: 14px;">**Assuming same-padding always preserves size.** Same-padding preserves size only at stride 1. With stride $s > 1$, output is $\lceil H_{in} / s \rceil$, which is smaller. No padding preserves $224 \times 224$ at stride 4.</span>
* <span style="font-size: 14px;">**Confusing stride with dilation.** Stride is how far the kernel moves, and dilation is the spacing between kernel elements. AlexNet uses no dilation, but modern architectures (DeepLab) do. A dilated $3 \times 3$ kernel with rate 2 has effective size $2(3-1)+1 = 5$, changing the formula to use $k_{\text{eff}}$.</span>
* <span style="font-size: 14px;">**Applying width formula with height values on non-square inputs.** For AlexNet's square $224 \times 224$ input, $H_{out} = W_{out}$. For non-square inputs, each axis must be computed independently. The same holds for a kernel that is not square, where the height uses $K_h$ and the width uses $K_w$.</span>
* <span style="font-size: 14px;">**Passing the kernel to PyTorch in the stored layout.** PyTorch's convolution reads its weight as $(C_{out}, C_{in}, K_h, K_w)$. A kernel stored as $(K_h, K_w, C_{in}, C_{out})$ must be permuted first, and the image must be moved to channels first. When the four kernel dimensions happen to be equal, the unpermuted kernel runs without an error and returns wrong values.</span>
* <span style="font-size: 14px;">**Flipping the kernel.** The textbook convolution rotates the kernel by 180 degrees before sliding it. Deep learning layers, including the one in this problem, slide the kernel as stored. Flipping it gives different values for every kernel that is not symmetric.</span>
* <span style="font-size: 14px;">**Applying ReLU inside the convolution.** AlexNet applies ReLU after every convolution, but it is a separate step. The convolution in this problem returns the sum plus the bias, including its negative values.</span>

---