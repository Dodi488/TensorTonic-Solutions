# <span style="font-size: 20px;">Conv Block</span>

<span style="font-size: 14px;">A **conv block** is the core repeating unit of VGGNet (Simonyan & Zisserman, 2014). It stacks multiple convolution-then-ReLU layers in sequence before passing the result to a pooling layer. This deceptively simple pattern of small $3 \times 3$ filters repeated two or three times replaced the large single-layer convolutions of earlier architectures like AlexNet, achieving deeper networks with fewer parameters and stronger nonlinear capacity.</span>

---

## <span style="font-size: 16px;">What It Is</span>

<span style="font-size: 14px;">A VGG conv block takes an input tensor and applies a fixed number of convolution layers back to back, with a ReLU activation after each convolution. There is no pooling, normalization, or skip connection inside the block. Pooling happens after the block, not within it.</span>

<span style="font-size: 14px;">This problem stores every feature map in NHWC layout, so the input $x$ has shape $(B, H, W, C_{in})$ with the channels last. Each convolution has a kernel $K$ of shape $(k, k, C_{in}, C_{out})$, indexed by kernel row, kernel column, input channel and output channel, and a bias $b$ of shape $(C_{out},)$. The size $k$ is odd, and VGGNet uses $k = 3$. Before the convolution, $p = \lfloor k / 2 \rfloor$ rows of zeros are added above and below the feature map and $p$ columns of zeros are added on its left and right. Call the padded tensor $\tilde{x}$. Every output position then sums over a $k \times k$ window of $\tilde{x}$ and over the input channels, and adds the bias:</span>

$$
\texttt{out}[n, i, j, o] = \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} \sum_{c=0}^{C_{in}-1} \tilde{x}[n, i+u, j+v, c] \, K[u, v, c, o] + b[o]
$$

<span style="font-size: 14px;">The kernel is used as stored, without flipping it, which makes this a cross-correlation. Deep learning libraries call it a convolution, and PyTorch's convolution computes exactly this sum. The stride is 1, so the window moves one position at a time. The sum is followed by element-wise ReLU:</span>

$$
\texttt{out} = \max(0, \texttt{out})
$$

<span style="font-size: 14px;">This pair of operations (convolution + ReLU) repeats for each layer in the block. The output of one layer becomes the input to the next. In VGGNet the first layer maps from $C_{in}$ to $C_{out}$ channels and all subsequent layers map from $C_{out}$ to $C_{out}$, keeping the channel dimension constant within the block. In this problem every kernel carries its own channel counts, and the only rule is that the input channels of a kernel equal the output channels of the layer before it.</span>

<span style="font-size: 14px;">Spatial dimensions ($H$ and $W$) are preserved throughout the block because VGGNet uses same-padding ($p = 1$ for $3 \times 3$ kernels with stride 1). A $1 \times 1$ kernel needs no padding because $\lfloor 1 / 2 \rfloor = 0$. Downsampling is handled exclusively by $2 \times 2$ max pooling with stride 2 after each block.</span>

---

## <span style="font-size: 16px;">Key Equations</span>

<span style="font-size: 14px;">For a block with $L$ convolution layers, the computation is a chain of convolution-then-ReLU steps. Let $a_0 = x$ be the block input, and write $\operatorname{Conv}_{K}$ for the padded sum over the window and the input channels defined above, without the bias.</span>

<span style="font-size: 14px;">For each layer $l = 1, 2, \ldots, L$:</span>

$$
z_l = \operatorname{Conv}_{K_l}(a_{l-1}) + b_l
$$

$$
a_l = \max(0, \; z_l)
$$

<span style="font-size: 14px;">The block output is $a_L$, with shape $(B, H, W, C_L)$, where $C_L$ is the number of output channels of the last kernel. Each kernel $K_l$ and bias vector $b_l$ is a separate set of learnable parameters:</span>

* <span style="font-size: 14px;">The first kernel $K_1$ has shape $(k, k, C_{in}, C_1)$ and its bias $b_1$ has $C_1$ entries. This layer changes the channel dimension from $C_{in}$ to $C_1$.</span>
* <span style="font-size: 14px;">Every later kernel $K_l$ has shape $(k, k, C_{l-1}, C_l)$ and its bias $b_l$ has $C_l$ entries. In VGGNet all of these channel counts are equal inside one block.</span>

<span style="font-size: 14px;">The ReLU activation $\max(0, z)$ is applied element-wise, zeroing out all negative values. It introduces nonlinearity between every pair of convolutions. Without ReLU, stacking $L$ convolutions would collapse to a single linear map of the input (for $1 \times 1$ kernels the stack is just the matrix product $W_1 W_2 \cdots W_L$), defeating the purpose of depth.</span>

---

## <span style="font-size: 16px;">The PyTorch Layout</span>

<span style="font-size: 14px;">PyTorch's two-dimensional convolution expects the channels first. Its input has shape $(B, C_{in}, H, W)$ and its weight has shape $(C_{out}, C_{in}, k, k)$, while this problem stores the input as $(B, H, W, C_{in})$ and the kernel as $(k, k, C_{in}, C_{out})$. The input is moved to channels first with permute(0, 3, 1, 2). The kernel needs permute(3, 2, 0, 1), which puts output channels first, input channels second, and keeps the kernel rows before the kernel columns. After the last layer the result is moved back to channels last with permute(0, 2, 3, 1).</span>

<span style="font-size: 14px;">The kernel permute is the easy place to slip. Writing permute(3, 2, 1, 0) still produces a weight of the right shape when the kernel is square, but it swaps the kernel rows with the kernel columns, so every window is multiplied by the transposed kernel. A reshape to $(C_{out}, C_{in}, k, k)$ also has the right shape and scrambles the weights completely. Both run without an error and return wrong values.</span>

---

## <span style="font-size: 16px;">Why $3 \times 3$ Filters</span>

<span style="font-size: 14px;">The central insight of the VGGNet paper is that a stack of small $3 \times 3$ convolution filters can replace a single large filter while achieving the same effective receptive field. A $3 \times 3$ filter is the smallest kernel that captures directional structure: left/right, up/down, and center. The paper states explicitly: "The use of three $3 \times 3$ conv. layers instead of a single $7 \times 7$ layer leads to more non-linearities and fewer parameters."</span>

### <span style="font-size: 14px;">Receptive Field Equivalence</span>

<span style="font-size: 14px;">When convolutions use stride 1 and same-padding, stacking them grows the effective receptive field linearly:</span>

* <span style="font-size: 14px;">With one $3 \times 3$ layer, each output position sees a $3 \times 3$ patch of the input, so the receptive field is $3$.</span>
* <span style="font-size: 14px;">With two $3 \times 3$ layers, the second layer sees a $3 \times 3$ patch of the first layer's output, each of which already covers $3 \times 3$ of the original input. The effective receptive field is $5 \times 5$, which matches a single $5 \times 5$ kernel.</span>
* <span style="font-size: 14px;">With three $3 \times 3$ layers, the effective receptive field is $7 \times 7$, matching a single $7 \times 7$ kernel.</span>

<span style="font-size: 14px;">The general formula for $L$ stacked $3 \times 3$ layers is:</span>

$$
\text{receptive field} = 2L + 1
$$

<span style="font-size: 14px;">So $L = 1$ gives $3$, $L = 2$ gives $5$, and $L = 3$ gives $7$.</span>

---

## <span style="font-size: 16px;">Parameter Savings</span>

<span style="font-size: 14px;">The parameter advantage of stacked $3 \times 3$ layers over a single large kernel is significant. For a single convolution layer with $C$ input channels and $C$ output channels:</span>

* <span style="font-size: 14px;">A single $5 \times 5$ layer has $5^2 \times C^2 = 25C^2$ parameters (ignoring bias).</span>
* <span style="font-size: 14px;">Two $3 \times 3$ layers have $2 \times 3^2 \times C^2 = 18C^2$ parameters. That is $\frac{18}{25} = 72\%$ of the single-layer count, a $28\%$ reduction.</span>

<span style="font-size: 14px;">For the $7 \times 7$ case:</span>

* <span style="font-size: 14px;">A single $7 \times 7$ layer has $7^2 \times C^2 = 49C^2$ parameters.</span>
* <span style="font-size: 14px;">Three $3 \times 3$ layers have $3 \times 3^2 \times C^2 = 27C^2$ parameters. That is $\frac{27}{49} \approx 55\%$ of the single-layer count, a $45\%$ reduction.</span>

<span style="font-size: 14px;">Beyond raw parameter count, each stacked layer adds a ReLU activation. Two $3 \times 3$ layers give two nonlinearities versus one for a single $5 \times 5$ layer. Three $3 \times 3$ layers give three nonlinearities versus one for a single $7 \times 7$ layer. More nonlinearities mean a more discriminative function at each stage, which the VGGNet results confirm: deeper configurations consistently outperform shallower ones on ImageNet.</span>

---

## <span style="font-size: 16px;">The Stacking Pattern</span>

<span style="font-size: 14px;">VGGNet organizes its convolutional layers into five groups (blocks), each followed by $2 \times 2$ max pooling with stride 2. The number of conv layers per block and the channel count vary across configurations. The paper evaluates six configurations (A through E), with the two most cited being VGG-16 (configuration D) and VGG-19 (configuration E).</span>

### <span style="font-size: 14px;">VGG-16 (Configuration D)</span>

* <span style="font-size: 14px;">Block 1 has 2 conv layers with 64 channels. Its input is $224 \times 224 \times 3$ and its output is $112 \times 112 \times 64$ after pooling.</span>
* <span style="font-size: 14px;">Block 2 has 2 conv layers with 128 channels, and its output is $56 \times 56 \times 128$ after pooling.</span>
* <span style="font-size: 14px;">Block 3 has 3 conv layers with 256 channels, and its output is $28 \times 28 \times 256$ after pooling.</span>
* <span style="font-size: 14px;">Block 4 has 3 conv layers with 512 channels, and its output is $14 \times 14 \times 512$ after pooling.</span>
* <span style="font-size: 14px;">Block 5 has 3 conv layers with 512 channels, and its output is $7 \times 7 \times 512$ after pooling.</span>

<span style="font-size: 14px;">In total there are 13 conv layers + 3 FC layers = 16 weight layers (hence "VGG-16").</span>

### <span style="font-size: 14px;">VGG-19 (Configuration E)</span>

<span style="font-size: 14px;">Blocks 3, 4, and 5 each have 4 conv layers instead of 3, which gives 16 conv layers + 3 FC layers = 19 weight layers.</span>

<span style="font-size: 14px;">Within every block, all conv layers use the same number of output channels. The channel count doubles at each block boundary (64, 128, 256, 512, 512), while spatial dimensions halve due to pooling. This creates a consistent trade-off: as spatial resolution shrinks, feature depth grows.</span>

---

## <span style="font-size: 16px;">Paper Context</span>

<span style="font-size: 14px;">Simonyan and Zisserman published "Very Deep Convolutional Networks for Large-Scale Image Recognition" in 2014 (presented at ICLR 2015). The paper's central contribution is demonstrating that network depth, when achieved through stacked small filters, is a critical factor for image classification accuracy. At the time, AlexNet (2012) used large kernels ($11 \times 11$, $5 \times 5$), and the prevailing belief was that the first layer needed a large receptive field to capture meaningful patterns from raw pixels.</span>

<span style="font-size: 14px;">VGGNet challenged this by showing that a uniform architecture of exclusively $3 \times 3$ conv filters, stacked to depth, could substantially outperform AlexNet. The paper systematically evaluates configurations from 11 weight layers (A) to 19 weight layers (E), demonstrating consistent improvement with depth. VGG-16 and VGG-19 achieved state-of-the-art results on ImageNet 2014, with a top-5 test error of 7.3% using an ensemble.</span>

<span style="font-size: 14px;">The paper also introduced a practical training strategy: start by training the shallower configuration A, then initialize deeper networks by copying the first and last layers from A and initializing new intermediate layers randomly. This staged training approach addressed the difficulty of training very deep networks before batch normalization and residual connections were widely adopted.</span>

<span style="font-size: 14px;">VGGNet's influence extends beyond classification accuracy. Its simple, uniform block structure became a template for feature extraction in object detection (Faster R-CNN), segmentation (FCN), and style transfer. The conv block pattern of "stack N convolutions of the same channel size, then pool" became a foundational design principle in CNN architectures.</span>

---

## <span style="font-size: 16px;">Numerical Example</span>

<span style="font-size: 14px;">Consider a small conv block with 2 layers and $1 \times 1$ kernels. The input $x$ has shape $(1, 2, 2, 3)$, which is one image with a $2 \times 2$ spatial grid and 3 input channels. The block outputs 2 channels. A $1 \times 1$ kernel has a window of one pixel and needs no padding, so the sum over the window reduces to a matrix product at every pixel. Writing $W_l = K_l[0, 0]$ for the single $C_{l-1} \times C_l$ matrix inside kernel $K_l$, the layer computes $z_l[n, i, j, :] = a_{l-1}[n, i, j, :] \cdot W_l + b_l$.</span>

### <span style="font-size: 14px;">Layer 1: Convolution + ReLU</span>

<span style="font-size: 14px;">Kernel $K_1$ has shape $(1, 1, 3, 2)$, so $W_1 \in \mathbb{R}^{3 \times 2}$ and $b_1 \in \mathbb{R}^{2}$:</span>

$$
W_1 = \begin{pmatrix} 1 & -1 \\ 0 & 2 \\ -1 & 1 \end{pmatrix}, \quad b_1 = \begin{pmatrix} 0 & 0 \end{pmatrix}
$$

<span style="font-size: 14px;">Pixel at $(h=0, w=0)$ with $x[0,0,0,:] = (1, 0, 2)$:</span>

$$
z_1[0,0,0,:] = (1, 0, 2) \cdot \begin{pmatrix} 1 & -1 \\ 0 & 2 \\ -1 & 1 \end{pmatrix} + (0, 0) = (1 \cdot 1 + 0 \cdot 0 + 2 \cdot (-1), \; 1 \cdot (-1) + 0 \cdot 2 + 2 \cdot 1) = (-1, \; 1)
$$

$$
a_1[0,0,0,:] = \max(0, (-1, 1)) = (0, \; 1)
$$

<span style="font-size: 14px;">Pixel at $(h=0, w=1)$ with $x[0,0,1,:] = (2, 1, 0)$:</span>

$$
z_1[0,0,1,:] = (2, 1, 0) \cdot W_1 + b_1 = (2 + 0 + 0, \; -2 + 2 + 0) = (2, \; 0)
$$

$$
a_1[0,0,1,:] = \max(0, (2, 0)) = (2, \; 0)
$$

<span style="font-size: 14px;">Pixel at $(h=1, w=0)$ with $x[0,1,0,:] = (0, 1, 1)$:</span>

$$
z_1[0,1,0,:] = (0, 1, 1) \cdot W_1 + b_1 = (0 + 0 - 1, \; 0 + 2 + 1) = (-1, \; 3)
$$

$$
a_1[0,1,0,:] = \max(0, (-1, 3)) = (0, \; 3)
$$

<span style="font-size: 14px;">Pixel at $(h=1, w=1)$ with $x[0,1,1,:] = (1, 1, 1)$:</span>

$$
z_1[0,1,1,:] = (1, 1, 1) \cdot W_1 + b_1 = (1 + 0 - 1, \; -1 + 2 + 1) = (0, \; 2)
$$

$$
a_1[0,1,1,:] = \max(0, (0, 2)) = (0, \; 2)
$$

<span style="font-size: 14px;">After Layer 1, $a_1$ has shape $(1, 2, 2, 2)$ with values $(0, 1)$, $(2, 0)$, $(0, 3)$, $(0, 2)$.</span>

### <span style="font-size: 14px;">Layer 2: Convolution + ReLU</span>

<span style="font-size: 14px;">Kernel $K_2$ has shape $(1, 1, 2, 2)$, so $W_2 \in \mathbb{R}^{2 \times 2}$ and $b_2 \in \mathbb{R}^{2}$. Its input channels are the 2 output channels of layer 1, and the 3 channels of $x$ no longer appear:</span>

$$
W_2 = \begin{pmatrix} 1 & 0 \\ -1 & 1 \end{pmatrix}, \quad b_2 = \begin{pmatrix} 0.5 & -0.5 \end{pmatrix}
$$

<span style="font-size: 14px;">Position $(0, 0)$, input $(0, 1)$:</span>

$$
z_2[0,0,0,:] = (0, 1) \cdot \begin{pmatrix} 1 & 0 \\ -1 & 1 \end{pmatrix} + (0.5, -0.5) = (0 - 1 + 0.5, \; 0 + 1 - 0.5) = (-0.5, \; 0.5)
$$

$$
a_2[0,0,0,:] = \max(0, (-0.5, 0.5)) = (0, \; 0.5)
$$

<span style="font-size: 14px;">Position $(0, 1)$, input $(2, 0)$:</span>

$$
z_2[0,0,1,:] = (2, 0) \cdot W_2 + b_2 = (2 + 0 + 0.5, \; 0 + 0 - 0.5) = (2.5, \; -0.5)
$$

$$
a_2[0,0,1,:] = \max(0, (2.5, -0.5)) = (2.5, \; 0)
$$

<span style="font-size: 14px;">Position $(1, 0)$, input $(0, 3)$:</span>

$$
z_2[0,1,0,:] = (0, 3) \cdot W_2 + b_2 = (0 - 3 + 0.5, \; 0 + 3 - 0.5) = (-2.5, \; 2.5)
$$

$$
a_2[0,1,0,:] = \max(0, (-2.5, 2.5)) = (0, \; 2.5)
$$

<span style="font-size: 14px;">Position $(1, 1)$, input $(0, 2)$:</span>

$$
z_2[0,1,1,:] = (0, 2) \cdot W_2 + b_2 = (0 - 2 + 0.5, \; 0 + 2 - 0.5) = (-1.5, \; 1.5)
$$

$$
a_2[0,1,1,:] = \max(0, (-1.5, 1.5)) = (0, \; 1.5)
$$

<span style="font-size: 14px;">Final block output has shape $(1, 2, 2, 2)$ with values $(0, 0.5)$, $(2.5, 0)$, $(0, 2.5)$, $(0, 1.5)$. ReLU after each layer clips negatives, creating sparse activations. Without the intermediate ReLU, the two linear layers would collapse to a single matrix $W_1 W_2$ and the network would lose the representational benefit of depth.</span>

### <span style="font-size: 14px;">A 3 by 3 Kernel With Padding</span>

<span style="font-size: 14px;">Now a block with one layer and a $3 \times 3$ kernel. The input has $B = 1$, $H = 2$, $W = 3$ and one channel:</span>

$$
x[0, :, :, 0] = \begin{pmatrix} 1 & 2 & -1 \\ 0 & 3 & 1 \end{pmatrix}
$$

<span style="font-size: 14px;">The kernel $K$ has shape $(3, 3, 1, 2)$, so $C_{in} = 1$ and $C_{out} = 2$. Its two output channels hold these $3 \times 3$ grids, indexed by kernel row $u$ and kernel column $v$:</span>

$$
K[:, :, 0, 0] = \begin{pmatrix} 1 & 0 & 0 \\ 0 & 1 & -1 \\ 0 & 2 & 0 \end{pmatrix}, \qquad K[:, :, 0, 1] = \begin{pmatrix} 0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 0.5 \end{pmatrix}
$$

<span style="font-size: 14px;">The bias is $b = (0.5, -1)$. Padding with $p = 1$ turns the $2 \times 3$ map into a $4 \times 5$ map with a border of zeros:</span>

$$
\tilde{x}[0, :, :, 0] = \begin{pmatrix} 0 & 0 & 0 & 0 & 0 \\ 0 & 1 & 2 & -1 & 0 \\ 0 & 0 & 3 & 1 & 0 \\ 0 & 0 & 0 & 0 & 0 \end{pmatrix}
$$

<span style="font-size: 14px;">Output position $(i, j) = (0, 1)$ reads rows 0 to 2 and columns 1 to 3 of $\tilde{x}$. For output channel 0, the window is multiplied entry by entry with $K[:, :, 0, 0]$:</span>

$$
z[0, 0, 1, 0] = \begin{pmatrix} 0 & 0 & 0 \\ 1 & 2 & -1 \\ 0 & 3 & 1 \end{pmatrix} \odot \begin{pmatrix} 1 & 0 & 0 \\ 0 & 1 & -1 \\ 0 & 2 & 0 \end{pmatrix} \text{ summed} + 0.5 = (2 + 1 + 6) + 0.5 = 9.5
$$

<span style="font-size: 14px;">Output position $(1, 0)$ reads rows 1 to 3 and columns 0 to 2. For output channel 1, the window is multiplied with $K[:, :, 0, 1]$:</span>

$$
z[0, 1, 0, 1] = \begin{pmatrix} 0 & 1 & 2 \\ 0 & 0 & 3 \\ 0 & 0 & 0 \end{pmatrix} \odot \begin{pmatrix} 0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 0.5 \end{pmatrix} \text{ summed} - 1 = -1 - 1 = -2
$$

<span style="font-size: 14px;">ReLU keeps $9.5$ and turns $-2$ into $0$. Repeating this at all six positions gives the block output, which keeps the $2 \times 3$ grid of the input:</span>

$$
a[0, :, :, 0] = \begin{pmatrix} 0 & 9.5 & 1.5 \\ 0 & 3.5 & 3.5 \end{pmatrix}, \qquad a[0, :, :, 1] = \begin{pmatrix} 0.5 & 0.5 & 1 \\ 0 & 0 & 3 \end{pmatrix}
$$

<span style="font-size: 14px;">Flipping the kernel changes the answer. With $K[:, :, 0, 0]$ rotated by 180 degrees, the same window at position $(0, 1)$ gives $(-1 + 2 + 1) + 0.5 = 2.5$ where the correct value is $9.5$.</span>

---

## <span style="font-size: 16px;">Pitfalls</span>

* <span style="font-size: 14px;">**Forgetting ReLU between conv layers.** Every conv layer in a VGG block is followed by ReLU. Omitting the activation between consecutive convolutions makes the stack equivalent to a single linear layer, because $W_2(W_1 x + b_1) + b_2 = W_2 W_1 x + W_2 b_1 + b_2$ is just another linear transform. Missing even one intermediate ReLU collapses those two layers into one, silently reducing the block's representational capacity without any error or crash.</span>
* <span style="font-size: 14px;">**Wrong kernel dimensions for the first layer vs. subsequent layers.** The first conv in the block maps from $C_{in}$ to $C_{out}$, so $K_1$ has shape $(k, k, C_{in}, C_{out})$. All subsequent layers in a VGG block map from $C_{out}$ to $C_{out}$, so $K_l$ has shape $(k, k, C_{out}, C_{out})$. Using $(k, k, C_{in}, C_{out})$ for every layer causes a channel mismatch at the second layer when $C_{in} \neq C_{out}$.</span>
* <span style="font-size: 14px;">**Passing the kernel to PyTorch in the stored layout.** PyTorch's convolution reads its weight as $(C_{out}, C_{in}, k, k)$. A kernel stored as $(k, k, C_{in}, C_{out})$ must be permuted first, and the input must be moved to channels first. When $k$, $C_{in}$ and $C_{out}$ happen to be equal, the unpermuted kernel runs without an error and returns wrong values.</span>
* <span style="font-size: 14px;">**Flipping the kernel.** The textbook convolution rotates the kernel by 180 degrees before sliding it. Deep learning layers, including the one in this problem, slide the kernel as stored. Flipping it gives different values for every kernel that is not symmetric.</span>
* <span style="font-size: 14px;">**Applying ReLU after the last conv when it should not be there.** In standard VGGNet, every conv layer including the last one in each block is followed by ReLU, so this is correct for VGG and for this problem. But in architectures that reuse the conv block pattern with residual connections, the final activation may need to be omitted so the raw output can be added to the skip path. Always match the activation convention to the specific architecture.</span>
* <span style="font-size: 14px;">**Confusing "conv block" with "conv layer."** A conv block contains multiple conv layers. Saying "VGG-16 has 5 conv blocks" is correct; saying "VGG-16 has 5 conv layers" is wrong (it has 13). This confusion leads to incorrect parameter counts and misunderstanding of the architecture's capacity.</span>
* <span style="font-size: 14px;">**Assuming all blocks have the same number of layers.** In VGG-16, blocks 1 and 2 have 2 conv layers each, while blocks 3, 4, and 5 have 3 each. In VGG-19, the latter three blocks have 4 layers each. Hard-coding a fixed layer count per block will produce the wrong architecture for at least one configuration.</span>
* <span style="font-size: 14px;">**Forgetting that spatial dimensions stay constant within a block.** With $3 \times 3$ kernels, stride 1, and padding 1, every conv layer preserves $H$ and $W$. Spatial downsampling in VGGNet happens only at the $2 \times 2$ max pooling between blocks. Accidentally using valid padding (no padding) inside the block shrinks spatial dimensions by 2 pixels per layer, compounding across layers and breaking all downstream shape assumptions.</span>
* <span style="font-size: 14px;">**Mixing up parameter counts per block vs. per layer.** A block with 3 conv layers of 512 channels has $3 \times (3^2 \times 512^2) = 3 \times 2{,}359{,}296 = 7{,}077{,}888$ parameters (ignoring bias). Quoting the per-layer count as the block count (or vice versa) is a frequent error in architecture analysis.</span>

---