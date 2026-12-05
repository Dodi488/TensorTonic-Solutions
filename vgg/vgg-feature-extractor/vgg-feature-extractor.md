# <span style="font-size: 20px;">Feature Extractor</span>

<span style="font-size: 14px;">The **feature extractor** is the convolutional backbone of VGGNet (Simonyan & Zisserman, 2014) that processes raw images into rich feature maps. It is defined entirely by a configuration list: integers specify convolutional layers (each followed by ReLU), and the character 'M' specifies a $2 \times 2$ max pooling layer. This config-driven design was one of VGGNet's most influential contributions, enabling a single codebase to express VGG-11 through VGG-19.</span>

---

## <span style="font-size: 16px;">What It Is</span>

<span style="font-size: 14px;">The feature extractor is the front half of a VGGNet model. It takes an input image tensor and passes it through a sequence of convolutional and pooling layers, producing a spatially downsampled tensor with many learned feature channels. The classifier (fully connected layers) sits after the feature extractor, but the feature extractor itself is where all spatial pattern detection happens.</span>

<span style="font-size: 14px;">Simonyan and Zisserman's key insight was that the entire convolutional backbone could be described by a flat list. Each element corresponds to exactly one layer: an integer means "create a Conv layer with this many output channels, followed by ReLU", and the string 'M' means "insert a $2 \times 2$ max pooling layer with stride 2". The feature extractor iterates through this list from left to right, consuming weight-bias pairs for each convolutional layer and applying parameter-free pooling for each 'M'.</span>

<span style="font-size: 14px;">This separation of architecture specification (the config list) from architecture execution (the iteration loop) was a departure from prior work like AlexNet, where each layer was manually coded. It made systematic exploration of depth straightforward: the authors tested configurations A through E (11 to 19 layers) by changing only the config list.</span>

---

## <span style="font-size: 16px;">Key Equations</span>

<span style="font-size: 14px;">The feature extractor applies two types of operations based on the config entry:</span>

<span style="font-size: 14px;">**For an integer entry** $c_i$ (convolutional layer):</span>

$$
y = \text{ReLU}(\operatorname{Conv}_{K_i}(x) + b_i)
$$

$$
\operatorname{Conv}_{K}(x)_{n,p,q,o} = \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} \sum_{c=0}^{C_{in}-1} \tilde{x}_{n,\,p+u,\,q+v,\,c} \, K_{u,v,c,o}
$$

<span style="font-size: 14px;">where $x$ is the current activation tensor in NHWC layout with shape $(B, H, W, C_{in})$, $K_i$ is the kernel of the $i$-th convolutional layer with shape $(k, k, C_{in}, C_{out})$ for an odd size $k$, $b_i$ is the bias vector with shape $(C_{out},)$, and ReLU is the element-wise nonlinearity $\text{ReLU}(z) = \max(0, z)$. The tensor $\tilde{x}$ is $x$ with $\lfloor k/2 \rfloor$ rows of zeros added above and below and $\lfloor k/2 \rfloor$ columns of zeros added on the left and right, so the output keeps the height and width of $x$. The index $n$ runs over the batch, $p$ and $q$ over output rows and columns, and $o$ over output channels. The kernel is used as stored, without flipping it, which makes this a cross-correlation. Deep learning libraries call it a convolution, and PyTorch's convolution computes exactly this sum.</span>

<span style="font-size: 14px;">The output channels of $y$ equal the integer value $c_i$, which is also the last dimension of $K_i$, so the kernel shape already carries the number written in the config. The input channels of $K_i$ must match the channel dimension of $x$.</span>

<span style="font-size: 14px;">**For an 'M' entry** (max pooling layer):</span>

$$
y_{b,i,j,c} = \max(x_{b,2i,2j,c},\; x_{b,2i+1,2j,c},\; x_{b,2i,2j+1,c},\; x_{b,2i+1,2j+1,c})
$$

<span style="font-size: 14px;">This takes the maximum over each non-overlapping $2 \times 2$ spatial window, halving both height and width while preserving channels and batch size. Max pooling has no learnable parameters.</span>

<span style="font-size: 14px;">The full feature extractor is the sequential composition:</span>

$$
\text{features}(x) = f_L \circ f_{L-1} \circ \ldots \circ f_2 \circ f_1(x)
$$

<span style="font-size: 14px;">where each $f_k$ is either a Conv+ReLU or a MaxPool, determined by the $k$-th config entry.</span>

---

## <span style="font-size: 16px;">The Config-Driven Architecture</span>

<span style="font-size: 14px;">The VGG paper introduced six configurations labeled A through E. Each is a flat list that fully specifies the convolutional backbone. The feature extractor code is identical across all variants; only the config list changes.</span>

<span style="font-size: 14px;">VGG-16 (Configuration D), the most widely used variant:</span>

$$
[64, 64, \text{'M'}, 128, 128, \text{'M'}, 256, 256, 256, \text{'M'}, 512, 512, 512, \text{'M'}, 512, 512, 512, \text{'M'}]
$$

<span style="font-size: 14px;">This encodes 13 convolutional layers and 5 max pooling layers. Within each "block" (layers between consecutive 'M' entries), channels stay constant. At each pooling boundary, channels double (64 to 128 to 256 to 512) while spatial dimensions halve. The 512-channel cap reflects a practical limit where further doubling would be prohibitively expensive.</span>

<span style="font-size: 14px;">VGG-19 (Configuration E) extends the deepest blocks to four conv layers each:</span>

$$
[64, 64, \text{'M'}, 128, 128, \text{'M'}, 256, 256, 256, 256, \text{'M'}, 512, 512, 512, 512, \text{'M'}, 512, 512, 512, 512, \text{'M'}]
$$

<span style="font-size: 14px;">The feature extraction code never changes across variants. A single loop dispatches to conv+ReLU for integers and to max pooling for 'M'. This makes the architecture trivially extensible and was a significant influence on later frameworks, where PyTorch's nn.Sequential container builds a network from the same kind of ordered list of layers.</span>

---

## <span style="font-size: 16px;">Layer-by-Layer Processing</span>

<span style="font-size: 14px;">The feature extractor maintains two pieces of mutable state as it iterates: the **running activation tensor** (starting as the input image) and a **weight index** tracking which conv weight-bias pair to consume next.</span>

<span style="font-size: 14px;">1. **Initialize**: Set the output tensor to the input $x$. Set the weight index $w = 0$.</span>

<span style="font-size: 14px;">2. **For each entry in the config list**: If the entry is an integer, fetch kernel $K_w$ and bias $b_w$, compute the same-padded convolution $\operatorname{Conv}_{K_w}(x) + b_w$, apply ReLU, store the result, and increment $w$ by 1. If the entry is 'M', apply $2 \times 2$ max pooling. The weight index does not change because pooling has no parameters.</span>

<span style="font-size: 14px;">3. **Return** the final output tensor after all config entries have been processed.</span>

<span style="font-size: 14px;">The weight index is the critical bookkeeping variable. It advances only for convolutional layers, not for pooling. If the config has 13 integers (as in VGG-16), then exactly 13 weight-bias pairs must be provided, consumed in order. The first integer uses the first pair, the second integer uses the second pair, regardless of how many 'M' entries appear between them.</span>

<span style="font-size: 14px;">In this problem the pairs arrive as two Python lists of tensors, kernels and biases, with one entry per integer in the config. The loop makes no assumption about where 'M' appears. The canonical VGG configs always place 'M' after a group of convolutions, but a config may also start with 'M' or hold two 'M' entries in a row, and each one simply pools the tensor that has been built so far.</span>

---

## <span style="font-size: 16px;">The PyTorch Layout</span>

<span style="font-size: 14px;">PyTorch's two-dimensional convolution and max pooling expect the channels first. The convolution input has shape $(B, C_{in}, H, W)$ and its weight has shape $(C_{out}, C_{in}, k, k)$, while this problem stores the activations as $(B, H, W, C_{in})$ and each kernel as $(k, k, C_{in}, C_{out})$. The input is moved to channels first with permute(0, 3, 1, 2). Each kernel needs permute(3, 2, 0, 1), which puts output channels first, input channels second, and keeps the kernel rows before the kernel columns. The activations can stay in channels-first layout for the whole loop, and the final result is moved back to channels last with permute(0, 2, 3, 1).</span>

<span style="font-size: 14px;">The kernel permute is the easy place to slip. Writing permute(3, 2, 1, 0) still produces a weight of the right shape when the kernel is square, but it swaps the kernel rows with the kernel columns, so every window is multiplied by the transposed kernel. A reshape to $(C_{out}, C_{in}, k, k)$ also has the right shape and scrambles the weights completely. Both run without an error and return wrong values. Pooling has the same trap. PyTorch's max pooling reduces the last two dimensions, so an NHWC tensor passed to it without a permute is pooled over width and channels instead of height and width.</span>

---

## <span style="font-size: 16px;">Feature Hierarchy</span>

<span style="font-size: 14px;">As the input passes through successive layers, features become progressively more abstract. The paper states: "the convolutional layers extract increasingly complex features as depth increases." This hierarchy is fundamental to deep convolutional networks and especially pronounced in VGGNet.</span>

* <span style="font-size: 14px;">**Block 1 (64 channels):** Early conv layers detect low-level primitives like edges, corners, and color gradients. Each filter responds to a specific oriented edge or color transition within its $3 \times 3$ receptive field.</span>
* <span style="font-size: 14px;">**Block 2 (128 channels):** These layers combine edge responses into textures and simple patterns: grids, stripes, or specific color combinations spanning a slightly larger region.</span>
* <span style="font-size: 14px;">**Block 3 (256 channels):** Mid-level features emerge: parts of objects like wheels, eyes, or windows. The receptive field is large enough to capture spatially coherent structures.</span>
* <span style="font-size: 14px;">**Blocks 4-5 (512 channels):** Deep layers detect high-level semantic concepts: entire faces, animal bodies, or scene layouts. A single spatial position "sees" a large portion of the original image through accumulated receptive field growth.</span>

<span style="font-size: 14px;">Zeiler and Fergus (2014) demonstrated this hierarchy through visualization. VGGNet's uniform $3 \times 3$ filters make the progression clean: each additional conv layer adds exactly 2 pixels to the theoretical receptive field diameter.</span>

---

## <span style="font-size: 16px;">Spatial Dimension Tracking</span>

<span style="font-size: 14px;">VGGNet uses $3 \times 3$ convolutions with padding 1 and stride 1 throughout. This "same" padding means conv layers preserve spatial dimensions exactly. Only max pooling changes spatial size, halving both height and width. This problem applies the same rule to any odd kernel size $k$ by padding with $\lfloor k/2 \rfloor$ zeros, which is 0 for a $1 \times 1$ kernel and 1 for a $3 \times 3$ kernel.</span>

<span style="font-size: 14px;">For a $224 \times 224$ input through VGG-16:</span>

<span style="font-size: 14px;">1. **Input**: $224 \times 224 \times 3$</span>

<span style="font-size: 14px;">2. **After Block 1** (conv64, conv64, pool): $224 \to 112 \times 112 \times 64$</span>

<span style="font-size: 14px;">3. **After Block 2** (conv128, conv128, pool): $112 \to 56 \times 56 \times 128$</span>

<span style="font-size: 14px;">4. **After Block 3** (conv256, conv256, conv256, pool): $56 \to 28 \times 28 \times 256$</span>

<span style="font-size: 14px;">5. **After Block 4** (conv512, conv512, conv512, pool): $28 \to 14 \times 14 \times 512$</span>

<span style="font-size: 14px;">6. **After Block 5** (conv512, conv512, conv512, pool): $14 \to 7 \times 7 \times 512$</span>

<span style="font-size: 14px;">The final output is $7 \times 7 \times 512 = 25{,}088$ values per image. Five pooling layers produce a total downsampling factor of $2^5 = 32$, and $224 / 32 = 7$. This output is flattened and fed to the classifier's fully connected layers.</span>

<span style="font-size: 14px;">This clean geometric progression follows from VGGNet's uniform design: same-padding convolutions preserve resolution, and $2 \times 2$ pooling with stride 2 halves it. No complex stride arithmetic is needed, unlike AlexNet's stride-4 first layer.</span>

---

## <span style="font-size: 16px;">Paper Context</span>

<span style="font-size: 14px;">Simonyan and Zisserman's 2014 paper, "Very Deep Convolutional Networks for Large-Scale Image Recognition," studied how network depth affects classification accuracy. The central finding was that pushing depth from 11 to 19 layers with a homogeneous architecture (only $3 \times 3$ convolutions) consistently improved ImageNet performance, achieving 7.3% top-5 error on ILSVRC-2014.</span>

<span style="font-size: 14px;">The feature extractor is the core contribution. Prior architectures used larger kernels ($11 \times 11$, $7 \times 7$) in early layers. Simonyan and Zisserman showed that stacking multiple $3 \times 3$ layers achieves the same receptive field with fewer parameters and more nonlinearities. Two stacked $3 \times 3$ layers match one $5 \times 5$ layer but use $2 \times 9 = 18$ weights versus $25$. Three stacked $3 \times 3$ layers match $7 \times 7$ with $27$ weights versus $49$.</span>

<span style="font-size: 14px;">The paper tested configurations A through E on the same data. Configuration A (11 layers) achieved 10.4% top-5 error, while E (19 layers) achieved 7.5%. This monotonic improvement with depth motivated later work on even deeper networks (GoogLeNet, ResNet).</span>

---

## <span style="font-size: 16px;">Numerical Example</span>

<span style="font-size: 14px;">Consider a minimal feature extractor with config $[2, \text{'M'}]$ on a $1 \times 4 \times 4 \times 1$ input (batch 1, spatial $4 \times 4$, 1 channel).</span>

<span style="font-size: 14px;">**Input tensor** $x$:</span>

$$
x = \begin{pmatrix} 1.0 & 2.0 & 0.5 & -1.0 \\ 3.0 & -0.5 & 1.5 & 2.0 \\ 0.0 & 1.0 & -2.0 & 0.5 \\ 2.0 & 0.5 & 1.0 & -0.5 \end{pmatrix}
$$

<span style="font-size: 14px;">**Config entry 1: integer 2** (Conv with 2 output channels). Kernel $K_0$ has shape $(1, 1, 1, 2)$, a $1 \times 1$ kernel with 1 input channel and 2 output channels, and bias $b_0$ has shape $(2,)$.</span>

<span style="font-size: 14px;">Let the two kernel weights be $K_0[0, 0, 0, :] = (0.5, \; -0.3)$ and let $b_0 = (0.1, \; 0.2)$.</span>

<span style="font-size: 14px;">A $1 \times 1$ kernel needs no padding, so the convolution $z = \operatorname{Conv}_{K_0}(x) + b_0$ multiplies every pixel by the two weights and adds the bias, which produces a $4 \times 4 \times 2$ tensor. For position $x_{0,0} = 1.0$:</span>

$$
z_{0,0} = (1.0 \times 0.5 + 0.1, \;\; 1.0 \times (-0.3) + 0.2) = (0.6, \; -0.1)
$$

<span style="font-size: 14px;">Applying ReLU: $(0.6, \; 0.0)$. The $-0.1$ is clamped to zero.</span>

<span style="font-size: 14px;">All positions for channel 0 (weight $0.5$, bias $0.1$) before ReLU:</span>

$$
\begin{pmatrix} 0.6 & 1.1 & 0.35 & -0.4 \\ 1.6 & -0.15 & 0.85 & 1.1 \\ 0.1 & 0.6 & -0.9 & 0.35 \\ 1.1 & 0.35 & 0.6 & -0.15 \end{pmatrix}
$$

<span style="font-size: 14px;">After ReLU on channel 0:</span>

$$
\begin{pmatrix} 0.6 & 1.1 & 0.35 & 0.0 \\ 1.6 & 0.0 & 0.85 & 1.1 \\ 0.1 & 0.6 & 0.0 & 0.35 \\ 1.1 & 0.35 & 0.6 & 0.0 \end{pmatrix}
$$

<span style="font-size: 14px;">**Config entry 2: 'M'** (MaxPool $2 \times 2$). Each $2 \times 2$ block reduces to its maximum. For channel 0:</span>

$$
\begin{pmatrix} \max(0.6, 1.1, 1.6, 0.0) & \max(0.35, 0.0, 0.85, 1.1) \\ \max(0.1, 0.6, 1.1, 0.35) & \max(0.0, 0.35, 0.6, 0.0) \end{pmatrix} = \begin{pmatrix} 1.6 & 1.1 \\ 1.1 & 0.6 \end{pmatrix}
$$

<span style="font-size: 14px;">Channel 1 (weight $-0.3$, bias $0.2$) goes through the same steps. Its values after ReLU and after pooling are:</span>

$$
\begin{pmatrix} 0.0 & 0.0 & 0.05 & 0.5 \\ 0.0 & 0.35 & 0.0 & 0.0 \\ 0.2 & 0.0 & 0.8 & 0.05 \\ 0.0 & 0.05 & 0.0 & 0.35 \end{pmatrix} \to \begin{pmatrix} 0.35 & 0.5 \\ 0.2 & 0.8 \end{pmatrix}
$$

<span style="font-size: 14px;">Output shape: $(1, 2, 2, 2)$. Spatial dimensions halved from $4 \times 4$ to $2 \times 2$, channels changed from 1 to 2. One weight-bias pair was consumed (weight index 0 to 1), and one pooling layer applied (no weights consumed).</span>

<span style="font-size: 14px;">A second, shorter example shows the weight index at work. Take the $2 \times 2$ single-channel input with rows $(1, 2)$ and $(3, 4)$ and the config $[1, \text{'M'}, 2]$. The first kernel is the single weight $2$ with bias $-1$, which gives $1, 3, 5, 7$. The 'M' entry keeps the maximum $7$ and consumes nothing. The integer $2$ is the third config entry but only the second convolution, so it uses the second pair, with weights $(1, \; -1)$ and bias $(0.5, \; 3)$:</span>

$$
\text{ReLU}(7 \times 1 + 0.5, \;\; 7 \times (-1) + 3) = \text{ReLU}(7.5, \; -4) = (7.5, \; 0)
$$

<span style="font-size: 14px;">The output has shape $(1, 1, 1, 2)$. Code that advanced the weight index on 'M' as well would look for a third pair that does not exist.</span>

---

## <span style="font-size: 16px;">VGG Features for Transfer Learning</span>

<span style="font-size: 14px;">The VGG feature extractor became one of the most widely reused components in deep learning. Pre-trained VGG-16 and VGG-19 features served as general-purpose image representations for years after publication.</span>

* <span style="font-size: 14px;">**Neural Style Transfer** (Gatys et al., 2015): Used features from multiple VGG-19 layers to define content loss (deep layers) and style loss (Gram matrices of early/mid layers). VGG's uniform architecture produces hierarchical features at predictable spatial scales.</span>
* <span style="font-size: 14px;">**Perceptual Loss** (Johnson et al., 2016): Replaced pixel-wise losses with feature-space distances through a frozen VGG network. This became standard for super-resolution and image synthesis.</span>
* <span style="font-size: 14px;">**Object Detection** (Faster R-CNN, Ren et al., 2015): Used VGG-16 as the backbone, processing the entire image once into a shared feature map for region proposals and classification.</span>
* <span style="font-size: 14px;">**Semantic Segmentation** (FCN, Long et al., 2015): Converted VGG into a fully convolutional network by replacing FC layers with $1 \times 1$ convolutions, fusing intermediate features via skip connections.</span>

<span style="font-size: 14px;">VGG features transferred well because the extractor builds a clean hierarchy: early layers produce universally useful edge detectors, while deeper layers produce task-adaptable semantic features. Fine-tuning only the last few layers of a pre-trained VGG often matched training from scratch on much smaller datasets.</span>

---

## <span style="font-size: 16px;">Pitfalls</span>

* <span style="font-size: 14px;">**Consuming weights in the wrong order.** The weight index must advance only for integer config entries, never for 'M'. If the code increments the weight index for every config entry (including pooling), conv layers receive wrong weight-bias pairs and the final index overshoots the list length. The fix is a separate counter that increments only inside the integer branch.</span>
* <span style="font-size: 14px;">**Applying pooling when the config says conv (or vice versa).** If the dispatch logic checks the type incorrectly, an integer like 64 might be treated as a truthy string and routed to pooling, or 'M' might be compared numerically. The check must distinguish between Python integers and the string 'M' explicitly.</span>
* <span style="font-size: 14px;">**Wrong input channels for the first conv layer.** The first conv kernel must have input channels matching the input tensor's channel dimension (typically 3 for RGB). A shape mismatch causes a crash or silent broadcasting errors.</span>
* <span style="font-size: 14px;">**Forgetting ReLU after convolution.** Every integer entry implies Conv followed by ReLU. Omitting ReLU leaves every group of convolutions between two pooling layers as a sequence of linear transformations, which collapses to a single linear map however many layers the group holds. The extra depth then adds no representational power.</span>
* <span style="font-size: 14px;">**Spatial dimension mismatch at pooling.** Max pooling with $2 \times 2$ kernel and stride 2 requires even spatial dimensions. If odd-sized feature maps reach a pooling layer, it either crashes or silently drops the last row/column. VGGNet avoids this by starting from $224 \times 224$ with same-padding convolutions, and this problem guarantees even height and width whenever an 'M' entry is reached.</span>
* <span style="font-size: 14px;">**Modifying the input tensor in-place.** If the feature extractor changes x, a kernel or a bias directly, the caller's data is corrupted. PyTorch methods whose names end in an underscore, such as relu_ and add_, work in place. The safe pattern is to use operations that return new tensors, such as torch.relu.</span>
* <span style="font-size: 14px;">**Mixing up the layouts.** The activations in this problem are NHWC and the kernels are $(k, k, C_{in}, C_{out})$, while PyTorch's convolution and pooling work on channels-first tensors. Forgetting to permute the input, permuting the kernel in the wrong order, or returning the channels-first result gives either a shape error or silently wrong values.</span>

---