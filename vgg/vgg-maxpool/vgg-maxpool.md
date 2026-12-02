# <span style="font-size: 20px;">Max Pooling</span>

<span style="font-size: 14px;">Max pooling is a spatial downsampling operation that reduces feature map dimensions by selecting the maximum value within each local window. In VGGNet (Simonyan and Zisserman, 2014), max pooling with a 2x2 window and stride 2 is applied after each convolutional block, systematically halving spatial dimensions while preserving channel depth and the strongest activations learned by preceding convolutional filters.</span>

---

## <span style="font-size: 16px;">What It Is</span>

<span style="font-size: 14px;">Max pooling is a fixed, parameter-free operation that slides a small window across a feature map and outputs only the maximum value found within each window position. It serves as the spatial reduction mechanism between convolutional blocks in VGGNet, compressing height and width while leaving batch size and channel count untouched.</span>

<span style="font-size: 14px;">The operation takes a 4D input tensor in NHWC layout (batch, height, width, channels), which is the layout this problem uses, and produces an output with the same batch size $B$ and channel count $C$, but with halved height and width. Every channel is pooled independently. Unlike convolutional layers, max pooling introduces no learnable parameters. Its behavior is entirely determined by the window size $k$ and the stride $s$, both fixed at 2 throughout VGGNet.</span>

---

## <span style="font-size: 16px;">Key Equations</span>

### <span style="font-size: 14px;">The Max Pooling Operation</span>

<span style="font-size: 14px;">For an input feature map $X$ with shape $(B, H_{in}, W_{in}, C)$ in NHWC format, the output at batch index $b$, spatial position $(i, j)$, and channel $c$ is:</span>

$$
\text{out}[b, i, j, c] = \max_{0 \leq m < k, \; 0 \leq p < k} X[b, \; i \cdot s + m, \; j \cdot s + p, \; c]
$$

<span style="font-size: 14px;">With VGGNet's fixed $k = 2$ and $s = 2$, this simplifies to selecting the maximum of exactly 4 elements:</span>

$$
\text{out}[b, i, j, c] = \max\!\big(X[b, 2i, 2j, c], \; X[b, 2i, 2j+1, c], \; X[b, 2i+1, 2j, c], \; X[b, 2i+1, 2j+1, c]\big)
$$

<span style="font-size: 14px;">Each output element is the result of comparing exactly four input values arranged in a 2x2 spatial block.</span>

### <span style="font-size: 14px;">Output Dimensions</span>

<span style="font-size: 14px;">The general output dimension formula for pooling with kernel size $k$, stride $s$, and no padding is:</span>

$$
H_{out} = \left\lfloor \frac{H_{in} - k}{s} \right\rfloor + 1
$$

$$
W_{out} = \left\lfloor \frac{W_{in} - k}{s} \right\rfloor + 1
$$

<span style="font-size: 14px;">For VGGNet's $k = 2, s = 2$ with even input dimensions, this reduces cleanly to:</span>

$$
H_{out} = \frac{H_{in}}{2}, \quad W_{out} = \frac{W_{in}}{2}
$$

<span style="font-size: 14px;">The full output shape is $(B, H_{in}/2, W_{in}/2, C)$. Batch size and channel count pass through unchanged.</span>

---

## <span style="font-size: 16px;">Why Max Pooling</span>

<span style="font-size: 14px;">Max pooling serves three distinct purposes in convolutional architectures, all of which are essential to VGGNet's design.</span>

### <span style="font-size: 14px;">Spatial Downsampling</span>

<span style="font-size: 14px;">Each pooling layer halves both height and width, reducing the total number of spatial positions by a factor of 4. This progressive compression allows the network to build increasingly abstract representations: early layers capture fine textures at high resolution, while deeper layers capture object-level semantics at coarser resolution. Without pooling, VGGNet would need to maintain full $224 \times 224$ resolution through all layers, making the network computationally intractable.</span>

### <span style="font-size: 14px;">Translation Invariance</span>

<span style="font-size: 14px;">Max pooling provides a degree of translation invariance within each pooling window. If a feature shifts by one pixel within a 2x2 region, the maximum value often remains the same, producing an identical pooled output. Small spatial shifts in the input therefore often leave the pooled response unchanged, which is desirable for classification where the exact position of a feature matters less than its presence. This tolerance to small shifts builds up across VGGNet's five pooling stages.</span>

### <span style="font-size: 14px;">Reducing Computation</span>

<span style="font-size: 14px;">Convolution cost scales directly with the number of spatial positions. Halving $H$ and $W$ via pooling reduces this cost by $4\times$ for all subsequent layers. VGGNet's five pooling layers collectively reduce spatial dimensions from $224 \times 224 = 50{,}176$ positions down to $7 \times 7 = 49$ positions, a compression factor exceeding 1000x. Without this reduction, the computational cost of deeper convolutional layers would be enormous.</span>

---

## <span style="font-size: 16px;">The 2x2 Window</span>

<span style="font-size: 14px;">VGGNet's 2x2 pooling window with stride 2 differs from the overlapping pooling used in AlexNet, which has a 3x3 window and stride 2.</span>

### <span style="font-size: 14px;">Four Elements, Pick the Max</span>

<span style="font-size: 14px;">At each output position, the pooling window covers exactly four input elements arranged in a 2x2 square. The operation selects the single largest value among these four and discards the other three, so the compression is lossy. The comparison uses the signed values, so a window that holds only negative numbers returns its least negative entry. During backpropagation, the gradient flows only to the position that held the maximum value, and the three non-max positions receive zero gradient.</span>

### <span style="font-size: 14px;">Non-Overlapping with Stride 2</span>

<span style="font-size: 14px;">Because $s = k = 2$, adjacent pooling windows do not overlap. Each input element belongs to exactly one pooling window. The feature map is partitioned into a grid of non-overlapping 2x2 blocks, with no pixel shared between windows and no pixel left uncovered (assuming even dimensions).</span>

<span style="font-size: 14px;">This contrasts with AlexNet's overlapping pooling ($k=3, s=2$), where each 3x3 window shares one row or column with its neighbors. VGGNet uses the simpler non-overlapping form, in which every input value is read by exactly one window.</span>

---

## <span style="font-size: 16px;">Channel Independence</span>

<span style="font-size: 14px;">Max pooling operates entirely within individual channels. The max operation at position $(i, j)$ for channel $c$ considers only the four values at that spatial location in channel $c$, never looking at values from channel $c'$ where $c' \neq c$. This has several important implications.</span>

* <span style="font-size: 14px;">**Channel count is preserved.** If the input has $C$ channels, the output has exactly $C$ channels. Pooling never creates, removes, or mixes channels.</span>
* <span style="font-size: 14px;">**Feature map semantics are preserved.** If channel 42 detects horizontal edges, the pooled output of channel 42 still represents horizontal edges, just at half the spatial resolution.</span>
* <span style="font-size: 14px;">**There is no cross-channel reasoning.** Pooling cannot learn that two channels should be combined. That job belongs to the convolutional layers, which mix channels via their filter weights.</span>
* <span style="font-size: 14px;">**The max positions are independent.** The position of the maximum in channel $c$ is unrelated to the position of the maximum in channel $c'$. Different channels may have their max at different spatial positions within the same 2x2 window.</span>

<span style="font-size: 14px;">This per-channel independence is why the pooling formula includes the channel index $c$ on both sides of the equation without any summation or interaction term across channels.</span>

---

## <span style="font-size: 16px;">Tensor Layout in PyTorch</span>

<span style="font-size: 14px;">This problem stores activations in NHWC layout, $(B, H, W, C)$, with the channel dimension last. PyTorch's pooling function torch.nn.functional.max_pool2d assumes a channels-first layout, $(B, C, H, W)$, and always pools over the last two dimensions. An NHWC tensor therefore has to be permuted with the dimension order (0, 3, 1, 2) before the call, and the result has to be permuted back with the order (0, 2, 3, 1) so that the output is NHWC again.</span>

<span style="font-size: 14px;">If the NHWC tensor is passed in directly, the function treats $H$ as the channel count and pools over $W$ and $C$. An input of shape $(1, 4, 4, 64)$ then comes back with shape $(1, 4, 2, 32)$ instead of $(1, 2, 2, 64)$. A reshape to $(B, C, H, W)$ does not repair this, because a reshape keeps the memory order of the elements and only regroups them, while a permute moves each value to its new position.</span>

<span style="font-size: 14px;">Max pooling only selects values and performs no arithmetic on them, so the output holds exact copies of input entries and keeps the dtype of the input. A float32 input gives a float32 output and a float64 input gives a float64 output.</span>

---

## <span style="font-size: 16px;">Paper Context</span>

<span style="font-size: 14px;">Simonyan and Zisserman (2014) describe their pooling configuration in one sentence, "Max-pooling is performed over a 2x2 pixel window, with stride 2." This sentence defines the pooling layer used throughout all VGGNet configurations (VGG-11 through VGG-19).</span>

### <span style="font-size: 14px;">Five Max Pool Layers</span>

<span style="font-size: 14px;">VGGNet organizes its convolutional layers into five blocks, with one max pooling layer at the end of each block. The number of conv layers per block varies by configuration (VGG-16 uses 2-2-3-3-3, VGG-19 uses 2-2-4-4-4), but every configuration has exactly five pooling layers.</span>

### <span style="font-size: 14px;">Spatial Halving Cascade</span>

<span style="font-size: 14px;">The spatial sizes change as follows, starting from the standard ImageNet input of $224 \times 224$.</span>

* <span style="font-size: 14px;">**Pool 1** follows conv block 1, which has 64 channels, and takes $224 \times 224$ to $112 \times 112$.</span>
* <span style="font-size: 14px;">**Pool 2** follows conv block 2, which has 128 channels, and takes $112 \times 112$ to $56 \times 56$.</span>
* <span style="font-size: 14px;">**Pool 3** follows conv block 3, which has 256 channels, and takes $56 \times 56$ to $28 \times 28$.</span>
* <span style="font-size: 14px;">**Pool 4** follows conv block 4, which has 512 channels, and takes $28 \times 28$ to $14 \times 14$.</span>
* <span style="font-size: 14px;">**Pool 5** follows conv block 5, which has 512 channels, and takes $14 \times 14$ to $7 \times 7$.</span>

<span style="font-size: 14px;">Each pooling layer exactly halves both spatial dimensions because $k = s = 2$ and all dimensions are even at every stage. The total spatial reduction is $224/7 = 32 = 2^5$, corresponding to the five pooling layers.</span>

<span style="font-size: 14px;">Channel count doubles at each of the first three block boundaries (64, 128, 256, 512) and then stays at 512, while spatial dimensions halve at every boundary. Where both happen together, the cost of one convolution layer stays roughly constant, because halving the spatial dimensions divides the number of positions by 4, while doubling the input and output channels multiplies the work per position by roughly 4.</span>

### <span style="font-size: 14px;">Design Philosophy</span>

<span style="font-size: 14px;">The VGGNet paper's central insight was that deep networks with small 3x3 filters outperform shallower networks with larger filters. Max pooling provides the necessary spatial reduction between blocks, allowing the network to grow deeper without exploding in computational cost. The pooling layers are not the paper's contribution, but they are essential infrastructure that makes the deep 3x3 architecture viable.</span>

---

## <span style="font-size: 16px;">Numerical Example</span>

<span style="font-size: 14px;">Consider a single-channel 4x4 feature map processed by a 2x2 max pool with stride 2.</span>

### <span style="font-size: 14px;">Input Feature Map (4x4)</span>

$$
X = \begin{bmatrix} 1 & 3 & 2 & 8 \\ 5 & 6 & 1 & 4 \\ 7 & 2 & 9 & 0 \\ 3 & 4 & 6 & 5 \end{bmatrix}
$$

### <span style="font-size: 14px;">Output Dimensions</span>

$$
H_{out} = \frac{4}{2} = 2, \quad W_{out} = \frac{4}{2} = 2
$$

<span style="font-size: 14px;">The 4x4 input produces a 2x2 output. Four non-overlapping 2x2 windows tile the input exactly.</span>

### <span style="font-size: 14px;">Window-by-Window Computation</span>

<span style="font-size: 14px;">**Window (0, 0)** covers rows 0 and 1 and columns 0 and 1.</span>

$$
W_{0,0} = \begin{bmatrix} 1 & 3 \\ 5 & 6 \end{bmatrix}
$$

<span style="font-size: 14px;">$\max(1, 3, 5, 6) = 6$</span>

<span style="font-size: 14px;">**Window (0, 1)** covers rows 0 and 1 and columns 2 and 3.</span>

$$
W_{0,1} = \begin{bmatrix} 2 & 8 \\ 1 & 4 \end{bmatrix}
$$

<span style="font-size: 14px;">$\max(2, 8, 1, 4) = 8$</span>

<span style="font-size: 14px;">**Window (1, 0)** covers rows 2 and 3 and columns 0 and 1.</span>

$$
W_{1,0} = \begin{bmatrix} 7 & 2 \\ 3 & 4 \end{bmatrix}
$$

<span style="font-size: 14px;">$\max(7, 2, 3, 4) = 7$</span>

<span style="font-size: 14px;">**Window (1, 1)** covers rows 2 and 3 and columns 2 and 3.</span>

$$
W_{1,1} = \begin{bmatrix} 9 & 0 \\ 6 & 5 \end{bmatrix}
$$

<span style="font-size: 14px;">$\max(9, 0, 6, 5) = 9$</span>

### <span style="font-size: 14px;">Output Feature Map (2x2)</span>

$$
Y = \begin{bmatrix} 6 & 8 \\ 7 & 9 \end{bmatrix}
$$

<span style="font-size: 14px;">The output retains the dominant activation from each local region. The original 16 values have been compressed to 4. Because $s = k = 2$, no input element appears in more than one window. Rows 0 and 1 feed the top output row, rows 2 and 3 feed the bottom output row, columns 0 and 1 feed the left output column, and columns 2 and 3 feed the right output column.</span>

### <span style="font-size: 14px;">A Two-Channel Window</span>

<span style="font-size: 14px;">Consider an NHWC input of shape $(1, 2, 2, 2)$, which is a single 2x2 window with two channels. Each spatial position holds a pair of values, one per channel.</span>

$$
X_{0,:,:,0} = \begin{bmatrix} 1 & 3 \\ 5 & 0 \end{bmatrix}, \qquad X_{0,:,:,1} = \begin{bmatrix} 8 & 2 \\ 4 & 7 \end{bmatrix}
$$

<span style="font-size: 14px;">Channel 0 gives $\max(1, 3, 5, 0) = 5$ and channel 1 gives $\max(8, 2, 4, 7) = 8$, so the output has shape $(1, 1, 1, 2)$ and holds the values 5 and 8. In memory the eight values are stored in the order 1, 8, 3, 2, 5, 4, 0, 7, because the channel dimension is last. A reshape to $(1, 2, 2, 2)$ read as channels first would group them as 1, 8, 3, 2 and 5, 4, 0, 7, and pooling those groups gives 8 and 7, which mixes the two channels and is wrong.</span>

### <span style="font-size: 14px;">A Window of Negative Values</span>

<span style="font-size: 14px;">For the single-channel window with the values $-1$, $-3$, $-2$ and $-4$, the maximum is $-1$. Taking the maximum of the absolute values would give 4, and picking the entry with the largest magnitude would give $-4$. Both of those results differ from max pooling, which compares the signed values.</span>

---

## <span style="font-size: 16px;">Max vs Average Pooling</span>

<span style="font-size: 14px;">The choice between max pooling and average pooling has meaningful consequences for what information is preserved during downsampling.</span>

### <span style="font-size: 14px;">Max Pooling Preserves the Strongest Activation</span>

<span style="font-size: 14px;">Max pooling selects the single largest value from each window. After ReLU activation (which VGGNet applies after every convolutional layer), the strongest activation indicates the most confident feature detection. If a convolution filter fires strongly at one position within a 2x2 window, max pooling preserves that response regardless of what the other three positions contain. This makes max pooling well suited to classification, where the presence of a feature matters more than its average strength.</span>

### <span style="font-size: 14px;">Average Pooling Smooths</span>

<span style="font-size: 14px;">Average pooling computes the arithmetic mean of all values in the window, preserving overall magnitude but diluting strong signals. After ReLU, many activations are zero, and averaging with zeros pulls the pooled value down. A window containing $[0, 0, 0, 8]$ produces $\max = 8$ but $\text{avg} = 2$, weakening the detection signal by a factor of 4.</span>

### <span style="font-size: 14px;">VGG Chose Max Pooling</span>

<span style="font-size: 14px;">The VGGNet authors followed the convention established by AlexNet in using max pooling for spatial reduction, which was the common choice for the hidden layers of classification architectures of that era. The two operations keep different information.</span>

* <span style="font-size: 14px;">**Max pooling** preserves the peak response, which is ideal for detecting whether a feature is present somewhere in the local region.</span>
* <span style="font-size: 14px;">**Average pooling** preserves the overall activation density, which is useful for estimating how broadly a feature is activated across the region.</span>

---

## <span style="font-size: 16px;">Pitfalls</span>

### <span style="font-size: 14px;">Using the Wrong Stride</span>

<span style="font-size: 14px;">VGGNet pooling requires both $k = 2$ and $s = 2$. A common mistake is setting stride to 1 while keeping $k = 2$, which produces overlapping pooling and outputs with dimensions $H_{in} - 1$ instead of $H_{in} / 2$. For a $112 \times 112$ input, stride 1 produces $111 \times 111$ instead of the correct $56 \times 56$. This cascading error causes shape mismatches in every subsequent layer.</span>

### <span style="font-size: 14px;">Non-Divisible Dimensions</span>

<span style="font-size: 14px;">The formula $H_{out} = H_{in} / 2$ only holds when $H_{in}$ is even. If the input has odd dimensions, the floor operation applies:</span>

$$
H_{out} = \left\lfloor \frac{7 - 2}{2} \right\rfloor + 1 = 3
$$

<span style="font-size: 14px;">The rightmost column and bottom row are not covered by any window and are silently dropped. In VGGNet, this never occurs because all spatial dimensions in the pipeline are even (224, 112, 56, 28, 14), but when applying VGG-style pooling to custom inputs, odd dimensions cause unexpected size reductions. This problem only uses even $H$ and $W$.</span>

### <span style="font-size: 14px;">Pooling Across Channels</span>

<span style="font-size: 14px;">Max pooling operates per channel independently. A common implementation error is to take the max across both spatial and channel dimensions, collapsing multiple channels into one. If the input has shape $(1, 4, 4, 64)$, the correct output is $(1, 2, 2, 64)$. Pooling across channels as well would produce $(1, 2, 2, 1)$, destroying the per-channel feature structure. In NHWC layout, the max operation must be applied only over the height and width dimensions, never over the channel dimension.</span>

### <span style="font-size: 14px;">Pooling in the Wrong Layout</span>

<span style="font-size: 14px;">Library pooling functions in PyTorch pool over the last two dimensions of a channels-first tensor. Passing an NHWC tensor without permuting it pools over width and channels, and forgetting to permute the result back returns a tensor in $(B, C, H/2, W/2)$ layout. When $C$ happens to equal $H/2$ and $W/2$, the wrongly ordered result even has the expected shape, so the values have to be checked as well as the shape.</span>

### <span style="font-size: 14px;">Confusing Pooling with Strided Convolution</span>

<span style="font-size: 14px;">Both 2x2 max pooling with stride 2 and a convolution with stride 2 reduce spatial dimensions by half, but they are fundamentally different. Max pooling has no parameters and selects the maximum with fixed behavior. Strided convolution has learnable weights and computes a weighted sum. In VGGNet, all spatial reduction is performed by max pooling. Every convolutional layer uses stride 1 to preserve spatial dimensions within a block, and reduction happens exclusively at pooling layers between blocks.</span>

---