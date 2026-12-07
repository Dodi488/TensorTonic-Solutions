# <span style="font-size: 20px;">ReLU Activation Function</span>

<span style="font-size: 14px;">The Rectified Linear Unit (ReLU) is defined as $f(x) = \max(0, x)$. In the 2012 paper "ImageNet Classification with Deep Convolutional Neural Networks," Krizhevsky, Sutskever, and Hinton showed that replacing sigmoid and tanh with ReLU allowed AlexNet to train several times faster while achieving record-breaking performance on ILSVRC-2012.</span>

---

## <span style="font-size: 16px;">What It Is / What It Does</span>

<span style="font-size: 14px;">An **activation function** injects non-linearity into a neural network. Without it, stacked linear layers collapse into a single linear model regardless of depth.</span>

<span style="font-size: 14px;">ReLU does this with a very simple rule.</span>

* <span style="font-size: 14px;">**Positive inputs** pass through unchanged</span>
* <span style="font-size: 14px;">**Negative inputs** are set to zero</span>
* <span style="font-size: 14px;">**No learned parameters** and no expensive computations (no exponentials, no divisions)</span>
* <span style="font-size: 14px;">**Element-wise** operation with no interaction between elements</span>

<span style="font-size: 14px;">Each neuron operates linearly, but the network creates a **piecewise linear approximation** of complex functions. A deep ReLU network can produce an exponential number of linear regions.</span>

<span style="font-size: 14px;">In AlexNet, ReLU is applied after every convolutional and fully connected layer, independently to all scalar values in each feature map.</span>

---

## <span style="font-size: 16px;">Key Equations</span>

### <span style="font-size: 14px;">ReLU Definition</span>

$$
f(x) = \max(0, x) = \begin{cases} x & \text{if } x > 0 \\ 0 & \text{if } x \leq 0 \end{cases}
$$

### <span style="font-size: 14px;">ReLU Derivative (Gradient)</span>

$$
f'(x) = \begin{cases} 1 & \text{if } x > 0 \\ 0 & \text{if } x < 0 \end{cases}
$$

<span style="font-size: 14px;">$f'(0)$ is technically undefined. In practice, implementations assign $f'(0) = 0$ with no measurable effect on training.</span>

### <span style="font-size: 14px;">Sigmoid Function (for comparison)</span>

$$
\sigma(x) = \frac{1}{1 + e^{-x}}
$$

<span style="font-size: 14px;">The derivative is $\sigma'(x) = \sigma(x)(1 - \sigma(x))$, which reaches its maximum of $0.25$ at $x = 0$. The gradient is therefore reduced by a factor of at least 4 at every layer, and the reduction compounds with depth.</span>

### <span style="font-size: 14px;">Tanh Function (for comparison)</span>

$$
\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
$$

<span style="font-size: 14px;">The derivative is $\tanh'(x) = 1 - \tanh^2(x)$, which reaches its maximum of $1.0$ at $x = 0$, is below 1 for all $x \neq 0$ and decays rapidly for $|x| > 2$. Both sigmoid and tanh are **saturating nonlinearities**. ReLU is **non-saturating** for positive inputs, where its gradient is always exactly 1.</span>

---

## <span style="font-size: 16px;">Mechanics / How It Works</span>

### <span style="font-size: 14px;">Element-wise Operation</span>

<span style="font-size: 14px;">Given an input tensor $\mathbf{Z}$, the output $\mathbf{A}$ has the same shape, and every element is $a = \max(0, z)$ for the element $z$ at the same position. The rule is the same for a vector, a matrix or a four-dimensional batch of feature maps. There are no interactions between elements, no parameters and no state.</span>

<span style="font-size: 14px;">In PyTorch, $\texttt{torch.clamp(z, min=0)}$ applies this rule to a tensor of any shape and returns a new tensor with the same shape and dtype, so a float32 input gives a float32 output and a float64 input gives a float64 output. Methods whose names end with an underscore, such as $\texttt{z.relu\_()}$ and $\texttt{z.clamp\_(min=0)}$, overwrite the values of the input tensor, which this problem does not allow.</span>

### <span style="font-size: 14px;">Behavior on Positive Values</span>

<span style="font-size: 14px;">When $z > 0$, ReLU acts as the identity, so $f(z) = z$ and the gradient is exactly 1. The upstream gradient passes through unmodified during backpropagation. This is the key property, because the gradient signal travels backward through many layers without attenuation as long as neurons are active.</span>

### <span style="font-size: 14px;">Behavior on Negative Values</span>

<span style="font-size: 14px;">When $z \leq 0$, ReLU outputs zero and the gradient is zero. This creates **dynamic sparsity**, which means that only a subset of neurons is active for any given input. The network effectively uses a different sparse sub-network for each input.</span>

### <span style="font-size: 14px;">Gradient Flow During Backpropagation</span>

$$
\frac{\partial L}{\partial z} = \frac{\partial L}{\partial a} \cdot f'(z) = \begin{cases} \frac{\partial L}{\partial a} & \text{if } z > 0 \\ 0 & \text{if } z \leq 0 \end{cases}
$$

<span style="font-size: 14px;">During backpropagation ReLU acts as a **binary mask**. Gradients pass where neurons were active and are blocked where neurons were inactive, and active neurons cause no attenuation. With sigmoid, every layer multiplies the gradient by at most $0.25$, so after 10 layers the factor is at most $0.25^{10} \approx 9.5 \times 10^{-7}$. With ReLU, active paths have multiplicative factors of exactly 1.</span>

---

## <span style="font-size: 16px;">Paper Context / Design Decisions</span>

### <span style="font-size: 14px;">Why Krizhevsky et al. Chose ReLU</span>

<span style="font-size: 14px;">In Section 3.1 ("ReLU Nonlinearity"), the authors state, "Deep convolutional neural networks with ReLUs train several times faster than their equivalents with tanh units." In their experiment, a four-layer convolutional network on CIFAR-10 with ReLUs reached 25% training error **six times faster** than the same network with tanh units (**Figure 1**). The paper explains the difference by saturation, since gradient descent is much slower with saturating nonlinearities such as tanh and sigmoid than with the non-saturating ReLU.</span>

### <span style="font-size: 14px;">Enabling the Depth of AlexNet</span>

<span style="font-size: 14px;">AlexNet has 5 convolutional and 3 fully connected layers, which gives 8 learned layers and about 60 million parameters. The paper credits ReLU as a key enabler, because without the faster training of ReLUs the authors could not have experimented with a network this large on ImageNet (1.2 million training images and 1,000 classes) in practical time on two GTX 580 GPUs.</span>

<span style="font-size: 14px;">The authors cite prior work by Jarrett et al. (2009) and Nair and Hinton (2010), but AlexNet was the first to validate ReLU at scale on a large, challenging dataset, making it the de facto standard.</span>

### <span style="font-size: 14px;">The Broader Architectural Impact</span>

<span style="font-size: 14px;">ReLU interacted with other AlexNet design choices. Its sparsity complemented dropout (both encourage distributed representations). Its unbounded positive output made local response normalization (LRN) useful for preventing dominant activations among neighboring neurons.</span>

---

## <span style="font-size: 16px;">The Vanishing Gradient Problem</span>

### <span style="font-size: 14px;">Why Sigmoid and Tanh Suffer</span>

<span style="font-size: 14px;">In a deep network with $L$ layers, the gradient of the loss with respect to the weights in layer $l$ involves a product through all subsequent layers:</span>

$$
\frac{\partial L}{\partial \mathbf{W}^{(l)}} = \frac{\partial L}{\partial \mathbf{a}^{(L)}} \cdot \prod_{k=l+1}^{L} \text{diag}(\sigma'(\mathbf{z}^{(k)})) \cdot \mathbf{W}^{(k)} \cdot \frac{\partial \mathbf{a}^{(l)}}{\partial \mathbf{W}^{(l)}}
$$

<span style="font-size: 14px;">For **sigmoid**, $\sigma'(x) \leq 0.25$. After 8 layers the activation factors multiply to at most $0.25^8 \approx 1.5 \times 10^{-5}$, so early-layer gradients can be about five orders of magnitude smaller than the gradient at the output.</span>

<span style="font-size: 14px;">For **tanh**, $\tanh'(0) = 1$, but the derivative drops rapidly, with $\tanh'(1) \approx 0.42$, $\tanh'(2) \approx 0.07$ and $\tanh'(3) \approx 0.01$. Unless all pre-activations cluster near zero, which is unrealistic, gradients still shrink exponentially with depth.</span>

### <span style="font-size: 14px;">How ReLU Solves This</span>

<span style="font-size: 14px;">For active neurons ($z > 0$), $f'(z) = 1$, so the product along any path of active neurons is the following.</span>

$$
\prod_{k=l+1}^{L} f'(z^{(k)}) = 1^{L-l} = 1
$$

<span style="font-size: 14px;">The activation function causes no attenuation along such a path, which is a qualitative change from sigmoid and tanh. Inactive neurons ($z \leq 0$) have zero gradient (the "dying ReLU" problem, see Pitfalls), but in a healthy network sufficient neurons remain active for gradient flow through alternative paths.</span>

### <span style="font-size: 14px;">The Mathematical Argument</span>

<span style="font-size: 14px;">Under typical conditions, $\mathbb{E}[|\sigma'(z)|] \approx 0.2$ for sigmoid. For ReLU with about 50% active neurons, $\mathbb{E}[f'(z)] \approx 0.5$. Over 8 layers the ratio is $0.5^8 / 0.2^8 = 3.9 \times 10^{-3} / 2.56 \times 10^{-6} \approx 1500$, so about 1500 times more gradient reaches the early layers. Moreover, ReLU gradients that pass through arrive at full strength (a factor of 1), unlike the gradients of sigmoid, which are always diminished.</span>

---

## <span style="font-size: 16px;">Numerical Example</span>

### <span style="font-size: 14px;">Setup</span>

<span style="font-size: 14px;">Take the following pre-activation values from a single layer.</span>

$$
\mathbf{z} = [-2.0, \; -0.5, \; 0.0, \; 0.3, \; 1.5, \; -1.0, \; 2.7, \; 0.1]
$$

### <span style="font-size: 14px;">Step 1: Forward Pass (Computing ReLU Output)</span>

<span style="font-size: 14px;">Apply $f(x) = \max(0, x)$ element-wise:</span>

* <span style="font-size: 14px;">$f(-2.0) = 0.0$, $f(-0.5) = 0.0$, $f(0.0) = 0.0$ (negative and zero inputs give zero)</span>
* <span style="font-size: 14px;">$f(0.3) = 0.3$, $f(1.5) = 1.5$, $f(2.7) = 2.7$, $f(0.1) = 0.1$ (positive inputs pass through)</span>
* <span style="font-size: 14px;">$f(-1.0) = 0.0$ (a negative input gives zero)</span>

<span style="font-size: 14px;">The ReLU output is the following vector, and $\texttt{torch.clamp(z, min=0)}$ returns the same values for a float64 tensor that holds $\mathbf{z}$.</span>

$$
\mathbf{a} = [0.0, \; 0.0, \; 0.0, \; 0.3, \; 1.5, \; 0.0, \; 2.7, \; 0.1]
$$

<span style="font-size: 14px;">4 of the 8 outputs (50%) are zero, which is a typical and desirable level of sparsity.</span>

### <span style="font-size: 14px;">Step 2: Backward Pass (Computing ReLU Gradient)</span>

<span style="font-size: 14px;">Suppose the upstream gradient is the following.</span>

$$
\frac{\partial L}{\partial \mathbf{a}} = [0.4, \; -0.2, \; 0.1, \; -0.6, \; 0.8, \; 0.3, \; -0.5, \; 0.9]
$$

<span style="font-size: 14px;">Apply the binary mask, which passes the gradient where $z > 0$ and blocks it where $z \leq 0$.</span>

* <span style="font-size: 14px;">$z_1=-2.0 \leq 0 \rightarrow 0.0$; $z_2=-0.5 \leq 0 \rightarrow 0.0$; $z_3=0.0 \leq 0 \rightarrow 0.0$; $z_6=-1.0 \leq 0 \rightarrow 0.0$</span>
* <span style="font-size: 14px;">$z_4=0.3 > 0 \rightarrow -0.6$; $z_5=1.5 > 0 \rightarrow 0.8$; $z_7=2.7 > 0 \rightarrow -0.5$; $z_8=0.1 > 0 \rightarrow 0.9$</span>

<span style="font-size: 14px;">The gradient passed to the previous layer is the following.</span>

$$
\frac{\partial L}{\partial \mathbf{z}} = [0.0, \; 0.0, \; 0.0, \; -0.6, \; 0.8, \; 0.0, \; -0.5, \; 0.9]
$$

<span style="font-size: 14px;">Every active neuron passes its gradient at **full magnitude**, with no attenuation.</span>

### <span style="font-size: 14px;">Step 3: Comparison with Sigmoid</span>

<span style="font-size: 14px;">The sigmoid gradient factors $\sigma'(z) = \sigma(z)(1-\sigma(z))$ for the same inputs are listed below.</span>

* <span style="font-size: 14px;">$\sigma'(-2.0) \approx 0.105$, $\sigma'(-0.5) \approx 0.235$, $\sigma'(0.0) = 0.250$, $\sigma'(0.3) \approx 0.244$</span>
* <span style="font-size: 14px;">$\sigma'(1.5) \approx 0.149$, $\sigma'(-1.0) \approx 0.197$, $\sigma'(2.7) \approx 0.059$, $\sigma'(0.1) \approx 0.249$</span>

<span style="font-size: 14px;">Even the best case ($z=0$) attenuates the gradient to 25%. At $z=2.7$, the gradient is reduced to 5.9%. These attenuations compound catastrophically over multiple layers.</span>

### <span style="font-size: 14px;">Step 4: Comparison with Tanh</span>

<span style="font-size: 14px;">The tanh gradient factors $\tanh'(z) = 1 - \tanh^2(z)$ are listed below.</span>

* <span style="font-size: 14px;">$\tanh'(-2.0) \approx 0.071$, $\tanh'(-0.5) \approx 0.786$, $\tanh'(0.0) = 1.000$, $\tanh'(0.3) \approx 0.915$</span>
* <span style="font-size: 14px;">$\tanh'(1.5) \approx 0.181$, $\tanh'(-1.0) \approx 0.420$, $\tanh'(2.7) \approx 0.018$, $\tanh'(0.1) \approx 0.990$</span>

<span style="font-size: 14px;">The tanh factor reaches 1.0 at $z=0$ but drops to 0.018 at $z=2.7$. ReLU gives exactly 1.0 for all positive inputs regardless of magnitude, so $f'(100) = f'(0.001) = 1$.</span>

---

## <span style="font-size: 16px;">Variants and Modern Context</span>

### <span style="font-size: 14px;">Leaky ReLU</span>

$$
f(x) = \begin{cases} x & \text{if } x > 0 \\ \alpha x & \text{if } x \leq 0 \end{cases}
$$

<span style="font-size: 14px;">A typical value is $\alpha = 0.01$. The small negative slope ensures that every neuron always has a non-zero gradient, which prevents complete "death." Leaky ReLU was proposed by Maas et al. (2013) and is popular in GANs.</span>

### <span style="font-size: 14px;">Parametric ReLU (PReLU)</span>

$$
f(x) = \begin{cases} x & \text{if } x > 0 \\ \alpha_i x & \text{if } x \leq 0 \end{cases}
$$

<span style="font-size: 14px;">He et al. (2015) made $\alpha_i$ a learnable per-channel parameter. Combined with He (Kaiming) initialization, which accounts for the variance properties of ReLU, PReLU surpassed the reported human-level error on ImageNet classification. Learned $\alpha$ values typically converge to small positive numbers.</span>

### <span style="font-size: 14px;">Exponential Linear Unit (ELU)</span>

$$
f(x) = \begin{cases} x & \text{if } x > 0 \\ \alpha(e^x - 1) & \text{if } x \leq 0 \end{cases}
$$

<span style="font-size: 14px;">Clevert et al. (2016) proposed ELU, typically with $\alpha = 1.0$. It produces negative outputs, which pushes the mean activation closer to zero, and it saturates to $-\alpha$ for large negative inputs. It costs more than ReLU because of the exponential, and its practical benefits are often marginal.</span>

### <span style="font-size: 14px;">GELU (Gaussian Error Linear Unit)</span>

$$
f(x) = x \cdot \Phi(x) = x \cdot \frac{1}{2}\left[1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right]
$$

<span style="font-size: 14px;">Hendrycks and Gimpel (2016) proposed GELU, a smooth version of ReLU that scales each input by the probability that a standard normal variable is less than that input. It is used in BERT, GPT-2, GPT-3, and most modern transformers.</span>

### <span style="font-size: 14px;">Swish / SiLU (Sigmoid Linear Unit)</span>

$$
f(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}
$$

<span style="font-size: 14px;">Ramachandran et al. (2017) at Google Brain proposed Swish, which is smooth, non-monotonic and unbounded above. In their experiments it matched or outperformed ReLU on several deep architectures, and it is used in EfficientNet. It behaves much like GELU in practice.</span>

### <span style="font-size: 14px;">Why ReLU Remains Dominant</span>

* <span style="font-size: 14px;">**Simplicity.** ReLU is trivial to implement and has no hyperparameters.</span>
* <span style="font-size: 14px;">**Efficiency.** ReLU needs a single comparison per element, while the smooth variants need exponentials or error functions.</span>
* <span style="font-size: 14px;">**Well-understood initialization.** He initialization is specifically designed and validated for ReLU.</span>
* <span style="font-size: 14px;">**Robustness.** ReLU rarely fails catastrophically and performs strongly across tasks and architectures.</span>

---

## <span style="font-size: 16px;">Pitfalls</span>

### <span style="font-size: 14px;">The Dying ReLU Problem</span>

<span style="font-size: 14px;">A neuron "dies" when its weights evolve such that $z = \mathbf{w}^T \mathbf{x} + b < 0$ for all training inputs. Its output and gradient are then permanently zero, so the neuron never recovers. This is most likely with high learning rates or a negative bias initialization. It can be mitigated with a zero or small positive bias initialization, moderate learning rates, or a variant such as Leaky ReLU, PReLU or ELU.</span>

### <span style="font-size: 14px;">Non-Zero-Centered Outputs</span>

<span style="font-size: 14px;">ReLU outputs are always $\geq 0$, so all inputs to the next layer are positive. This forces all weight gradients for that neuron to share the same sign, constraining optimization to zig-zag paths in weight space. Batch normalization largely mitigates this by re-centering activations.</span>

### <span style="font-size: 14px;">Non-Differentiability at Zero</span>

<span style="font-size: 14px;">ReLU has a kink at $x = 0$. In practice this causes no trouble, because a pre-activation of exactly $0.0$ is rare in floating point and most implementations, including $\texttt{torch.relu}$ in PyTorch, set $f'(0) = 0$. ReLU networks converge under standard conditions despite the kink.</span>

### <span style="font-size: 14px;">Unbounded Activations</span>

<span style="font-size: 14px;">Unlike sigmoid (0 to 1) or tanh (-1 to 1), ReLU has no upper bound. Activations can grow large, risking numerical overflow and unstable gradients. Batch normalization, layer normalization, and weight decay are important companions. In AlexNet, LRN served this role.</span>

### <span style="font-size: 14px;">Effect on Batch Statistics</span>

<span style="font-size: 14px;">ReLU zeros about 50% of zero-centered inputs, which shifts the mean upward and reduces the variance. He initialization compensates by scaling weights by $\sqrt{2/n}$ instead of $\sqrt{1/n}$. If batch norm is applied before ReLU, a standard normal input to ReLU becomes a rectified normal distribution, with mean $\approx 0.40$ and variance $\approx 0.34$. The ordering of batch norm and ReLU remains a subject of practical consideration.</span>

### <span style="font-size: 14px;">Sensitivity to Weight Initialization</span>

<span style="font-size: 14px;">ReLU behavior depends on the sign of pre-activations, making initialization critical. He initialization (variance $2/n$) keeps activation variance constant across layers. Xavier (Glorot) initialization (variance $1/n$), designed for sigmoid and tanh, causes the variance to halve at each ReLU layer, which leads to vanishing activations in deep networks. Wrong initialization can cause complete training failure.</span>

---