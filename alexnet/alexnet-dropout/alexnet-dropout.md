# <span style="font-size: 20px;">Dropout Regularization</span>

<span style="font-size: 14px;">Dropout randomly deactivates neurons during training, forcing a network to learn redundant, generalizable representations. It was introduced by Hinton et al. (2012) and popularized by AlexNet (Krizhevsky, Sutskever, and Hinton, 2012), where it helped a network with about 60 million parameters win the 2012 ILSVRC without severe overfitting.</span>

---

## <span style="font-size: 16px;">What It Is / What It Does</span>

<span style="font-size: 14px;">At each training iteration, every neuron in a dropout-enabled layer has probability $p$ of being "dropped out" (output set to zero). The surviving neurons (probability $1 - p$) carry the full load. A different random subset is active at each step.</span>

<span style="font-size: 14px;">Dropout prevents overfitting by breaking co-adaptations among neurons. Each neuron must learn independently useful features rather than relying on specific partners, producing more robust representations.</span>

<span style="font-size: 14px;">During inference, which this problem calls evaluation mode, dropout is disabled and all neurons are active. With inverted dropout (the modern standard, and the form this problem uses), no test-time scaling is needed.</span>

---

## <span style="font-size: 16px;">Key Equations</span>

### <span style="font-size: 14px;">Training Mode (Inverted Dropout)</span>

<span style="font-size: 14px;">For a layer with input vector $\mathbf{h}$, sample a binary mask:</span>

$$
m_i \sim \text{Bernoulli}(1 - p)
$$

<span style="font-size: 14px;">Each $m_i$ is 1 with probability $(1 - p)$ and 0 with probability $p$. Apply the mask and scale:</span>

$$
\tilde{\mathbf{h}} = \frac{\mathbf{m} \odot \mathbf{h}}{1 - p}
$$

<span style="font-size: 14px;">where $\odot$ is the element-wise (Hadamard) product. In this problem the mask is not sampled inside the function. It is supplied as a tensor with the shape and dtype of the input, so the result is reproducible and can be checked exactly.</span>

### <span style="font-size: 14px;">Inference Mode</span>

<span style="font-size: 14px;">No dropout is applied, the mask and $p$ are ignored, and the output is the identity:</span>

$$
\tilde{\mathbf{h}} = \mathbf{h}
$$

### <span style="font-size: 14px;">Expected Value Proof (Inverted Scaling Preserves Expectations)</span>

$$
\mathbb{E}[\tilde{h}_i] = \mathbb{E}\left[\frac{m_i \cdot h_i}{1 - p}\right] = \frac{h_i}{1 - p} \cdot \mathbb{E}[m_i]
$$

<span style="font-size: 14px;">Since $m_i \sim \text{Bernoulli}(1 - p)$, $\mathbb{E}[m_i] = 1 - p$:</span>

$$
\mathbb{E}[\tilde{h}_i] = \frac{h_i}{1 - p} \cdot (1 - p) = h_i
$$

<span style="font-size: 14px;">The expected training output equals the inference output, so no test-time modification is needed.</span>

---

## <span style="font-size: 16px;">Mechanics / How It Works</span>

### <span style="font-size: 14px;">Training Phase (Step-by-Step)</span>

* <span style="font-size: 14px;">**Step 1 generates the mask.** Sample $n$ independent values from $\text{Bernoulli}(1 - p)$, producing the binary vector $\mathbf{m} \in \{0, 1\}^n$.</span>

* <span style="font-size: 14px;">**Step 2 applies the mask.** Multiply $\mathbf{h} \odot \mathbf{m}$ element-wise. Dropped neurons output zero and receive no gradient updates.</span>

* <span style="font-size: 14px;">**Step 3 scales the result.** Divide by $(1 - p)$ so the expected output magnitude stays consistent.</span>

* <span style="font-size: 14px;">**Step 4 is the forward pass.** The scaled, masked output $\tilde{\mathbf{h}}$ passes to the next layer.</span>

* <span style="font-size: 14px;">**Step 5 is the backward pass.** Gradients flow only through kept neurons ($m_i = 1$). Dropped neurons get zero gradient.</span>

* <span style="font-size: 14px;">**Step 6 draws a new mask.** A fresh random mask is generated each iteration, ensuring all weights are trained over time.</span>

### <span style="font-size: 14px;">Inference Phase</span>

<span style="font-size: 14px;">Dropout is fully disabled. All neurons participate with no masking or scaling. Inverted dropout already corrected the scale during training, so inference matches a standard network.</span>

### <span style="font-size: 14px;">Training vs. Inference Summary</span>

* <span style="font-size: 14px;">**In training**, a random mask is drawn per iteration, the dropped activations are zeroed, the kept activations are scaled by $\frac{1}{1-p}$, and gradients flow only through the surviving neurons.</span>
* <span style="font-size: 14px;">**In inference**, there is no mask and no scaling, and all neurons are active.</span>
* <span style="font-size: 14px;">**The mode is set explicitly.** The model must be switched between training and evaluation mode by the caller, and forgetting this is one of the most common dropout bugs.</span>

---

## <span style="font-size: 16px;">Paper Context / Design Decisions</span>

<span style="font-size: 14px;">AlexNet (Krizhevsky, Sutskever, and Hinton, 2012) contained about 60M parameters across five convolutional (conv) layers and three fully connected (FC) layers, trained on about 1.2M images. Overfitting was a serious concern at this scale.</span>

### <span style="font-size: 14px;">Why They Used Dropout</span>

<span style="font-size: 14px;">The authors state that "Without dropout, our network exhibits substantial overfitting. Dropout roughly doubles the number of iterations required to converge." Even with data augmentation and weight decay, the network could not generalize without it.</span>

### <span style="font-size: 14px;">Where Dropout Was Applied</span>

<span style="font-size: 14px;">Dropout was applied only to the first two fully connected layers, FC6 and FC7, which held more than 54M of the 60M total parameters (about 37.7M weights in FC6 and about 16.8M in FC7). Conv layers had far fewer parameters due to weight sharing and were less prone to overfitting.</span>

### <span style="font-size: 14px;">The Dropout Rate</span>

<span style="font-size: 14px;">The paper uses $p = 0.5$, giving each neuron a 50% chance of being zeroed. Among all subnetwork sizes, the size $n/2$ has the most distinct subnetworks, because $\binom{n}{k}$ is largest at $k = n/2$, and $p = 0.5$ remains a common FC layer default.</span>

### <span style="font-size: 14px;">The Convergence Tradeoff</span>

<span style="font-size: 14px;">Dropout roughly doubled the number of training iterations, since each neuron receives updates about 50% of the time. Despite this, AlexNet achieved 15.3% top-5 error, compared with 26.2% for the runner-up.</span>

### <span style="font-size: 14px;">Other Regularization in AlexNet</span>

<span style="font-size: 14px;">AlexNet also used data augmentation (random crops, flips, PCA color jitter) and L2 weight decay (0.0005). Even with both, the network overfit without dropout.</span>

---

## <span style="font-size: 16px;">Why Dropout Works as Regularization</span>

### <span style="font-size: 14px;">Ensemble Interpretation</span>

<span style="font-size: 14px;">A layer with $n$ neurons implicitly defines $2^n$ subnetworks. Each mini-batch trains a different one. At inference, using all neurons approximates the geometric mean of all subnetworks' predictions. For FC6 (4096 neurons), this is $2^{4096}$ implicit subnetworks.</span>

### <span style="font-size: 14px;">Prevention of Co-adaptation</span>

<span style="font-size: 14px;">Without dropout, neurons form brittle co-dependencies that fit training artifacts but fail to generalize. Making each neuron's presence unreliable forces individually useful features and distributed representations.</span>

### <span style="font-size: 14px;">Connection to Bayesian Model Averaging</span>

<span style="font-size: 14px;">Gal and Ghahramani (2016) showed dropout before every weight layer approximates a deep Gaussian process. Test-time dropout (Monte Carlo dropout) approximates Bayesian inference. Standard inference uses the mean of this approximate posterior.</span>

### <span style="font-size: 14px;">Adding Noise as Regularization</span>

<span style="font-size: 14px;">Dropout injects multiplicative Bernoulli noise proportional to activation magnitude, providing signal-adaptive regularization distinct from additive Gaussian noise.</span>

### <span style="font-size: 14px;">Comparison with Other Regularization</span>

* <span style="font-size: 14px;">**L2 weight decay** is deterministic, acts on weights, and encourages small weights. Dropout is stochastic, acts on activations, and encourages redundancy. The two are complementary, and AlexNet used both.</span>

* <span style="font-size: 14px;">**Data augmentation** increases the effective dataset size and is specific to the domain. Dropout works at the level of the architecture and does not depend on the domain, so the two are complementary.</span>

* <span style="font-size: 14px;">**Batch normalization** (Ioffe and Szegedy, 2015) normalizes activations with mini-batch statistics, which has an implicit regularizing effect and can reduce the need for dropout.</span>

* <span style="font-size: 14px;">**Early stopping** limits capacity by cutting the optimization short. Dropout allows full training while constraining the representations.</span>

---

## <span style="font-size: 16px;">Standard vs. Inverted Dropout</span>

### <span style="font-size: 14px;">Standard (Vanilla) Dropout</span>

<span style="font-size: 14px;">The original formulation applies the mask without scaling during training:</span>

$$
\tilde{h}_i^{\text{train}} = m_i \cdot h_i \quad \text{where } m_i \sim \text{Bernoulli}(1-p)
$$

<span style="font-size: 14px;">To compensate, activations are scaled down at test time, which is the form the AlexNet paper describes, with all outputs multiplied by 0.5:</span>

$$
\tilde{h}_i^{\text{test}} = (1 - p) \cdot h_i
$$

### <span style="font-size: 14px;">Inverted Dropout</span>

<span style="font-size: 14px;">Inverted dropout moves the scaling to training time:</span>

$$
\tilde{h}_i^{\text{train}} = \frac{m_i \cdot h_i}{1 - p}
$$

<span style="font-size: 14px;">Inference needs no scaling: $\tilde{h}_i^{\text{test}} = h_i$.</span>

### <span style="font-size: 14px;">Mathematical Equivalence Proof</span>

<span style="font-size: 14px;">For standard dropout, the expected training output is</span>

$$
\mathbb{E}[\tilde{h}_i^{\text{train}}] = h_i \cdot (1-p) = \tilde{h}_i^{\text{test}}
$$

<span style="font-size: 14px;">For inverted dropout, the expected training output is</span>

$$
\mathbb{E}\left[\frac{m_i \cdot h_i}{1-p}\right] = \frac{h_i(1-p)}{1-p} = h_i = \tilde{h}_i^{\text{test}}
$$

<span style="font-size: 14px;">In both forms the expected training output equals the test output. The two conventions differ only by the constant factor $1 - p$, which the downstream weights absorb.</span>

### <span style="font-size: 14px;">Why Inverted Dropout Is Preferred</span>

* <span style="font-size: 14px;">**No test-time modification is needed.** The model can be deployed as it is, without knowing the dropout configuration.</span>
* <span style="font-size: 14px;">**It is flexible.** Changing dropout rates during training does not affect inference code.</span>
* <span style="font-size: 14px;">**It is the framework default.** PyTorch's nn.Dropout layer and the function torch.nn.functional.dropout both use inverted dropout, with p as the drop probability.</span>
* <span style="font-size: 14px;">**Checkpoints stay compatible.** Saved models can be loaded for inference without knowing the dropout rates used in training.</span>

---

## <span style="font-size: 16px;">Numerical Example</span>

### <span style="font-size: 14px;">Setup</span>

<span style="font-size: 14px;">Consider an FC layer with 8 neurons and $p = 0.5$ (the same as AlexNet). The input activations are</span>

$$
\mathbf{h} = [0.8, \; -0.3, \; 1.5, \; 0.0, \; -1.2, \; 0.6, \; 2.1, \; -0.9]
$$

### <span style="font-size: 14px;">Training Mode (Step-by-Step)</span>

<span style="font-size: 14px;">**Step 1** generates the mask from $\text{Bernoulli}(0.5)$:</span>

$$
\mathbf{m} = [1, \; 0, \; 1, \; 0, \; 1, \; 0, \; 1, \; 0]
$$

<span style="font-size: 14px;">Neurons at indices 0, 2, 4 and 6 survive, and indices 1, 3, 5 and 7 are dropped.</span>

<span style="font-size: 14px;">**Step 2** applies the mask element-wise:</span>

$$
\mathbf{m} \odot \mathbf{h} = [0.8, \; 0.0, \; 1.5, \; 0.0, \; -1.2, \; 0.0, \; 2.1, \; 0.0]
$$

<span style="font-size: 14px;">**Step 3** scales by $\frac{1}{1-p} = 2$:</span>

$$
\tilde{\mathbf{h}} = [1.6, \; 0.0, \; 3.0, \; 0.0, \; -2.4, \; 0.0, \; 4.2, \; 0.0]
$$

<span style="font-size: 14px;">As a check, the original activations sum to 2.6. This realization sums to 6.4, but over many random masks the expected sum is 2.6.</span>

### <span style="font-size: 14px;">Inference Mode (Same Input)</span>

$$
\tilde{\mathbf{h}} = \mathbf{h} = [0.8, \; -0.3, \; 1.5, \; 0.0, \; -1.2, \; 0.6, \; 2.1, \; -0.9]
$$

<span style="font-size: 14px;">All 8 neurons are active, with no mask and no scaling. The sum is 2.6, matching the expected training sum.</span>

### <span style="font-size: 14px;">Contrast with Standard Dropout on the Same Input</span>

<span style="font-size: 14px;">Standard dropout with the same mask gives $[0.8, 0.0, 1.5, 0.0, -1.2, 0.0, 2.1, 0.0]$ in training, with no scaling. At inference it scales every activation by $0.5$, which gives $[0.4, -0.15, 0.75, 0.0, -0.6, 0.3, 1.05, -0.45]$. Every value is half of its inverted-dropout counterpart, in training and at inference, and inverted dropout keeps the inference code free of any scaling.</span>

---

## <span style="font-size: 16px;">Dropout with a Supplied Mask in PyTorch</span>

<span style="font-size: 14px;">In this problem x and mask are PyTorch tensors with the same shape and dtype, p is a Python float, and training is a Python bool. The mask holds a 1 where a value is kept and a 0 where it is dropped. In training mode the result is the element-wise product of x and mask divided by $1 - p$. In evaluation mode the result equals x, and both the mask and $p$ are ignored, even when the mask contains zeros.</span>

### <span style="font-size: 14px;">A Case Where the Two Scale Factors Differ</span>

<span style="font-size: 14px;">Take $p = 0.25$, so the scale is $\frac{1}{0.75} \approx 1.333333$, with</span>

$$
x = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}, \qquad m = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}
$$

<span style="font-size: 14px;">The training output is</span>

$$
\frac{x \odot m}{1 - p} = \begin{bmatrix} 1.333333 & 0 \\ 4 & 5.333333 \end{bmatrix}
$$

<span style="font-size: 14px;">Dividing by $p$ would give 4, 12 and 16 in the kept positions, multiplying by $1 - p$ would give 0.75, 2.25 and 3, and leaving out the scale would give 1, 3 and 4. With the same inputs and training set to False, the output is the original matrix with the entries 1, 2, 3 and 4.</span>

### <span style="font-size: 14px;">Dtype and In-Place Operations</span>

<span style="font-size: 14px;">Multiplying or dividing a tensor by a Python float keeps the dtype of the tensor, so a float32 input gives a float32 output and a float64 input gives a float64 output. Operations whose names end in an underscore, such as mul_ and div_, and the operators *= and /= overwrite the tensor they are applied to. Applied to x or to the mask, they would change the caller's data, so the masked result should be built as a new tensor.</span>

<span style="font-size: 14px;">The built-in function torch.nn.functional.dropout uses the same scaling and returns its input unchanged in evaluation mode, but it samples its own mask on every call. It therefore cannot reproduce a result for a given mask, which is why this problem passes the mask in as an argument.</span>

---

## <span style="font-size: 16px;">Variants and Modern Context</span>

### <span style="font-size: 14px;">DropConnect (Wan et al., 2013)</span>

<span style="font-size: 14px;">DropConnect zeros individual weights rather than activations, $\mathbf{y} = (\mathbf{M} \odot \mathbf{W})\mathbf{x}$. It generalizes dropout, which corresponds to zeroing entire columns of $\mathbf{M}$, and it is finer-grained but more expensive.</span>

### <span style="font-size: 14px;">Spatial Dropout (Tompson et al., 2015)</span>

<span style="font-size: 14px;">Spatial dropout drops entire feature maps (channels) instead of individual elements. Standard element-wise dropout is less effective for conv layers because adjacent elements share overlapping receptive fields and can reconstruct dropped neighbors.</span>

### <span style="font-size: 14px;">DropBlock (Ghiasi et al., 2018)</span>

<span style="font-size: 14px;">DropBlock drops contiguous rectangular regions of a feature map. It is more effective than standard dropout for detection and segmentation, where spatial structure matters.</span>

### <span style="font-size: 14px;">Dropout in Transformers</span>

<span style="font-size: 14px;">The Transformer (Vaswani et al., 2017) uses dropout in several places:</span>

* <span style="font-size: 14px;">**Attention dropout** acts on the attention weights after softmax, so the model cannot rely too heavily on single token relationships.</span>
* <span style="font-size: 14px;">**Residual dropout** acts on sub-layer outputs before the residual addition.</span>
* <span style="font-size: 14px;">**Feed-forward dropout** acts between the two linear layers of the feed-forward block.</span>

<span style="font-size: 14px;">Typical rates are 0.1 to 0.2. Very large language models trained on massive datasets often reduce or remove dropout.</span>

### <span style="font-size: 14px;">Modern Usage Patterns</span>

<span style="font-size: 14px;">For CNNs, batch normalization has largely replaced dropout. For Transformers, dropout remains standard at low rates. Variants like DropEdge exist for GNNs. The core principle of structured stochastic noise for generalization remains widely applicable.</span>

---

## <span style="font-size: 16px;">Pitfalls</span>

### <span style="font-size: 14px;">Forgetting to Switch Between Train and Test Modes</span>

<span style="font-size: 14px;">This is the most common dropout bug. In PyTorch a model is switched with model.train() and model.eval(), and the function torch.nn.functional.dropout takes a training argument, like the function in this problem. Dropout left active at inference gives noisy, non-deterministic predictions, and dropout disabled during training removes the regularization. Both cases still produce outputs, which makes the bug hard to notice.</span>

### <span style="font-size: 14px;">Applying Dropout to Convolutional Layers Naively</span>

<span style="font-size: 14px;">Element-wise dropout on conv feature maps is less effective because spatially adjacent elements can reconstruct dropped neighbors. Spatial Dropout and DropBlock were designed for this case. AlexNet applied dropout only to its FC layers, which held most of its parameters.</span>

### <span style="font-size: 14px;">Incorrect Scaling Factor</span>

<span style="font-size: 14px;">The correct inverted scaling is $\frac{1}{1-p}$, and $\frac{1}{p}$ is wrong. With $p=0.5$ both equal 2, which hides the bug. With $p=0.3$ the correct factor is $\frac{1}{0.7} \approx 1.43$ and the wrong one is $\frac{1}{0.3} \approx 3.33$. Some libraries define $p$ as the keep probability and others as the drop probability. PyTorch and this problem use the drop probability.</span>

### <span style="font-size: 14px;">Dropout Rate Too High</span>

<span style="font-size: 14px;">At $p = 0.9$, only 10% of neurons survive with 10x scaling, causing extreme gradient noise. Common defaults are $p = 0.5$ for FC layers, $p = 0.2$ to $0.3$ near the input, and $p = 0.1$ for Transformers. If both training and validation performance are poor, $p$ may be too high.</span>

### <span style="font-size: 14px;">Interaction with Batch Normalization</span>

<span style="font-size: 14px;">Dropout's $\frac{1}{1-p}$ scaling shifts activation variance. Batch normalization (BN) records these shifted statistics during training, but at test time dropout is off, creating a "variance shift" mismatch. Common remedies are to place dropout after BN, to lower the dropout rate, or to remove dropout entirely when using BN.</span>

### <span style="font-size: 14px;">Dropout with Small Datasets</span>

<span style="font-size: 14px;">With very limited data, dropout noise can overwhelm the weak training signal. Data augmentation, transfer learning, or Bayesian methods may be more effective.</span>

### <span style="font-size: 14px;">Dropout During Fine-tuning</span>

<span style="font-size: 14px;">The optimal dropout rate for fine-tuning often differs from pretraining. Small datasets may need a higher $p$, and well-matched features may need a lower $p$, so the rate is best treated as a hyperparameter.</span>

---