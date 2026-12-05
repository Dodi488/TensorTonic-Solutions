# <span style="font-size: 20px;">Complete VGG-16</span>

<span style="font-size: 14px;">The complete VGG-16 network is an end-to-end image classification model. It takes an image tensor and produces one raw score per class, called a logit, by composing two stages, a feature extractor built from convolutional blocks and a classifier built from fully connected layers. A config list drives the architecture, so the same code is reusable for VGG-11 through VGG-19.</span>

<span style="font-size: 14px;">This is the capstone of the VGGNet architecture. Every component studied in isolation (convolution blocks, max pooling, feature extraction, and the classifier head) is assembled here into a single model that maps pixels to predictions.</span>

---

## <span style="font-size: 16px;">What It Is / What It Does</span>

<span style="font-size: 14px;">VGG-16 is a convolutional neural network for image classification. Given an input image tensor of shape $(B, 224, 224, 3)$ in the NHWC layout (batch, height, width, channels) that this problem uses, it outputs a logits tensor of shape $(B, 1000)$ with one score for each of the 1000 ImageNet classes. The pipeline has two stages.</span>

* <span style="font-size: 14px;">**Feature extraction** passes the input image through 5 convolutional blocks. Each block applies a sequence of $3 \times 3$ convolutions, each followed by ReLU (which replaces negative values with zero), and ends with $2 \times 2$ max pooling. Height and width halve at each block while the channel depth grows as $64 \to 128 \to 256 \to 512 \to 512$.</span>
* <span style="font-size: 14px;">**Classification** flattens the feature map into one vector per image and passes it through 3 fully connected (FC) layers. The first two FC layers have 4096 units with ReLU and, during training, dropout. The final FC layer projects to 1000 classes.</span>

<span style="font-size: 14px;">The output is raw logits, with no softmax applied. Cross-entropy loss applies log-softmax internally for numerical stability during training.</span>

---

## <span style="font-size: 16px;">Key Equations</span>

<span style="font-size: 14px;">The first stage is the feature extraction.</span>

$$
\text{features} = \text{vgg\_features}(x, \text{config}, \text{kernels}, \text{biases})
$$

<span style="font-size: 14px;">Here, $x \in \mathbb{R}^{B \times 224 \times 224 \times 3}$ is the input image batch, config is the layer specification list, kernels and biases hold one pair per convolution, and $\text{features} \in \mathbb{R}^{B \times 7 \times 7 \times 512}$.</span>

<span style="font-size: 14px;">The second stage is the classification of the flattened features $f = \text{flatten}(\text{features})$.</span>

$$
h_1 = \mathrm{ReLU}(f W_1 + b_1), \qquad h_2 = \mathrm{ReLU}(h_1 W_2 + b_2), \qquad \text{logits} = h_2 W_3 + b_3
$$

<span style="font-size: 14px;">Here, $f \in \mathbb{R}^{B \times 25088}$, the hidden vectors $h_1$ and $h_2$ have 4096 entries per image, and $\text{logits} \in \mathbb{R}^{B \times 1000}$. Every weight matrix multiplies from the right, and the last layer has no activation.</span>

<span style="font-size: 14px;">The full forward pass composes the two stages.</span>

$$
\text{logits} = \text{vgg\_classifier}(\text{flatten}(\text{vgg\_features}(x, \text{config}, \text{kernels}, \text{biases})))
$$

<span style="font-size: 14px;">The flatten operation reshapes the 4D feature tensor $(B, 7, 7, 512)$ into a 2D matrix $(B, 25088)$, where $25088 = 7 \times 7 \times 512$. This bridges the convolutional and fully connected stages. With NHWC features the flattened vector runs over height first, then width, then channels, and the rows of $W_1$ follow the same order.</span>

---

## <span style="font-size: 16px;">The Two-Stage Design</span>

<span style="font-size: 14px;">VGG cleanly separates feature extraction from classification. This reflects a design principle that proved enormously influential.</span>

<span style="font-size: 14px;">The convolutional blocks have three properties.</span>

* <span style="font-size: 14px;">They process the spatial structure of the image through local receptive fields.</span>
* <span style="font-size: 14px;">They are translation-equivariant, which means that shifting the input shifts the feature maps by the same amount.</span>
* <span style="font-size: 14px;">They are parameter-efficient, because a $3 \times 3 \times C_{\text{in}} \times C_{\text{out}}$ kernel is reused at every spatial position.</span>

<span style="font-size: 14px;">The fully connected layers behave differently.</span>

* <span style="font-size: 14px;">They take the fixed-size flattened feature vector and map it to class scores.</span>
* <span style="font-size: 14px;">They are not spatially aware, because every input element connects to every output element.</span>
* <span style="font-size: 14px;">Dropout between the FC layers provides regularization against overfitting during training.</span>

<span style="font-size: 14px;">This clean separation means you can replace the classifier for transfer learning while keeping the feature extractor frozen. You can also discard the classifier entirely and use the feature maps for detection, segmentation, or style transfer.</span>

---

## <span style="font-size: 16px;">VGG-16 Architecture</span>

<span style="font-size: 14px;">The "16" in VGG-16 counts the number of weight layers, which are 13 convolutional layers plus 3 fully connected layers. Activation functions, pooling layers, and dropout do not count because they have no learned weights.</span>

<span style="font-size: 14px;">The 5 convolutional blocks are listed below with their output shapes in NHWC layout.</span>

* <span style="font-size: 14px;">Block 1 has 2 convolutions with 64 filters and outputs $(B, 112, 112, 64)$ after pooling.</span>
* <span style="font-size: 14px;">Block 2 has 2 convolutions with 128 filters and outputs $(B, 56, 56, 128)$ after pooling.</span>
* <span style="font-size: 14px;">Block 3 has 3 convolutions with 256 filters and outputs $(B, 28, 28, 256)$ after pooling.</span>
* <span style="font-size: 14px;">Block 4 has 3 convolutions with 512 filters and outputs $(B, 14, 14, 512)$ after pooling.</span>
* <span style="font-size: 14px;">Block 5 has 3 convolutions with 512 filters and outputs $(B, 7, 7, 512)$ after pooling.</span>

<span style="font-size: 14px;">The 3 fully connected layers follow.</span>

* <span style="font-size: 14px;">FC1 maps $25088 \to 4096$, followed by ReLU and Dropout(0.5).</span>
* <span style="font-size: 14px;">FC2 maps $4096 \to 4096$, followed by ReLU and Dropout(0.5).</span>
* <span style="font-size: 14px;">FC3 maps $4096 \to 1000$ with no activation.</span>

<span style="font-size: 14px;">The names VGG-11, VGG-13, VGG-16, and VGG-19 always count weight layers only. All variants share the same classifier, and they differ only in how many convolutions appear within each block.</span>

---

## <span style="font-size: 16px;">The Config-Driven Approach</span>

<span style="font-size: 14px;">A key insight in the VGG paper is that the entire family of networks can be built from a single config list. For VGG-16 (configuration D in the paper), the config is</span>

$$
\text{config} = [64, 64, \text{M}, 128, 128, \text{M}, 256, 256, 256, \text{M}, 512, 512, 512, \text{M}, 512, 512, 512, \text{M}]
$$

<span style="font-size: 14px;">The rules are simple.</span>

* <span style="font-size: 14px;">An integer $n$ adds a convolution with $n$ output channels, a $3 \times 3$ kernel, and padding 1, followed by ReLU.</span>
* <span style="font-size: 14px;">The letter M adds a $2 \times 2$ max pooling layer with stride 2, which halves height and width.</span>

<span style="font-size: 14px;">The same feature extractor function handles every variant.</span>

* <span style="font-size: 14px;">VGG-11 (config A) uses $[64, \text{M}, 128, \text{M}, 256, 256, \text{M}, 512, 512, \text{M}, 512, 512, \text{M}]$, which has 8 convolutions.</span>
* <span style="font-size: 14px;">VGG-13 (config B) uses $[64, 64, \text{M}, 128, 128, \text{M}, 256, 256, \text{M}, 512, 512, \text{M}, 512, 512, \text{M}]$, which has 10 convolutions.</span>
* <span style="font-size: 14px;">VGG-16 (config D) has the 13 convolutions shown above.</span>
* <span style="font-size: 14px;">VGG-19 (config E) adds a 4th convolution in blocks 3, 4, and 5, for 16 convolutions in total.</span>

<span style="font-size: 14px;">The classifier is identical for all variants because all configs produce the same $7 \times 7 \times 512$ output. An M entry has no weights, so a loop over the config needs a separate position in the kernels list that advances only on integer entries.</span>

---

## <span style="font-size: 16px;">Parameter Count</span>

<span style="font-size: 14px;">VGG-16 has approximately 138 million parameters. The distribution between the two stages is dramatically uneven.</span>

<span style="font-size: 14px;">The convolutional layers hold about 14.7M weights.</span>

* <span style="font-size: 14px;">Block 1 has $3 \times 3 \times 3 \times 64 + 3 \times 3 \times 64 \times 64 = 38{,}592$ weights.</span>
* <span style="font-size: 14px;">Block 2 has $3 \times 3 \times 64 \times 128 + 3 \times 3 \times 128 \times 128 = 221{,}184$ weights.</span>
* <span style="font-size: 14px;">Blocks 3 to 5 scale up with channel depth and hold about 14.45M weights together.</span>

<span style="font-size: 14px;">The fully connected layers hold about 123.6M weights.</span>

* <span style="font-size: 14px;">FC1 has $25{,}088 \times 4{,}096 \approx 102.8\text{M}$ weights.</span>
* <span style="font-size: 14px;">FC2 has $4{,}096 \times 4{,}096 \approx 16.8\text{M}$ weights.</span>
* <span style="font-size: 14px;">FC3 has $4{,}096 \times 1{,}000 \approx 4.1\text{M}$ weights.</span>

<span style="font-size: 14px;">The FC layers contain about 89% of all parameters, with FC1 alone holding 74% of the total. This is why later architectures (GoogLeNet, ResNet) replaced the large hidden FC layers with global average pooling, which removes the massive FC1 layer entirely. VGG's parameter inefficiency was a key motivation for subsequent architectural innovations.</span>

---

## <span style="font-size: 16px;">Paper Context</span>

<span style="font-size: 14px;">VGGNet was introduced by Karen Simonyan and Andrew Zisserman of the Visual Geometry Group at Oxford in their 2014 paper "Very Deep Convolutional Networks for Large-Scale Image Recognition." The network was the runner-up in ILSVRC-2014 classification (behind GoogLeNet) and won the localization task.</span>

<span style="font-size: 14px;">The central finding of the paper is that depth matters. The paper systematically evaluated networks from 11 to 19 layers, all built from $3 \times 3$ convolutions. This departed from AlexNet (2012), which used larger $11 \times 11$ and $5 \times 5$ filters. Simonyan and Zisserman showed that stacking two $3 \times 3$ convolutions achieves the same receptive field as one $5 \times 5$ convolution with fewer parameters ($2 \times 9C^2 = 18C^2$ compared with $25C^2$) and an extra nonlinearity.</span>

<span style="font-size: 14px;">As the paper states, "In spite of a large number of parameters (144 million for VGG-19), these networks require few epochs to converge." The authors attributed this to the implicit regularization provided by greater depth and smaller filter sizes.</span>

<span style="font-size: 14px;">Pre-trained VGG weights became a standard tool in computer vision. Before large-scale pre-training with ImageNet-21k or self-supervised methods, VGG-16 pre-trained on ImageNet was the default feature extractor for transfer learning.</span>

---

## <span style="font-size: 16px;">Spatial Dimension Trace</span>

<span style="font-size: 14px;">Trace an input of shape $(1, 224, 224, 3)$ through the full VGG-16. The feature extraction stage comes first.</span>

* <span style="font-size: 14px;">The input has shape $(1, 224, 224, 3)$.</span>
* <span style="font-size: 14px;">The block 1 convolutions map 3 to 64 channels, and padding preserves height and width, which gives $(1, 224, 224, 64)$. Max pooling gives $(1, 112, 112, 64)$.</span>
* <span style="font-size: 14px;">The block 2 convolutions map 64 to 128 channels, which gives $(1, 112, 112, 128)$. Max pooling gives $(1, 56, 56, 128)$.</span>
* <span style="font-size: 14px;">The block 3 convolutions map 128 to 256 channels, which gives $(1, 56, 56, 256)$. Max pooling gives $(1, 28, 28, 256)$.</span>
* <span style="font-size: 14px;">The block 4 convolutions map 256 to 512 channels, which gives $(1, 28, 28, 512)$. Max pooling gives $(1, 14, 14, 512)$.</span>
* <span style="font-size: 14px;">The block 5 convolutions keep 512 channels, which gives $(1, 14, 14, 512)$. Max pooling gives $(1, 7, 7, 512)$.</span>

<span style="font-size: 14px;">Flattening turns $(1, 7, 7, 512)$ into $(1, 25088)$. The classifier stage follows.</span>

* <span style="font-size: 14px;">FC1 with ReLU and dropout maps $(1, 25088)$ to $(1, 4096)$.</span>
* <span style="font-size: 14px;">FC2 with ReLU and dropout maps $(1, 4096)$ to $(1, 4096)$.</span>
* <span style="font-size: 14px;">FC3 maps $(1, 4096)$ to $(1, 1000)$.</span>

<span style="font-size: 14px;">The spatial dimensions follow a clean halving pattern, $224 \to 112 \to 56 \to 28 \to 14 \to 7$. Each max pool divides by 2, and the final $7 \times 7$ comes from $224 / 2^5 = 7$. This is why VGG requires a $224 \times 224$ input. The 5 pooling layers produce a $7 \times 7$ grid that yields $7 \times 7 \times 512 = 25{,}088$ features, which matches the input width of FC1.</span>

---

## <span style="font-size: 16px;">The Compact Network in This Problem</span>

<span style="font-size: 14px;">This problem keeps the two stages and shrinks every size, so that the numbers can be followed by hand. The config, the kernels, the biases, and the classifier weights are all supplied. Tensors use the NHWC layout $(B, H, W, C)$, and a kernel has shape $(k, k, C_{\mathrm{in}}, C_{\mathrm{out}})$ with an odd $k$ that can differ from kernel to kernel. Every convolution is a cross-correlation (the kernel is not flipped) with stride 1 and zero padding of $\lfloor k/2 \rfloor$, followed by its bias and ReLU. Dropout is a training-time operation and is left out.</span>

$$
\mathrm{Conv}(X)_{b,i,j,:} = \mathrm{ReLU}\left(\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} \bar{X}_{b,\,i+u,\,j+v,\,:}\,K_{u,v,:,:} + c\right), \qquad \mathrm{Pool}(X)_{b,i,j,c} = \max_{r,s \in \{0,1\}} X_{b,\,2i+r,\,2j+s,\,c}
$$

<span style="font-size: 14px;">Here, $\bar{X}$ is $X$ padded with zeros, $K$ is the kernel, and $c$ is its bias. PyTorch's F.conv2d and F.max_pool2d expect the NCHW layout, and F.conv2d expects kernels with shape $(C_{\mathrm{out}}, C_{\mathrm{in}}, k, k)$. An implementation therefore permutes the input with x.permute(0, 3, 1, 2), the kernel with kernel.permute(3, 2, 0, 1), and the result back with permute(0, 2, 3, 1). F.conv2d computes a cross-correlation, which matches the convolution used here.</span>

<span style="font-size: 14px;">As a first example, take the $2 \times 2$ image $x = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$ with one channel, config [1, M], a $1 \times 1$ kernel equal to 1, and a zero bias. The convolution leaves the image unchanged and max pooling keeps 4. With $W_1 = 0.5$ and $b_1 = 0$ the first hidden value is $\mathrm{ReLU}(0.5 \cdot 4) = 2$, and with $W_2 = 2$ and $b_2 = -1$ the second is $\mathrm{ReLU}(2 \cdot 2 - 1) = 3$. With $W_3 = [0.3, -0.2]$ and $b_3 = [0.1, 0]$ the logits are $(1.0, -0.6)$. The negative logit stays negative because the last layer has no activation.</span>

<span style="font-size: 14px;">The flatten order matters as soon as the features have more than one channel and more than one spatial position. Suppose the feature extractor returns the features below for one image, with shape $(1, 2, 2, 2)$, where each inner pair holds the two channels of one pixel.</span>

$$
\text{features} = \big[\,[(0,\ 0),\ (1.5,\ 0)],\ [(0,\ 2.5),\ (5,\ 0)]\,\big]
$$

<span style="font-size: 14px;">Flattening the NHWC tensor visits the pixels row by row and reads both channels of each pixel, which gives $f = [0, 0, 1.5, 0, 0, 2.5, 5, 0]$. This is the order the classifier weights expect, and with the weights of the second example of this problem it leads to the logits $(5.125, -2.0625)$. Flattening an NCHW copy of the same features reads all of channel 0 first and gives $[0, 1.5, 0, 5, 0, 0, 2.5, 0]$, and the same weights then return $(4.0, -1.5)$.</span>

---

## <span style="font-size: 16px;">VGG's Legacy</span>

<span style="font-size: 14px;">Despite being superseded by ResNet (2015) for classification accuracy, VGG remains one of the most influential networks in deep learning. Its impact extends well beyond classification.</span>

* <span style="font-size: 14px;">VGG was the standard transfer learning backbone. Its features were the default starting point for object detection (Fast R-CNN, Faster R-CNN) and semantic segmentation (FCN) before ResNet, and the two-stage design made it easy to extract features at different spatial resolutions.</span>
* <span style="font-size: 14px;">Neural style transfer was built on VGG. Gatys et al. (2015) used VGG feature maps at different layers to capture content (deeper layers) and style (Gram matrices of earlier layers), and the uniform $3 \times 3$ architecture produces hierarchical features well suited for this decomposition.</span>
* <span style="font-size: 14px;">Perceptual loss also relies on VGG. Johnson et al. (2016) replaced pixel-wise loss with a loss in VGG feature space for super-resolution and style transfer, which compares VGG representations of generated and target images and produces more natural results than pixel-wise mean squared error.</span>
* <span style="font-size: 14px;">VGG is a common teaching tool. Its simplicity ($3 \times 3$ convolutions, max pooling, and FC layers, with no skip connections, no batch normalization, and no inception modules) makes it ideal for understanding how deep convolutional networks work.</span>

<span style="font-size: 14px;">VGG was superseded because its massive FC layers waste parameters and because, without skip connections, training beyond 19 layers suffers from vanishing gradients. ResNet solved both problems. VGG's design philosophy of simple building blocks, systematic depth scaling, and small filters everywhere directly informed the architectures that followed.</span>

---

## <span style="font-size: 16px;">Pitfalls</span>

### <span style="font-size: 14px;">1. Using the wrong config for the variant</span>

<span style="font-size: 14px;">VGG-16 uses config D, which is $[64, 64, \text{M}, 128, 128, \text{M}, 256, 256, 256, \text{M}, 512, 512, 512, \text{M}, 512, 512, 512, \text{M}]$. A common mistake is using config E (VGG-19), which has 4 convolutions in blocks 3 to 5 instead of 3. If you load VGG-16 pre-trained weights into a VGG-19 architecture, the weight shapes do not line up with the layers.</span>

### <span style="font-size: 14px;">2. Flattening in the wrong order</span>

<span style="font-size: 14px;">The feature extractor outputs a 4D tensor and the classifier expects a 2D tensor, so you must flatten between the two stages with features.reshape(B, -1) or features.flatten(1). In this problem the features are NHWC and must be flattened in that layout. Flattening while the tensor is still in the NCHW layout that F.conv2d returns keeps the shape correct and reorders the values, so the code runs and the logits are wrong.</span>

### <span style="font-size: 14px;">3. Misaligned weights</span>

<span style="font-size: 14px;">The kernels are consumed in order, one per integer entry of the config. A loop that uses the position in the config as the kernel index skips a kernel after every M entry, and a loop that reuses the first kernel fails as soon as the channel counts change. The same problem appears when pre-trained weights are loaded into a network whose layers were built in a different order than the reference implementation.</span>

### <span style="font-size: 14px;">4. Applying softmax in the forward pass</span>

<span style="font-size: 14px;">The model should output raw logits and leave probabilities to the loss or to the caller. If you apply softmax in the forward pass and then use nn.CrossEntropyLoss (which applies log-softmax internally), the softmax is applied twice, the gradients become very small, and the model fails to learn. With the first example above, a softmax would turn the logits $(1.0, -0.6)$ into $(0.832, 0.168)$, and a ReLU would turn them into $(1.0, 0)$.</span>

### <span style="font-size: 14px;">5. Incorrect input dimensions</span>

<span style="font-size: 14px;">VGG-16 expects a $224 \times 224$ input. With 5 max pooling layers of stride 2, an input side that is not divisible by $2^5 = 32$ reaches one of the pooling layers with an odd size, and this problem requires an even height and width at every M entry. A $256 \times 256$ image is divisible by 32 and still fails, because it produces $8 \times 8 \times 512 = 32{,}768$ features instead of 25,088, which causes a dimension mismatch at FC1.</span>

### <span style="font-size: 14px;">6. Mixing up the kernel layout</span>

<span style="font-size: 14px;">The kernels here have shape $(k, k, C_{\mathrm{in}}, C_{\mathrm{out}})$, and F.conv2d needs $(C_{\mathrm{out}}, C_{\mathrm{in}}, k, k)$. Passing the kernel without a permute, or permuting it with the two spatial axes swapped, either fails on shape or silently transposes every $3 \times 3$ kernel.</span>

---
