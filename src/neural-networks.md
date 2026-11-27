# Part 2 · Neural networks

Stack logistic regressions, add a way to train the stack, then specialise the wiring for images and for sequences.

## Neural networks

A neural network is many logistic-regression units wired in layers, so that early layers build the features later layers need.

**Why it exists.** Linear models need a human to design features. XOR is the smallest proof: output 1 when exactly one of two inputs is 1. No single straight line separates those four points.

**The neuron.** A weighted sum followed by a non-linear function, called the activation. That is exactly logistic regression when the activation is sigmoid.

```latex
a = f(w^\top x + b) \qquad f \in \{\text{sigmoid},\ \tanh,\ \text{ReLU}(z) = \max(0, z)\}
```

**Why the non-linearity matters.** Stack two linear layers and you get another linear layer, because a matrix times a matrix is a matrix. The activation between them is what lets the network bend the boundary.

**Layers.** Input layer (the features), one or more hidden layers (learned features), output layer (sigmoid for yes/no, softmax for classes, nothing for a number). With one hidden layer and enough units, a network can approximate any continuous function. That is the universal approximation theorem; it says such weights exist, not that training will find them.

**Training: backpropagation.** The loss depends on the last layer, which depends on the one before, and so on. The chain rule from calculus turns that chain into gradients for every weight.

1. Forward pass: compute every layer's output and the loss.
2. Backward pass: starting from the loss, pass the error back layer by layer, multiplying by each layer's local derivative.
3. Update: every weight takes a gradient-descent step.

**Example.** XOR with 4 hidden units, written out by hand so the backward pass is visible.

```python
import numpy as np
X = np.array([[0,0],[0,1],[1,0],[1,1]], float)
Y = np.array([[0],[1],[1],[0]], float)

rng = np.random.default_rng(1)
W1, b1 = rng.normal(0, 1, (2, 4)), np.zeros(4)   # input -> hidden
W2, b2 = rng.normal(0, 1, (4, 1)), np.zeros(1)   # hidden -> output
sig = lambda z: 1 / (1 + np.exp(-z))

for _ in range(5000):
    h = np.tanh(X @ W1 + b1)          # forward: hidden layer
    p = sig(h @ W2 + b2)              # forward: output
    d2 = p - Y                        # backward: error at output
    d1 = (d2 @ W2.T) * (1 - h**2)     # backward: chain rule through tanh
    W2 -= 0.5 * h.T @ d2; b2 -= 0.5 * d2.sum(0)
    W1 -= 0.5 * X.T @ d1; b1 -= 0.5 * d1.sum(0)

print(p.round(2).ravel())             # [0. 1. 1. 0.]
```

The hidden layer has learned two intermediate features (roughly OR and AND), and the output combines them. Nobody designed those features.

**Failure modes.**

- Overfitting: the network memorises training data. Use more data, dropout, weight decay, early stopping.
- Bad initialisation: all-zero weights make every unit identical forever. Initialise randomly, scaled to layer size.
- Opaque: weights do not explain decisions. That matters under model-risk and fair-lending rules.

**When not to use it.** Small tabular datasets. Gradient-boosted trees usually match or beat a network there, train in seconds and are easier to explain.

## Deep neural networks

A deep network has many hidden layers, which lets it build features out of features, and it only became trainable once a handful of specific obstacles were removed.

**Why depth.** A face is made of eyes and a nose, which are made of curves, which are made of edges. A deep network mirrors that hierarchy: each layer composes the previous layer's features. A shallow network can represent the same function but may need exponentially more units.

**Why depth was hard, and what fixed it.**

| Obstacle | What goes wrong | Fix |
| --- | --- | --- |
| Vanishing gradients | Backprop multiplies many small derivatives; sigmoid's is at most 0.25, so after 20 layers the signal is near zero | ReLU activation, whose derivative is 1 for positive inputs |
| Exploding gradients | The same product grows without bound | Careful initialisation (He, Xavier), gradient clipping |
| Shifting layer inputs | Each layer's input distribution changes as earlier layers learn | Batch normalisation, layer normalisation |
| Degradation with depth | A 56-layer net trained worse than a 20-layer one | Residual connections: output = x + F(x), so a layer only learns a correction |
| Overfitting | Millions of weights memorise the data | Dropout, weight decay, data augmentation |
| Slow training | Plain SGD crawls through narrow valleys | Adam / AdamW optimisers, learning-rate warm-up and decay, GPUs |

Residual connections and layer normalisation are the two that matter most for the rest of this document: every Transformer block uses both.

**Example.** A 4-layer network in PyTorch. `loss.backward()` is the backward pass from the previous section, done automatically.

```python
import torch, torch.nn as nn

model = nn.Sequential(
    nn.Linear(20, 64), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(64, 64), nn.ReLU(),
    nn.Linear(64, 2),                      # 2 classes; softmax is inside the loss
)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
loss_fn = nn.CrossEntropyLoss()

X, y = torch.randn(512, 20), torch.randint(0, 2, (512,))
for epoch in range(20):
    for i in range(0, 512, 64):            # mini-batches of 64
        loss = loss_fn(model(X[i:i+64]), y[i:i+64])
        opt.zero_grad()
        loss.backward()                    # backpropagation
        opt.step()                         # weight update
```

**Vocabulary you will meet later.**

- Epoch: one pass over the training data. Batch: the examples used for one update.
- Hyperparameters: settings you choose (layers, width, learning rate), as opposed to weights the model learns.
- Train / validation / test: fit on the first, tune on the second, report on the third, once.

**Trade-offs.** Depth buys accuracy on images, audio and language, where there is a lot of raw data. It costs compute, data, and explainability. For a table with 50 columns and 100,000 rows it is rarely the right tool.

## Convolutional networks

A convolutional network slides one small set of weights across the whole image, so it learns a pattern once and finds it anywhere.

**Why it exists.** Feed a 224 × 224 colour image to a fully connected layer of 1,000 units and you need 224 × 224 × 3 × 1,000 ≈ 150 million weights in the first layer alone. It also has to relearn "cat ear" separately for every position in the picture.

**Two ideas fix both problems.**

- Local connectivity: a unit looks at a small patch (say 3 × 3), because nearby pixels are related and distant ones mostly are not.
- Weight sharing: the same 3 × 3 weights (a filter, or kernel) are used at every position. A 3 × 3 filter on 3 colour channels has 27 weights, whatever the image size.

**Building blocks.**

| Block | What it does |
| --- | --- |
| Convolution | Slides a filter over the input; output is a feature map showing where the pattern occurs |
| Stride / padding | Stride is the step size of the slide; padding adds a border so edges are covered |
| ReLU | Non-linearity after each convolution |
| Pooling | Shrinks the map (max of each 2 × 2 block), giving tolerance to small shifts |
| Fully connected head | Flattens the final maps and classifies |

Early filters learn edges and colours, middle ones textures and parts, late ones whole objects. The hierarchy from the previous section appears without being designed.

**Example.** A digit classifier for 28 × 28 greyscale images (MNIST). It has about 420,000 weights and reaches roughly 99% accuracy after a few epochs.

```python
import torch.nn as nn

cnn = nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(),   # 28x28 -> 28x28, 32 maps
    nn.MaxPool2d(2),                                         # -> 14x14
    nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),  # 64 maps
    nn.MaxPool2d(2),                                         # -> 7x7
    nn.Flatten(),
    nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
    nn.Linear(128, 10),                                      # 10 digits
)
```

**Landmarks.** LeNet (1998, digits), AlexNet (2012, the ImageNet result that started the deep-learning era), VGG (depth with 3 × 3 filters), ResNet (2015, residual connections, 152 layers), EfficientNet, and U-Net for segmentation.

**Applications.** Image classification, object detection, medical imaging, OCR and document capture for KYC, cheque and signature verification, defect inspection.

**Trade-offs.**

- Built-in assumptions (locality, translation tolerance) make CNNs data-efficient on images.
- The same assumptions make them poor at long-range relationships; a filter only sees its patch.
- Vision Transformers drop those assumptions and win when data is very large. CNNs remain strong on small data and edge devices.

**When not to use it.** Data without grid structure, such as tables or graphs, and sequences where distant items matter. The second case is what the Transformer was built for.

## Transformer architecture, types and applications

A Transformer lets every token in a sequence look directly at every other token and decide how much each one matters; that operation is called attention.

**Why it exists.** Before 2017, sequences were handled by recurrent networks (RNN, LSTM) that read one token at a time and carried a summary forward. Two problems followed: information from 500 tokens back had faded, and step-by-step processing could not be parallelised on GPUs. The 2017 paper "Attention Is All You Need" removed recurrence entirely.

**Attention from scratch.** Each token is a vector. For each token the model builds three vectors by multiplying with learned matrices:

- Query: what am I looking for?
- Key: what do I contain?
- Value: what do I pass on if selected?

A token's query is compared (dot product) with every token's key. Softmax turns the scores into weights that sum to 1. The output is the weighted average of the values.

```latex
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
```

Dividing by √dₖ keeps the scores from growing with vector size, which would push softmax into regions with tiny gradients.

```python
import numpy as np

def attention(Q, K, V):
    scores = Q @ K.T / np.sqrt(K.shape[-1])            # every query vs every key
    w = np.exp(scores - scores.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)                      # softmax: each row sums to 1
    return w @ V, w

x = np.random.default_rng(0).normal(size=(3, 4))       # 3 tokens, 4 dimensions
out, w = attention(x, x, x)                            # self-attention: Q = K = V = x
print(out.shape, w.sum(-1))                            # (3, 4) [1. 1. 1.]
```

In "The bank raised its rates", the vector for "its" ends up mostly a copy of information from "bank". That is how context gets into each token.

**The rest of the block.**

| Piece | Why it is there |
| --- | --- |
| Token embedding | Turns each token id into a vector |
| Positional encoding | Attention ignores order; this adds position (sinusoidal originally, rotary RoPE in most current LLMs) |
| Multi-head attention | Several attentions in parallel, each free to track a different relation (syntax, coreference, position) |
| Feed-forward layer | A small 2-layer network applied to each token; most of the parameters live here |
| Residual + layer norm | Around both sub-layers, so 100-layer stacks stay trainable |
| Causal mask | In decoders, hides future tokens so the model cannot cheat when predicting the next one |

A model is this block repeated N times: 12 for BERT-base, around 100 for the largest LLMs.

**The three types.**

| Type | Sees | Trained to | Examples | Used for |
| --- | --- | --- | --- | --- |
| Encoder-only | Whole input, both directions | Fill in masked tokens | BERT, RoBERTa, embedding models | Classification, search embeddings, NER, reranking |
| Decoder-only | Only tokens to the left | Predict the next token | GPT family, Claude, Llama, Mistral | Chat, code, any text generation |
| Encoder-decoder | Encoder reads input; decoder generates while attending to it (cross-attention) | Map one sequence to another | Original Transformer, T5, BART, Whisper | Translation, summarisation, speech-to-text |

**Beyond text.**

- Vision Transformer (ViT): cut an image into 16 × 16 patches and treat each as a token.
- Multimodal models: image, audio and text tokens in one sequence (CLIP for joint embeddings; current chat models for input).
- Diffusion Transformers: the denoising network in image and video generators.
- Science and time series: AlphaFold for protein structure, transaction-sequence models for fraud.

**Trade-offs.**

- Cost grows with the square of sequence length, because every token attends to every token. A 100,000-token context is 10¹⁰ pairs per layer without optimisation.
- No built-in assumptions about locality or order, so it needs far more data than a CNN or LSTM.
- Output is a probability over tokens. It is fluent by construction and correct only by training; that gap is where hallucination lives.

**When not to use it.** Small data, hard real-time limits, or tabular features. Fraud scoring at 5 ms per transaction is still a tree model's job.

## Diffusion models

A diffusion model learns to remove a little noise from data, and generates by starting from pure noise and removing it step by step.

**Why it exists.** Generating an image in one shot is hard: the model must turn random numbers into a coherent picture in a single pass. GANs do this and are fast, but training is unstable and they tend to drop parts of the data distribution. Diffusion splits the job into many easy steps, each a small denoising task trained with an ordinary regression loss. That stability is why it became the standard for images, video and audio.

**Two processes.**

| Process | Direction | Learned? | What happens |
| --- | --- | --- | --- |
| Forward | Data to noise | No, fixed | Add a little Gaussian noise at each of T steps until nothing but noise is left |
| Reverse | Noise to data | Yes | A network predicts the noise in the current sample; subtract a portion; repeat |

**Forward process.** With a noise schedule βₜ and ᾱₜ the running product of (1 − β), any noise level can be reached from clean data in one step:

```latex
x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I)
```

**Training.** Pick a real sample, a random step t and random noise ε; make xₜ with the formula above; ask the network to recover ε. The loss is mean squared error.

```latex
L = \mathbb{E}_{x_0,\, t,\, \varepsilon}\ \big\lVert \varepsilon - \varepsilon_\theta(x_t, t) \big\rVert^2
```

This is the same model, loss and optimiser pattern as linear regression in Part 1, with a network as the model and noise as the target.

**Sampling.** Start from noise and apply the network T times. DDPM adds fresh noise at each step (stochastic). DDIM does not (deterministic) and can skip steps, trading quality for speed.

**Example.** One-dimensional data with two clusters, at −2 and +2. To keep the example free of a training loop, it uses the exact noise predictor for this data, which is what a trained network would approximate. Run; the printed values are real.

```python
import numpy as np
rng = np.random.default_rng(0)

T = 200
betas = np.linspace(1e-4, 0.05, T)
alphas = 1 - betas
abar = np.cumprod(alphas)

x0 = rng.choice([-2.0, 2.0], 20000) + 0.3 * rng.normal(size=20000)     # the data

# forward: structure dissolves into noise
for t in (0, 99, 199):
    xt = np.sqrt(abar[t]) * x0 + np.sqrt(1 - abar[t]) * rng.normal(size=x0.size)
    print(t + 1, round(float(abar[t]), 3), round(float(xt.std()), 2))
# 1   1.0    2.02      still two clusters
# 100 0.283  1.37
# 200 0.006  1.01      indistinguishable from standard noise

def eps_star(x, t):                    # exact noise predictor for this two-cluster data
    a, var = np.sqrt(abar[t]), abar[t] * 0.09 + (1 - abar[t])
    logw = np.stack([-(x - a * m) ** 2 / (2 * var) for m in (-2.0, 2.0)])
    w = np.exp(logw - logw.max(0)); w /= w.sum(0)
    score = sum(w[i] * (-(x - a * m) / var) for i, m in enumerate((-2.0, 2.0)))
    return -np.sqrt(1 - abar[t]) * score

def ddpm(n):                           # reverse: one small denoising step at a time
    x = rng.normal(size=n)
    for t in range(T - 1, -1, -1):
        x = (x - betas[t] / np.sqrt(1 - abar[t]) * eps_star(x, t)) / np.sqrt(alphas[t])
        if t > 0:
            x += np.sqrt(betas[t]) * rng.normal(size=n)
    return x

def ddim(n, steps):                    # deterministic, with skipped steps
    x = rng.normal(size=n)
    ts = np.linspace(T - 1, 0, steps).round().astype(int)
    for i, t in enumerate(ts):
        eps = eps_star(x, t)
        x0_hat = (x - np.sqrt(1 - abar[t]) * eps) / np.sqrt(abar[t])
        prev = abar[ts[i + 1]] if i + 1 < len(ts) else 1.0
        x = np.sqrt(prev) * x0_hat + np.sqrt(1 - prev) * eps
    return x

near = lambda x: round(float((np.minimum(abs(x - 2), abs(x + 2)) < 0.9).mean()), 3)
print(near(x0), near(ddpm(20000)))                       # 0.997 0.996
print([near(ddim(20000, s)) for s in (50, 10, 4, 2)])    # [0.997, 0.991, 0.882, 0.0]
```

Starting from pure noise, 200 denoising steps put 99.6% of samples in a cluster, against 99.7% for real data, split evenly between the two. With the deterministic sampler, 10 steps is nearly as good, 4 steps is visibly worse, and 2 steps misses the clusters completely. That curve, quality against number of steps, is the central engineering trade-off of diffusion.

**What a real system adds.**

| Component | Purpose |
| --- | --- |
| Denoising network | A U-Net (convolutional, with skip connections) or a Diffusion Transformer (DiT) operating on patches |
| Latent space | A VAE compresses the image about 8× per side; diffusion runs on the small latent, and the VAE decodes at the end. This is latent diffusion |
| Conditioning | A text encoder turns the prompt into vectors the denoiser attends to through cross-attention |
| Classifier-free guidance | Run the denoiser with and without the prompt and extrapolate toward the prompted result; higher guidance follows the prompt more closely at some cost to variety |
| Noise schedule and sampler | Choose how noise levels are spaced and how to step between them |

**Variants.**

| Variant | Idea |
| --- | --- |
| DDPM | The original formulation: many stochastic steps |
| DDIM | Deterministic sampling that can skip steps |
| Score-based models | The same thing viewed as learning the gradient of log-density and solving a differential equation |
| Latent diffusion | Diffuse in a compressed latent space; made high resolution affordable |
| Flow matching, rectified flow | Learn a velocity along a straight path from noise to data; fewer steps, simpler training. Common in current image and video models |
| Consistency and distilled models | Train a student to jump to the result in 1 to 4 steps (see Distilled models in Part 3) |

**Diffusion against other generators.**

| | GAN | VAE | Diffusion | Autoregressive Transformer |
| --- | --- | --- | --- | --- |
| Training | Unstable, adversarial | Stable | Stable | Stable |
| Sample quality | High | Blurry | Highest for images | Highest for text |
| Coverage of the data | Can drop modes | Good | Good | Good |
| Sampling cost | One pass | One pass | Many passes | One pass per token |

**Applications.** Text-to-image, image editing and inpainting, super-resolution, text-to-video, audio and speech synthesis, molecule and protein structure generation, synthetic data, robot action policies.

**Evaluation.** FID (distance between feature statistics of generated and real images; lower is better), CLIPScore (agreement between image and prompt), and human preference. None captures everything, as with the text metrics in Part 3.

**Failure modes.**

- Slow sampling: tens of network passes per image. Fix with better samplers, fewer steps and distillation.
- Prompt adherence: counts, spatial relations and text inside images remain weak spots.
- Memorisation: a model can reproduce training images, which raises copyright and privacy risk.
- Misuse: realistic fakes. Deployed systems add input and output filters, watermarking and provenance metadata.

**When not to use it.** Discrete outputs such as text and code, where autoregressive models lead; and hard real-time generation, unless a distilled few-step model is good enough.
