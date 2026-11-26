# Part 1 · Classical ML

Four topics that fix the vocabulary for everything later: model, loss, gradient, decision boundary.

## Discriminative ML vs generative AI

A discriminative model learns the boundary between answers; a generative model learns how the data itself is distributed, so it can produce new data.

**Why the split exists.** Every supervised problem has inputs x and labels y. You can ask two different questions of the same data:

- Discriminative: given x, what is y? It models P(y | x).
- Generative: what do x and y look like together? It models P(x, y), or just P(x) when there are no labels.

The first question is easier, because the model never has to explain the input. A fraud classifier does not need to know how to write a transaction, only how to separate two kinds.

| | Discriminative | Generative |
| --- | --- | --- |
| Learns | P(y \| x), a boundary | P(x) or P(x, y), a distribution |
| Output | A label or a number | New data: text, image, audio, code |
| Output space | Small and fixed (2 classes, 1 number) | Huge (every possible sentence) |
| Classic models | Linear / logistic regression, SVM, random forest, CNN classifier | Naive Bayes, GMM, VAE, GAN, diffusion, GPT-style LLM |
| Training signal | Labelled examples | Mostly unlabelled data: predict the missing or next piece |
| Evaluation | Accuracy, precision, recall, AUC, RMSE | Harder: perplexity, human rating, task benchmarks |
| Failure mode | Wrong label | Fluent but false output (hallucination) |

**Worked contrast.** Take 10,000 support emails labelled *refund* or *other*.

- A discriminative model reads an email and returns `refund: 0.93`.
- A generative model, asked to continue "Dear customer, regarding your refund", writes the rest of the reply.

A generative model can also be used to classify (ask an LLM "is this a refund request?"), which is why the line blurs in practice. It costs roughly 1,000 times more per call than logistic regression, so the choice is economic as much as technical.

**Mental model.** Discriminative: draw a line between cats and dogs. Generative: learn to draw a cat. The second implies the first, at a much higher price.

**When not to use generative AI.** Tabular data with labels, a fixed set of outputs, a need for calibrated probabilities, or latency under 10 ms. Parts 1 and 2 cover those cases; a gradient-boosted tree still wins most tabular problems.

The rest of this part is discriminative. Generative models start with the Transformer in Part 2.

## Linear regression

Linear regression predicts a number as a weighted sum of the inputs, with weights chosen to make the squared error as small as possible.

**Why it exists.** You have past examples (flat size, price) and want the price of a new flat. The simplest guess that uses the data is a straight line.

**Three ingredients.** Every model in this document has the same three; only their shapes change.

1. Model: how inputs become a prediction.
2. Loss: one number saying how wrong the predictions are.
3. Optimiser: a rule that changes the weights to lower the loss.

```latex
\hat{y} = w^\top x + b \qquad L(w,b) = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2
```

**Why squared error.** It punishes big misses more than small ones, it is smooth so it has a gradient everywhere, and it is the maximum-likelihood answer if the noise is Gaussian.

**Gradient descent.** The gradient points uphill on the loss surface, so step the other way. The learning rate η is the step size.

```latex
w \leftarrow w - \eta \cdot \frac{2}{n}\sum_i (\hat{y}_i - y_i)\,x_i \qquad b \leftarrow b - \eta \cdot \frac{2}{n}\sum_i (\hat{y}_i - y_i)
```

Linear regression also has an exact answer, w = (XᵀX)⁻¹Xᵀy. Gradient descent is shown because it is the method every later model uses.

**Example.** Data generated from y = 3x + 4 plus noise; the loop recovers 2.99 and 3.99.

```python
import numpy as np
rng = np.random.default_rng(0)
X = rng.uniform(0, 10, 100)
y = 3 * X + 4 + rng.normal(0, 1, 100)

w = b = 0.0
lr = 0.01
for _ in range(2000):
    err = w * X + b - y              # prediction minus truth
    w -= lr * 2 * (err * X).mean()   # dL/dw
    b -= lr * 2 * err.mean()         # dL/db
print(round(w, 2), round(b, 2))      # 2.99 3.99
```

**Failure modes.**

- Learning rate too high: the loss grows instead of shrinking. Here anything above about 0.03 diverges.
- Unscaled features: one feature in rupees and one in square feet makes the loss surface a narrow valley. Standardise first.
- Outliers: squared error lets one bad point drag the line. Use Huber loss.
- Correlated features: weights become unstable. Add L2 (ridge) or L1 (lasso) regularisation.

**When not to use it.** The relationship is clearly curved, or the target is a category. A category needs the next section.

## Logistic regression

Logistic regression is linear regression with its output squashed into a probability between 0 and 1, trained with a loss made for probabilities.

**Why it exists.** For a yes/no target, a straight line predicts values like 1.7 or −0.4, which mean nothing. We need an output that is always a valid probability.

**The fix.** Keep the weighted sum z = wᵀx + b, then pass it through the sigmoid.

```latex
\sigma(z) = \frac{1}{1 + e^{-z}} \qquad \hat{p} = \sigma(w^\top x + b)
```

The weighted sum z is the log-odds: z = 0 means 50%, z = 2 means about 88%. The decision boundary is still a straight line (z = 0), so this is a linear classifier.

**The loss.** Squared error works badly on probabilities, so use cross-entropy (log loss). It is the negative log-likelihood of the labels, and it punishes confident wrong answers heavily.

```latex
L = -\frac{1}{n}\sum_i \big[\, y_i \log \hat{p}_i + (1 - y_i)\log(1 - \hat{p}_i) \,\big]
```

The gradient comes out as (p̂ − y)·x, the same shape as linear regression. That is not a coincidence; sigmoid and cross-entropy are a matched pair.

**Example.** Flag transactions as suspicious from one feature, the amount. Accuracy on this synthetic data is 96%.

```python
import numpy as np
rng = np.random.default_rng(0)
amt = np.r_[rng.normal(50, 15, 200), rng.normal(120, 25, 200)]
lab = np.r_[np.zeros(200), np.ones(200)]       # 0 = normal, 1 = suspicious
x = (amt - amt.mean()) / amt.std()             # standardise

w = b = 0.0
for _ in range(1000):
    p = 1 / (1 + np.exp(-(w * x + b)))         # sigmoid
    w -= 0.1 * ((p - lab) * x).mean()          # gradient of cross-entropy
    b -= 0.1 * (p - lab).mean()
print(((p > 0.5) == lab).mean())               # about 0.96
```

**More than two classes.** Replace sigmoid with softmax, which turns a vector of scores into probabilities that sum to 1. Softmax is the last layer of every LLM, over a vocabulary of about 100,000 tokens.

**Failure modes.**

- Imbalanced classes: with 0.1% fraud, predicting "never fraud" is 99.9% accurate. Judge by precision, recall and PR-AUC, and move the 0.5 threshold.
- Perfectly separable data: weights grow without limit. Regularise.
- Non-linear boundary: a line cannot separate a ring from its centre. Add features, or move to SVMs or neural networks.

**When to use it.** As the first baseline for any classification problem, and whenever someone must be able to read the weights, as in credit scoring.

## Support vector machines

An SVM picks the separating line that stays as far as possible from the nearest points of both classes.

**Why it exists.** Logistic regression finds *a* line that separates the classes. Usually many lines do. The one with the widest empty corridor around it is the most likely to hold up on new data.

**Mechanics.**

- Margin: the width of the corridor between the classes, equal to 2 / ‖w‖. Maximising the margin means minimising ‖w‖.
- Support vectors: the few points sitting on the corridor's edge. They alone define the boundary; delete any other point and nothing changes.
- Soft margin: real data overlaps, so allow some points inside the corridor and charge a penalty C for each. Large C means few violations and a narrow margin; small C means a wide margin and more tolerance.

```latex
\min_{w,b}\ \tfrac{1}{2}\lVert w \rVert^2 + C\sum_i \max\big(0,\ 1 - y_i(w^\top x_i + b)\big)
```

The second term is the hinge loss. It is zero for points safely on the right side, which is why most points have no influence.

**The kernel trick.** If no line separates the data, map it to a higher dimension where one does. The SVM maths only ever needs dot products between points, so a kernel function K(a, b) can return the dot product in the higher space without ever computing the mapping. The RBF kernel corresponds to an infinite-dimensional space.

**Example.** Two interleaved half-moons. A linear kernel scores 84%, the RBF kernel 98%.

```python
from sklearn.svm import SVC
from sklearn.datasets import make_moons

X, y = make_moons(300, noise=0.2, random_state=0)
for kernel in ("linear", "rbf"):
    print(kernel, SVC(kernel=kernel).fit(X, y).score(X, y))
# linear 0.84
# rbf 0.98
```

**Trade-offs.**

| Strength | Weakness |
| --- | --- |
| Works well with few samples and many features (text, genomics) | Training time grows between n² and n³; slow past about 100,000 rows |
| Kernels give non-linear boundaries without designing features | Outputs a score, not a probability |
| Few hyperparameters: C, kernel, gamma | Must scale features; sensitive to C and gamma |

**When not to use it.** Large datasets, images, audio or text at scale. There the features themselves must be learned, which is what neural networks do, and what Part 2 is about.
