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

## Softmax function

Softmax turns any list of real numbers into a probability distribution: every output is between 0 and 1, and they sum to 1.

**Why it exists.** Sigmoid handles two classes with one score. With K classes a model produces K scores, called logits, that can be any size or sign. We need to turn them into probabilities while keeping their order and letting the largest score dominate.

```latex
\mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}
```

**Why the exponential.** It makes every value positive, so dividing by the sum gives valid probabilities. It also turns differences between logits into ratios between probabilities: a logit 1 higher is always e ≈ 2.72 times more probable, whatever the absolute values.

**Properties.**

| Property | Meaning |
| --- | --- |
| Outputs in (0, 1), summing to 1 | A valid distribution over K classes |
| Order-preserving | The largest logit gets the largest probability |
| Shift-invariant | Adding the same constant to every logit changes nothing |
| Not scale-invariant | Multiplying the logits sharpens or flattens the result; this is what temperature does |
| Reduces to sigmoid for K = 2 | softmax([z, 0])₁ = σ(z) |
| Soft version of argmax | As logits grow apart, the output approaches a one-hot vector |

**Temperature.** Divide the logits by T before applying softmax.

```latex
\mathrm{softmax}(z / T)_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}
```

T below 1 sharpens the distribution toward the top choice. T above 1 flattens it. As T approaches 0 it becomes argmax; as T grows it becomes uniform. This is the temperature setting of every LLM.

**Paired loss.** With cross-entropy, where y is the one-hot true label, the gradient with respect to the logits is simply the predicted probabilities minus the truth. This is the same form as in logistic regression.

```latex
L = -\sum_i y_i \log p_i \qquad \frac{\partial L}{\partial z_i} = p_i - y_i
```

**Example.** Run; the printed values are real.

```python
import numpy as np

def softmax(z, T=1.0):
    z = np.asarray(z, float) / T
    e = np.exp(z - z.max(axis=-1, keepdims=True))     # subtract the max: avoids overflow
    return e / e.sum(axis=-1, keepdims=True)

z = [2.0, 1.0, 0.1]
print(softmax(z).round(3))             # [0.659 0.242 0.099]
print(softmax(z, T=0.5).round(3))      # [0.864 0.117 0.019]   sharper
print(softmax(z, T=2.0).round(3))      # [0.502 0.304 0.194]   flatter

print(softmax([1000, 1001, 1002]).round(3))           # [0.09 0.245 0.665]  no overflow

p, y = softmax(z), np.array([1, 0, 0])               # true class is the first
print(round(float(-np.log(p[0])), 3))                # 0.417   cross-entropy loss
print((p - y).round(3))                              # [-0.341 0.242 0.099]   gradient

print(softmax([1.5, 0]).round(4))                    # [0.8176 0.1824]; sigmoid(1.5) = 0.8176
```

**Numerical stability.** `exp(1000)` overflows. Subtracting the largest logit first is safe because softmax is shift-invariant. Libraries go further and compute log-softmax directly, which is why PyTorch's `CrossEntropyLoss` takes raw logits; applying softmax yourself before that loss is a common bug.

**Where it appears.**

- Output layer of any multi-class classifier.
- Final layer of an LLM, over the whole vocabulary, to pick the next token.
- Inside attention, to turn query-key scores into weights (Part 2).
- Knowledge distillation, where a high temperature exposes the teacher's relative preferences.

**Failure modes.**

- Probabilities are not calibrated confidence. A network can output 0.99 and be wrong; check calibration (see the metrics section below).
- Softmax assumes exactly one class is correct. For multi-label problems, where several can be true at once, use an independent sigmoid per class.
- It always sums to 1, so an input unlike anything seen in training still gets a confident-looking answer. There is no built-in "none of these".
- Over a very large vocabulary the denominator is expensive; training tricks such as sampled softmax approximate it.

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

## Model performance metrics

A metric is the number you agree to judge a model by, and choosing the wrong one, usually accuracy, is how a useless model gets shipped.

**Why accuracy is not enough.** Suppose 5% of transactions are fraud. A model that says "never fraud" is 95% accurate and catches nothing. The metrics below separate the kinds of mistake.

**The confusion matrix.** Every binary metric is built from four counts.

| | Predicted positive | Predicted negative |
| --- | --- | --- |
| Actually positive | True positive (TP) | False negative (FN): a miss |
| Actually negative | False positive (FP): a false alarm | True negative (TN) |

**Classification metrics.**

| Metric | Formula | Question it answers | Use when |
| --- | --- | --- | --- |
| Accuracy | (TP + TN) / all | How often is it right? | Classes are balanced and errors cost the same |
| Precision | TP / (TP + FP) | Of those flagged, how many were real? | False alarms are costly: blocking a good customer |
| Recall (sensitivity, TPR) | TP / (TP + FN) | Of the real ones, how many were caught? | Misses are costly: fraud, disease, sanctions hits |
| Specificity (TNR) | TN / (TN + FP) | Of the negatives, how many were cleared? | Paired with recall in screening |
| False positive rate | FP / (FP + TN) | How many negatives raise an alarm? | Sizing a review team's workload |
| F1 | 2PR / (P + R) | One number balancing precision and recall | You need a single score and classes are imbalanced |
| F-beta | (1 + β²)PR / (β²P + R) | The same, weighting recall β times as much | Recall matters more (β = 2) or less (β = 0.5) |
| ROC-AUC | Area under TPR against FPR | Does it rank positives above negatives? | Comparing models independent of threshold |
| PR-AUC (average precision) | Area under precision against recall | The same, focused on the positive class | Positives are rare |
| Log loss | Cross-entropy of predicted probabilities | Are the probabilities themselves good? | Probabilities feed a downstream decision |
| MCC | Correlation between prediction and truth | A balanced single score using all four cells | Heavy imbalance |

**Precision and recall trade off.** Most models output a score, and a threshold turns it into a decision. Lowering the threshold catches more positives (recall up) and raises more false alarms (precision down). The threshold is a business decision: it is set by the relative cost of a miss and a false alarm.

**Example.** 1,000 transactions, 50 fraudulent. Run; the printed values are real.

```python
import numpy as np
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score, log_loss)

rng = np.random.default_rng(0)
y = np.r_[np.zeros(950), np.ones(50)].astype(int)            # 5% fraud
score = np.r_[rng.beta(2, 8, 950), rng.beta(5, 3, 50)]       # model's fraud probability

pred = (score >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
print(tn, fp, fn, tp)                                # 932 18 9 41
print(round(accuracy_score(y, pred), 3))             # 0.973
print(round(precision_score(y, pred), 3))            # 0.695   41 / (41 + 18)
print(round(recall_score(y, pred), 3))               # 0.82    41 / (41 + 9)
print(round(f1_score(y, pred), 3))                   # 0.752
print(round(roc_auc_score(y, score), 3))             # 0.986   uses scores, not decisions
print(round(average_precision_score(y, score), 3))   # 0.813   PR-AUC
print(round(log_loss(y, score), 3))                  # 0.239

print(accuracy_score(y, np.zeros(1000)))             # 0.95    the "never fraud" model

low = (score >= 0.3).astype(int)                     # lower the threshold
print(round(precision_score(y, low), 3), round(recall_score(y, low), 3))   # 0.241 0.98
```

Reading it: at threshold 0.5 the model catches 82% of fraud, and 70% of its alerts are real. At 0.3 it catches 98%, but only 24% of alerts are real, so the review queue more than triples (about 203 alerts instead of 59). Accuracy barely distinguishes this model (0.973) from one that does nothing (0.95). ROC-AUC of 0.986 looks excellent while PR-AUC of 0.813 is the more honest figure, because negatives outnumber positives 19 to 1.

**Multi-class averaging.** Compute the metric per class, then combine.

| Average | How | Effect |
| --- | --- | --- |
| Macro | Plain mean over classes | Every class counts equally; rare classes matter |
| Weighted | Mean weighted by class size | Reflects the data's mix |
| Micro | Pool all TP, FP, FN first | Dominated by large classes; equals accuracy for single-label problems |

**Regression metrics.**

| Metric | Formula | Notes |
| --- | --- | --- |
| MAE | Mean absolute error | Same units as the target; robust to outliers |
| MSE | Mean of (y − ŷ)² | Punishes large errors; the usual training loss |
| RMSE | √MSE | MSE back in the target's units |
| R² | 1 − SS_residual / SS_total | Share of variance explained; 1 is perfect, 0 is no better than predicting the mean |
| MAPE | Mean absolute error as a share of y | Percentage error; breaks when y is near zero |

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
y_true = np.array([100, 150, 200, 250, 300.0])
y_pred = np.array([110, 140, 210, 230, 330.0])
print(mean_absolute_error(y_true, y_pred))                    # 16.0
print(round(mean_squared_error(y_true, y_pred) ** 0.5, 2))    # 17.89  RMSE
print(round(r2_score(y_true, y_pred), 3))                     # 0.936
```

**Ranking and retrieval metrics.** Used for search, recommendation and the retrieval half of RAG.

| Metric | Meaning |
| --- | --- |
| Precision@k | Share of the top k results that are relevant |
| Recall@k | Share of all relevant items that appear in the top k |
| MRR | Mean of 1 / rank of the first relevant result |
| nDCG@k | Rewards relevant results more the higher they rank; 1 is the ideal order |

For a ranking `[d7, d2, d9, d4, d1]` with relevant set `{d2, d4, d8}`: precision@5 = 0.4, recall@5 = 0.667, reciprocal rank = 0.5, nDCG@5 = 0.498 (computed).

**Calibration.** A model is calibrated if, among predictions of 0.8, about 80% are positive. Check with a reliability plot or the Brier score (mean squared error of the probabilities). Fix with Platt scaling, isotonic regression or temperature scaling. Calibration matters whenever the probability itself is used, as in expected-loss calculations.

**Evaluation protocol.** The metric is only as good as the split it is computed on.

- Train, validation and test sets: fit on the first, choose thresholds and hyperparameters on the second, report once on the third.
- K-fold cross-validation when data is scarce; stratify so each fold keeps the class ratio.
- Time-ordered data must be split by time. A random split leaks the future into training.
- Report a confidence interval, for example by bootstrap, when comparing two models that are close.

**Failure modes.**

- Optimising a proxy. A model tuned for AUC can still be useless at the one threshold you will operate at. Evaluate at the operating point.
- Leakage: a feature that encodes the label, or duplicates across the split, gives metrics that collapse in production.
- Shifted base rate: precision depends on how common positives are, so a figure measured at 5% prevalence does not hold at 0.5%. Recall and FPR do not have this dependence.
- Aggregate metrics hide subgroup failures. Slice by segment, such as region, product or customer type, before signing off.

Metrics specific to language models, such as perplexity, BLEU, ROUGE and faithfulness, are in Part 3 under LLM evaluation metrics.
