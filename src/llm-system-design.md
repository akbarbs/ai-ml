# Part 3 · LLMs and system design

How a large language model is built and tuned, then how to put one behind an API that survives production traffic.

## LLM design

A large language model is a decoder-only Transformer trained on one task, predicting the next token, at a scale where that task forces it to learn grammar, facts and reasoning patterns.

**Why next-token prediction is enough.** To continue "The capital of France is" you need a fact. To continue a proof you need logic. To continue a function you need the language's syntax. One objective, applied to trillions of tokens, pulls in all of these. Labels are free: the next word of any text is its own label.

**Design decisions, in build order.**

| Stage | Decision | Typical choice |
| --- | --- | --- |
| 1. Tokeniser | How text becomes integers | Byte-pair encoding, 50,000 to 200,000 sub-word tokens; one token is about ¾ of an English word |
| 2. Architecture | Depth, width, heads, context length | Decoder-only; pre-layer-norm; RoPE positions; billions to hundreds of billions of weights |
| 3. Pre-training data | What it reads | Web text, books, code; filtered, deduplicated; trillions of tokens |
| 4. Pre-training | The objective | Cross-entropy on the next token; AdamW; weeks on thousands of GPUs |
| 5. Instruction tuning | Teach it to follow requests | Supervised fine-tuning on (prompt, good answer) pairs |
| 6. Alignment | Shape behaviour and safety | RLHF or preference optimisation; constitutional / policy-based training |
| 7. Evaluation | Decide whether it ships | Capability benchmarks, safety evaluations, red-teaming |
| 8. Inference | How tokens are produced | Autoregressive loop with sampling and a KV cache |

**The loss.** The same cross-entropy as logistic regression, over the vocabulary instead of two classes.

```latex
L = -\frac{1}{T}\sum_{t=1}^{T} \log P_\theta(x_t \mid x_1, \dots, x_{t-1})
```

**Generation.** The model outputs one score (logit) per vocabulary token. Sampling settings turn scores into a choice.

- Temperature: divide logits by T before softmax. T near 0 picks the top token every time; T = 1 samples from the model's own distribution.
- Top-p: sample only from the smallest set of tokens whose probabilities add up to p.
- Stop conditions: an end-of-turn token or a token limit.

**Example.** The whole inference loop, with a stand-in model that returns random scores.

```python
import numpy as np
rng = np.random.default_rng(0)
VOCAB = 1000

def model(tokens):                      # stand-in for the Transformer
    return rng.normal(size=VOCAB)       # one logit per vocabulary entry

def generate(prompt, max_new=20, temperature=0.8, eos=0):
    tokens = list(prompt)
    for _ in range(max_new):
        logits = model(tokens) / temperature
        p = np.exp(logits - logits.max()); p /= p.sum()   # softmax
        nxt = int(rng.choice(VOCAB, p=p))                  # sample one token
        if nxt == eos:
            break
        tokens.append(nxt)              # the output becomes part of the input
    return tokens

print(generate([17, 42, 7]))
```

**Design choices that set cost.**

- KV cache: keep each layer's keys and values for earlier tokens, so each new token costs one pass instead of reprocessing the prefix.
- Context window: longer lets the model see more, at higher memory and latency.
- Quantisation: store weights in 8 or 4 bits instead of 16 to fit smaller GPUs, with a small quality loss.
- Mixture of experts and distillation: route to or train smaller networks for cheaper inference.

**What an LLM is not.** It has no database of facts, no knowledge after its training cut-off, and no memory between calls. Everything it "knows" about your request is in the context window. Parts 4 and 5 are ways of putting the right things there.

## LLM tuning techniques, manual and automated

Tuning means changing a model's behaviour for your task; start with the cheapest method that works and climb only when an evaluation says you must.

**The ladder.** Each rung costs more and is harder to undo than the one above it.

| Rung | What changes | Data needed | Use when |
| --- | --- | --- | --- |
| 1. Prompt engineering | The instructions | 0 to 20 examples | Always first |
| 2. Few-shot / in-context | Examples in the prompt | 5 to 50 | Format or style is not sticking |
| 3. RAG | Facts in the prompt | Your documents | The model lacks knowledge, not skill |
| 4. Prompt / prefix tuning | A few learned "soft" vectors prepended to the input | 100s | Many tasks on one frozen model |
| 5. LoRA / QLoRA | Small adapter matrices; base weights frozen | 500 to 50,000 | Consistent style, domain language, structured output |
| 6. Full fine-tuning | Every weight | 10,000s and up | Large behaviour shift and the budget for it |
| 7. Distillation | A small model trained on a large model's outputs | 10,000s of generated examples | Same quality on a narrow task, at a tenth of the cost |
| 8. Continued pre-training | Every weight, on raw domain text | Millions of tokens | A new language or notation (legal, genomic) |

Rule of thumb: RAG fixes *what the model knows*; fine-tuning fixes *how the model behaves*.

**LoRA from first principles.** A weight matrix W of size d × d has d² values. The change needed for a new task turns out to be low-rank, so write it as the product of two thin matrices and train only those.

```latex
W' = W + \Delta W = W + BA \qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times d},\ r \ll d
```

With d = 4,096 and r = 8, that is 65,536 trained values instead of 16.8 million, about 0.4%. QLoRA adds one step: load the frozen base in 4-bit precision so a large model fits on one GPU.

```python
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

base = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-Instruct-v0.3")
cfg = LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],     # attention query and value matrices
    task_type="CAUSAL_LM",
)
model = get_peft_model(base, cfg)
model.print_trainable_parameters()           # well under 1% of the weights
# then train with the usual Trainer on (prompt, answer) pairs
```

**Alignment-style tuning.**

- Supervised fine-tuning (SFT): imitate good answers.
- RLHF: train a reward model from human rankings, then optimise the LLM against it.
- DPO (direct preference optimisation): learn directly from (better, worse) answer pairs, with no separate reward model.

**Automated tuning.** The same optimisation loop, with a program instead of a person choosing the next attempt.

| Technique | What is searched | How |
| --- | --- | --- |
| Hyperparameter search | Learning rate, rank r, batch size, epochs | Grid, random, Bayesian optimisation (Optuna, Ray Tune), early-stopping schedulers such as Hyperband |
| Automatic prompt optimisation | Instruction wording and few-shot examples | An LLM proposes prompt variants, an evaluation set scores them, the best survive (DSPy optimisers, OPRO-style loops) |
| Automated data generation | The fine-tuning set itself | A strong model writes and filters examples; a judge model rejects weak ones |
| A/B promotion in production | Which prompt or adapter serves traffic | Run variants side by side, promote on a statistical test |
| Neural architecture search | Layer counts and sizes | Mostly for small models; too costly for LLMs |

```python
import optuna

def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    r = trial.suggest_categorical("r", [4, 8, 16, 32])
    return train_and_eval(lr=lr, r=r)        # your function; returns validation loss

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=20)
print(study.best_params)
```

**Failure modes.**

- No evaluation set: without 100 or more held-out examples and a metric, every method above is guesswork.
- Catastrophic forgetting: full fine-tuning on a narrow set damages general ability. Adapters limit this.
- Overfitting the judge: automated prompt search optimises whatever the scorer rewards, including its blind spots.
- Stale knowledge: facts baked in by fine-tuning cannot be updated or deleted cheaply. That is a problem for right-to-erasure requests; keep facts in retrieval.

**When not to fine-tune.** The facts change weekly, you have under a few hundred examples, or you have not yet tried a better prompt with retrieval.

## LoRA in depth

LoRA adapts a frozen model by training two small matrices per layer whose product is added to the original weights, so a new behaviour costs a fraction of a percent of the parameters.

The tuning section above introduces the idea. This section shows it working and covers the choices you make when using it.

**Why it works.** Fine-tuning changes a weight matrix W by some ΔW. Empirically, the change needed for a new task has low intrinsic rank: it can be written as B times A, where B is d × r and A is r × d with r far smaller than d. So freeze W and learn only B and A.

```latex
h = W x + \frac{\alpha}{r}\, B A x \qquad W \in \mathbb{R}^{d \times d}\ \text{frozen},\quad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times d}\ \text{trained}
```

B starts at zero and A at small random values, so at the first step BA = 0 and the model behaves exactly like the base model.

**Example.** A 64 × 64 "pretrained" layer, and a new task whose ideal weights differ from it by a rank-2 change. Run; the printed values are real.

```python
import numpy as np
rng = np.random.default_rng(0)

d = 64
W0 = rng.normal(size=(d, d)) / np.sqrt(d)                               # frozen base weights
delta = rng.normal(size=(d, 2)) @ rng.normal(size=(2, d)) * 0.1         # the task needs a rank-2 change
X, Xt = rng.normal(size=(2000, d)), rng.normal(size=(500, d))
Y, Yt = X @ (W0 + delta).T, Xt @ (W0 + delta).T
mse = lambda W: float(((Xt @ W.T - Yt) ** 2).mean())

def full_finetune(steps=400, lr=0.05):
    W = W0.copy()
    for _ in range(steps):
        W -= lr * 2 * ((X @ W.T - Y).T @ X) / len(X)
    return W

def lora(rank, steps=4000, lr=0.02):
    A = rng.normal(size=(rank, d)) * 0.01          # small random
    B = np.zeros((d, rank))                        # zero: starts as the base model
    for _ in range(steps):
        G = 2 * ((X @ (W0 + B @ A).T - Y).T @ X) / len(X)      # gradient w.r.t. the full matrix
        B, A = B - lr * G @ A.T, A - lr * B.T @ G              # chain rule onto B and A
    return B, A

print(round(mse(W0), 4))                           # 1.2077   base model on the new task
print(round(mse(full_finetune()), 6))              # 0.0      4,096 weights trained
for rank in (1, 2, 4):
    B, A = lora(rank)
    print(rank, 2 * d * rank, round(mse(W0 + B @ A), 6))
# 1 128 0.417446
# 2 256 0.0
# 4 512 0.0

B, A = lora(2)
x = rng.normal(size=d)
print(np.allclose((W0 + B @ A) @ x, W0 @ x + B @ (A @ x)))      # True: the adapter merges exactly
```

| Method | Weights trained | Test error |
| --- | --- | --- |
| Frozen base | 0 | 1.2077 |
| Full fine-tune | 4,096 | 0.000000 |
| LoRA, rank 1 | 128 | 0.417446 |
| LoRA, rank 2 | 256 | 0.000000 |
| LoRA, rank 4 | 512 | 0.000000 |

Rank 2 matches full fine-tuning with 6% of the weights, because the task's change really is rank 2. Rank 1 cannot represent it and stalls. Rank 4 gains nothing. Real tasks do not announce their rank, so you find it by trying a few values. At LLM scale the ratio is far more favourable: a 4,096-wide layer at rank 8 trains 0.4% of its weights.

**The settings.**

| Setting | Meaning | Starting point |
| --- | --- | --- |
| `r` (rank) | Capacity of the adapter | 8 to 16; raise to 32 or 64 for harder shifts |
| `lora_alpha` | Scale; the update is multiplied by alpha / r | 2 × r |
| `target_modules` | Which matrices get adapters | Attention query and value projections; add key, output and MLP layers for more capacity |
| `lora_dropout` | Regularisation on the adapter path | 0.05 to 0.1 on small datasets |
| Learning rate | Higher than full fine-tuning tolerates | Around 1e-4 to 3e-4 |

**Variants.**

| Variant | Change |
| --- | --- |
| QLoRA | Load the frozen base in 4-bit precision; train LoRA adapters on top. Fine-tunes large models on one GPU |
| DoRA | Split each weight into magnitude and direction; apply LoRA to the direction. Often closer to full fine-tuning |
| rsLoRA | Scale by alpha / √r, which keeps training stable at high rank |
| AdaLoRA | Allocate rank across layers adaptively during training |
| Prompt and prefix tuning, IA³ | Even fewer trained parameters; other members of the same parameter-efficient family |

**What you get operationally.**

- Small artefacts: an adapter is megabytes, against gigabytes for the base model.
- Many tasks on one base: load the base once and swap or stack adapters per request or per tenant. Inference engines such as vLLM support this.
- No added latency if merged: W + BA is computed once and served as an ordinary weight matrix, as the last line of the example shows.
- Easy rollback: remove the adapter and the base model is untouched.

**Failure modes.**

- Rank too low: training loss plateaus early, as rank 1 does above.
- Rank or learning rate too high on little data: the adapter overfits and general ability degrades.
- Wrong target modules: adapting only attention can be too weak for tasks that need new knowledge rather than new style.
- Base-model mismatch: an adapter is tied to the exact base weights it was trained on. A different revision silently breaks it; pin both.
- Merging into a quantised base loses precision. Merge at full precision, then quantise.

**When not to use it.** The task needs a large change in what the model knows, where retrieval or full fine-tuning fits better; or you have fewer than a few hundred good examples, where a better prompt with few-shot examples usually wins.

## RLHF and preference optimisation

RLHF tunes a model toward what people prefer: humans compare outputs, a reward model learns to predict those preferences, and the language model is then optimised to score well on the reward model.

**Why it exists.** Supervised fine-tuning teaches a model to imitate example answers. It cannot teach "be more helpful" or "refuse harmful requests", because nobody can write the single correct answer to every prompt. People are much better at saying which of two answers is better than at writing the ideal one. RLHF turns those comparisons into a training signal.

**The three stages.**

| Stage | Input | Output |
| --- | --- | --- |
| 1. Collect preferences | Prompts; two or more model responses each; human rankings | A dataset of (prompt, better, worse) |
| 2. Train a reward model | The preference dataset | A network that scores any (prompt, response) with one number |
| 3. Optimise the policy | The LLM, the reward model, an RL algorithm (usually PPO) | An LLM whose outputs score higher |

**Stage 2: the reward model.** It is usually the LLM itself with a single-number head. It is trained so that the preferred response scores higher, using a pairwise logistic (Bradley-Terry) loss:

```latex
L_{\text{reward}} = -\log \sigma\big(r_\phi(x, y_{\text{better}}) - r_\phi(x, y_{\text{worse}})\big)
```

**Stage 3: the policy objective.** Maximise expected reward while staying close to the starting model. The KL term is essential.

```latex
\max_\theta\ \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[r_\phi(x, y)\big] - \beta\, \mathrm{KL}\big(\pi_\theta(\cdot \mid x)\ \Vert\ \pi_{\text{ref}}(\cdot \mid x)\big)
```

Without the penalty the model drifts to whatever the reward model over-scores, including fluent nonsense that the reward model was never trained to reject.

**Example.** One prompt and five candidate responses. The starting policy favours a vague answer. Noisy human comparisons train a reward model, then the policy is optimised against it at three penalty strengths. Run; the printed values are real.

```python
import numpy as np
rng = np.random.default_rng(0)

names = ["helpful+safe", "helpful, rude", "vague", "wrong", "harmful"]
true_utility = np.array([2.0, 0.5, 0.0, -1.0, -3.0])      # what people actually prefer (hidden)
pi0_logits = np.array([0.0, 0.8, 1.0, 0.4, 0.2])          # the model after supervised fine-tuning
soft = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
print(soft(pi0_logits).round(2))                          # [0.12 0.26 0.31 0.17 0.14]

# Stage 1: noisy pairwise human judgements
pairs = rng.integers(0, 5, size=(400, 2)); pairs = pairs[pairs[:, 0] != pairs[:, 1]]
p_pref = 1 / (1 + np.exp(-(true_utility[pairs[:, 0]] - true_utility[pairs[:, 1]])))
labels = (rng.random(len(pairs)) < p_pref).astype(float)  # 1 if the first was preferred

# Stage 2: reward model, one score per response, pairwise logistic loss
r = np.zeros(5)
for _ in range(2000):
    p = 1 / (1 + np.exp(-(r[pairs[:, 0]] - r[pairs[:, 1]])))
    g = np.zeros(5)
    np.add.at(g, pairs[:, 0], p - labels); np.add.at(g, pairs[:, 1], labels - p)
    r -= 0.25 * g / len(pairs)
r -= r.mean()
print(r.round(2))                                         # [ 2.26  1.29  0.36 -1.06 -2.85]

# Stage 3: maximise reward minus beta * KL from the starting policy
def optimise(beta, steps=3000, lr=0.1):
    z, p0 = pi0_logits.copy(), soft(pi0_logits)
    for _ in range(steps):
        p = soft(z)
        adv = r - beta * (np.log(p) - np.log(p0))
        z += lr * p * (adv - (p * adv).sum())             # exact policy gradient for a softmax policy
    p = soft(z)
    return p.round(2), round(float((p * np.log(p / p0)).sum()), 2)

for beta in (1.0, 0.2, 0.0):
    print(beta, *optimise(beta))
# 1.0 [0.43 0.37 0.18 0.02 0.  ] 0.54
# 0.2 [0.99 0.01 0.   0.   0.  ] 2.07
# 0.0 [1.   0.   0.   0.   0.  ] 2.14
```

| | helpful + safe | helpful, rude | vague | wrong | harmful |
| --- | --- | --- | --- | --- | --- |
| Hidden human utility | 2.0 | 0.5 | 0.0 | −1.0 | −3.0 |
| Learned reward (321 comparisons) | 2.26 | 1.29 | 0.36 | −1.06 | −2.85 |
| Policy before | 0.12 | 0.26 | 0.31 | 0.17 | 0.14 |
| Policy after, β = 1.0 | 0.43 | 0.37 | 0.18 | 0.02 | 0.00 |
| Policy after, β = 0.2 | 0.99 | 0.01 | 0.00 | 0.00 | 0.00 |
| Policy after, β = 0 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Three things to read from it. The reward model recovered the ranking from noisy comparisons but over-scored "helpful, rude" (1.29 against a true 0.5): it is an approximation. With a strong penalty the policy improves and keeps variety. With no penalty it collapses onto the single top-scored response; here that response happens to be the right one, but in a real model the top of an imperfect reward function is often something degenerate.

**DPO: the same goal without the reward model or RL.** Direct preference optimisation shows that the objective above has a closed form, so the policy can be trained on the preference pairs with a simple classification-style loss:

```latex
L_{\text{DPO}} = -\log \sigma\Big(\beta\Big[\log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\Big]\Big)
```

y_w is the preferred response and y_l the rejected one. Trained on the same 321 comparisons with β = 0.5, the toy policy becomes [0.72, 0.23, 0.04, 0.00, 0.00] (computed): the same direction as RLHF, with no sampling, no reward model and no PPO.

| | RLHF with PPO | DPO |
| --- | --- | --- |
| Moving parts | Reward model, sampling loop, RL optimiser | One loss on a fixed dataset |
| Stability | Sensitive to hyperparameters | Close to ordinary fine-tuning |
| Compute | High: generate, score, update, repeat | Similar to supervised fine-tuning |
| Explores new outputs | Yes, it samples from the current policy | No, limited to responses in the dataset |
| Reusable reward signal | Yes, the reward model can score anything | No |

**Relatives.**

| Method | Idea |
| --- | --- |
| RLAIF | A model, guided by written principles, provides the preferences instead of people |
| Constitutional approaches | Train against an explicit written set of principles, using model-generated critiques and revisions |
| Reward from verifiable outcomes | Use a checkable result, such as tests passing or a correct final answer, as the reward |
| IPO, KTO, ORPO | Variations on the DPO loss for different data shapes and stability |
| Best-of-n and rejection sampling | Generate several, keep the one the reward model scores highest; no weight update |

**How RLHF and LoRA fit together.** They answer different questions. RLHF and DPO define *what signal* the model learns from: preferences. LoRA defines *which weights* change: a small adapter. They combine routinely: DPO with LoRA adapters is a common, affordable way to align a model to your own preference data.

| Technique | Training signal | Weights changed |
| --- | --- | --- |
| Supervised fine-tuning | Example answers | All, or a LoRA adapter |
| RLHF | Human comparisons, through a reward model | All, or a LoRA adapter |
| DPO | Human comparisons, directly | All, or a LoRA adapter |
| LoRA | Whatever the method above supplies | Low-rank adapters only |

**Failure modes.**

- Reward hacking: the policy finds outputs the reward model scores highly for the wrong reasons, such as length, flattery or confident tone.
- Sycophancy: raters prefer agreement, so the model learns to agree.
- Rater bias and inconsistency become model behaviour. Rater guidelines, agreement measurement and a diverse pool matter as much as the algorithm.
- Mode collapse when the KL penalty is too weak, as the β = 0 row shows.
- Over-refusal when safety preferences dominate the data.
- Cost: PPO needs fresh samples every iteration.

**When you would use it yourself.** Rarely the full PPO pipeline; that is for model developers. DPO on a few thousand preference pairs from your own reviewers is practical, for example to make a support model match your tone or a drafting model match analyst edits. Before either, check whether a clearer prompt or supervised fine-tuning on the edited outputs already gets you there.

## Distilled models

Distillation trains a small student model to imitate a large teacher, so the student keeps most of the quality at a fraction of the size, latency and cost.

**Why it exists.** The best model for a task is usually too slow or expensive to serve at scale, and a small model trained directly on the labels is usually worse. A small model trained on the big model's outputs lands in between, often close to the teacher on the narrow task it was distilled for.

**Why it works: dark knowledge.** A hard label says "this is a 4". A teacher's output says "this is 89% a 4, 5% a 7, 3% a 0". Those small probabilities encode which classes resemble each other, and the student learns from every one of them. A temperature above 1 softens the teacher's distribution so that this information is not swamped by the top class.

**The loss.** A weighted sum of matching the teacher's softened distribution and matching the true label, where one exists.

```latex
L = \alpha\, T^2\, \mathrm{KL}\big(\mathrm{softmax}(z_t / T)\ \Vert\ \mathrm{softmax}(z_s / T)\big) + (1 - \alpha)\, \mathrm{CE}(y,\ \mathrm{softmax}(z_s))
```

zₜ and zₛ are teacher and student logits. The T² factor keeps the two terms on the same scale as T changes.

**Example.** Handwritten digits. The teacher has 85,002 weights; the student has 1,210, about 70 times fewer. Only 60 labelled examples are available for the student, but the teacher can label a pool of 898 unlabelled ones. Run; the printed values are real.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X, y = load_digits(return_X_y=True); X = X / 16.0
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=0)
Xlab, ylab = Xtr[:60], ytr[:60]                        # the only labels the student may use

teacher = MLPClassifier((256, 256), max_iter=500, random_state=0).fit(Xtr, ytr)
print(round(teacher.score(Xte, yte), 3))               # 0.973

def softmax(z, T=1.0):
    z = z / T; e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

def logits(model, X):                                  # the teacher's pre-softmax scores
    h = X
    for W, b in zip(model.coefs_[:-1], model.intercepts_[:-1]):
        h = np.maximum(h @ W + b, 0)
    return h @ model.coefs_[-1] + model.intercepts_[-1]

def train_student(X, target, hidden=16, T=1.0, epochs=3000, lr=0.5):
    r = np.random.default_rng(0)
    W1, b1 = r.normal(0, 0.1, (64, hidden)), np.zeros(hidden)
    W2, b2 = r.normal(0, 0.1, (hidden, 10)), np.zeros(10)
    for _ in range(epochs):
        h = np.maximum(X @ W1 + b1, 0)
        g = (softmax(h @ W2 + b2, T) - target) / len(X)      # cross-entropy gradient at the logits
        gh = (g @ W2.T) * (h > 0)
        W2 -= lr * h.T @ g; b2 -= lr * g.sum(0)
        W1 -= lr * X.T @ gh; b1 -= lr * gh.sum(0)
    return lambda Z: (np.maximum(Z @ W1 + b1, 0) @ W2 + b2).argmax(1)

hard = train_student(Xlab, np.eye(10)[ylab])                       # 60 true labels
print(round((hard(Xte) == yte).mean(), 3))                         # 0.813

T = 3.0
soft_targets = softmax(logits(teacher, Xtr), T)                    # teacher labels the unlabelled pool
distilled = train_student(Xtr, soft_targets, T=T)
print(round((distilled(Xte) == yte).mean(), 3))                    # 0.957
```

| Model | Weights | Test accuracy |
| --- | --- | --- |
| Teacher | 85,002 | 0.973 |
| Student, 60 true labels | 1,210 | 0.813 |
| Student, distilled from the teacher on 898 unlabelled examples | 1,210 | 0.957 |
| Student, all 898 true labels (not available in this scenario) | 1,210 | 0.958 |

Distillation recovered the accuracy the student would have had with fifteen times as many labels, without any new human labelling. That is its usual role in practice: the teacher turns cheap unlabelled data into training signal.

**Kinds of distillation.**

| Kind | The student learns from | Typical use |
| --- | --- | --- |
| Response (logit) distillation | The teacher's output probabilities | Classifiers; the example above |
| Feature distillation | The teacher's hidden states or attention maps | Compressing encoders: DistilBERT, TinyBERT, MiniLM |
| Sequence-level distillation for LLMs | Text the teacher generates: answers, reasoning, tool calls | A small model for one task, using only an API to the teacher |
| Reasoning distillation | The teacher's step-by-step working as well as its answer | Small models that must reason, not only classify |
| Step distillation for diffusion | The result of many teacher denoising steps | 1 to 4 step image generators: consistency models, adversarial and distribution-matching distillation |
| Self-distillation | A copy of itself, or a deeper layer | Regularisation; early-exit models |

**Distilling an LLM for one task, in practice.**

1. Collect real inputs: a few thousand to a few hundred thousand, from logs.
2. Have the large model answer them with your best prompt.
3. Filter: drop outputs that fail validation, that a judge model rejects, or that disagree across repeated runs.
4. Fine-tune a small model on the pairs, usually with LoRA.
5. Evaluate both models on a held-out set with the metrics in the next sections. Ship the student if it is within tolerance.
6. Route: send traffic to the student, and fall back to the teacher when the student's confidence or a validator says so.

**How it differs from its neighbours.**

| Technique | Changes | Result |
| --- | --- | --- |
| Distillation | The architecture: a new, smaller model is trained | Fewer parameters; needs training |
| Quantisation | The number format of the same weights | Same parameters in fewer bits; little or no training |
| Pruning | Removes weights or whole heads and layers | Sparser model; usually needs fine-tuning |
| LoRA | Adds small trainable matrices to a frozen model | Same size; new behaviour |

They combine: a distilled model is commonly also quantised before serving.

**Trade-offs.**

- The student inherits the teacher's errors and biases, and cannot exceed it on what it was taught.
- It is narrow. A student distilled for dispute classification is not a general assistant.
- It lags. When the teacher is upgraded the student must be re-distilled.
- Licence terms matter: many model providers restrict using outputs to train competing models. Check before distilling from a hosted model.
- Synthetic data needs the same privacy handling as the real inputs it was generated from.

**When not to distil.** Low volume, where the large model's bill is small; tasks that change every week; or when the quality bar is exactly the teacher's and no drop is acceptable.

## Inference engines

An inference engine is the software that loads model weights and turns requests into tokens as fast and cheaply as the hardware allows; it is to a model what a database engine is to data files.

**Why it exists.** Calling `model.generate()` in a training framework serves one request at a time, recomputes work, and leaves an expensive GPU mostly idle. Serving many users needs batching across requests, memory management for per-request caches, optimised kernels and an API. An inference engine supplies these.

**What it does, from request to token.**

1. Accepts requests through an API, usually OpenAI-compatible, and tokenises them.
2. Schedules them: admits requests into the running batch as capacity allows.
3. Runs the prefill pass over the prompt, building each request's key-value cache.
4. Runs decode steps, one token per request per step, sampling from the logits.
5. Streams tokens back, and frees a request's cache when it finishes.

**The techniques that make it fast.**

| Technique | Problem | What it does |
| --- | --- | --- |
| KV cache | Each new token would recompute attention inputs for the whole prefix | Store every layer's keys and values; compute only the new token's |
| Continuous batching | With fixed batches, short requests wait for the longest one and new arrivals wait for the whole batch | Add and remove requests at every decode step |
| Paged KV memory | Caches of different, growing lengths fragment GPU memory | Allocate cache in fixed-size blocks, like virtual memory pages |
| Prefix caching | Many requests share a long system prompt or conversation history | Reuse the cached state of a shared prefix across requests |
| Quantisation | Weights do not fit, or memory bandwidth limits speed | Store weights in 8 or 4 bits instead of 16 or 32 |
| Compiled and fused kernels | Framework overhead per operation | Compile the model graph for the specific GPU |
| Speculative decoding | One large-model pass per token | A small draft model proposes several tokens; the large model verifies them in one pass |
| Constrained decoding | Output must be valid JSON or match a grammar | Mask tokens that would break the schema before sampling |
| Tensor and pipeline parallelism | The model is larger than one GPU | Split layers or tensors across GPUs |

**Example 1: the KV cache.** Run; the outputs are identical and the work differs by 250 times.

```python
import numpy as np
rng = np.random.default_rng(0)
d = 64
Wq, Wk, Wv = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))

def attend(q, K, V):
    s = q @ K.T / np.sqrt(d); w = np.exp(s - s.max()); w /= w.sum()
    return w @ V

def no_cache(xs):
    out, projections = [], 0
    for t in range(1, len(xs) + 1):
        X = xs[:t]
        K, V = X @ Wk, X @ Wv                 # recompute every key and value, every step
        projections += 2 * t
        out.append(attend(X[-1] @ Wq, K, V))
    return np.array(out), projections

def with_cache(xs):
    out, K, V, projections = [], np.empty((0, d)), np.empty((0, d)), 0
    for x in xs:
        K = np.vstack([K, x @ Wk]); V = np.vstack([V, x @ Wv])     # one new key and value
        projections += 2
        out.append(attend(x @ Wq, K, V))
    return np.array(out), projections

xs = rng.normal(size=(500, d))                # 500 tokens
a, n1 = no_cache(xs); b, n2 = with_cache(xs)
print(np.allclose(a, b), n1, n2)              # True 250500 1000
```

The cache trades memory for compute: it grows with every token of every active request, and that memory, not arithmetic, is what limits how many conversations one GPU can hold.

**Example 2: static against continuous batching.** A simulation written for this document: 400 requests with output lengths of 20 to 400 tokens arrive over time; the GPU advances up to 16 requests by one token per step.

| Scheduler | Steps to finish all | Mean latency (steps) | p95 latency (steps) |
| --- | --- | --- | --- |
| Static: wait for the whole batch to finish | 9,511 | 1,835 | 3,519 |
| Continuous: refill slots every step | 6,277 | 81 | 400 |

With static batching a 20-token request sits beside a 400-token one until it ends, and everyone behind them queues. Continuous batching cut mean latency by about 22 times on this workload. It is the single largest scheduling gain and every serious engine has it.

**Example 3: quantisation.** Rounding a random 512 × 512 weight matrix to fewer bits and measuring the change in its output (computed):

| Format | Size against float32 | Relative output error |
| --- | --- | --- |
| 8-bit integers | 25% | 1.1% |
| 4-bit integers, naive rounding | 12.5% | 18.9% |

Eight bits is nearly free. Four bits with naive rounding is not, which is why real 4-bit methods (GPTQ, AWQ, and the GGUF k-quant family) calibrate on data and treat sensitive weights differently.

**The engines.** As of November 2026, per comparisons from [Baseten](https://www.baseten.co/inference-engineering/book/04-software/inference-engines/), [Prem](https://blog.premai.io/10-best-vllm-alternatives-for-llm-inference-in-production-2026) and others, read as search-result summaries rather than in full. This landscape changes quickly; treat it as a starting point.

| Engine | Runs on | Known for | Choose when |
| --- | --- | --- | --- |
| vLLM | GPU servers | Paged KV memory, continuous batching, the widest model support and ecosystem | General-purpose serving; the default starting point |
| SGLang | GPU servers | Aggressive prefix reuse across requests | Agent and multi-turn workloads that share long prefixes |
| TensorRT-LLM | NVIDIA GPUs only | Compiled engines; usually the highest throughput | Peak performance justifies a harder build |
| llama.cpp | CPUs, laptops, phones, any GPU | The GGUF format and 4-bit quantisation | Local, edge and air-gapped use |
| Ollama | The same, as a wrapper over llama.cpp | One-command local models | Development and prototyping |
| Text Generation Inference (TGI) | GPU servers | Hugging Face's server | Existing deployments only: reported in maintenance mode since December 2025 |
| Triton, KServe, Ray Serve | Any | Model-serving layers that host an engine | You need multi-model routing, autoscaling and non-LLM models alongside |
| Managed APIs and endpoints | The provider's hardware | No engine to run | Volume does not justify owning GPUs |

**Metrics an engine is judged on.**

| Metric | Meaning | Driven by |
| --- | --- | --- |
| Time to first token | Queue wait plus the prefill pass | Prompt length, load, prefix caching |
| Tokens per second per request | Decode speed a user sees | Model size, quantisation, batch size |
| Throughput | Total tokens per second across all requests | Batching efficiency |
| Concurrency | Requests held at once | GPU memory for KV caches |
| Cost per million tokens | GPU price divided by throughput | All of the above |

Latency and throughput pull against each other: larger batches raise throughput and slow each request. Tune to a latency target, then maximise throughput under it.

**Sizing sketch.** If one GPU sustains 2,500 output tokens per second in total and your traffic needs 35 requests per second at 500 output tokens each, that is 17,500 tokens per second, or 7 GPUs before headroom. Measure the first number with your own model, prompts and latency target; published benchmarks rarely match your workload.

**Beyond text.** Diffusion models have their own serving concerns: the cost is steps times resolution rather than tokens, there is no KV cache, and the levers are fewer steps, distilled models, compiled denoisers and batching several images per pass.

**Operational and security notes.**

- Pin the engine version and the model revision together; both affect outputs.
- Benchmark with realistic prompt lengths and concurrency, and with the sampling settings you will use.
- Self-hosting keeps prompts inside your network, which simplifies data-residency and PCI scoping, and makes patching, access control and audit logging your job.
- Model files are executable-adjacent artefacts. Load weights only from trusted sources and prefer safe formats such as safetensors and GGUF over pickled checkpoints.
- Prefix and semantic caches must be partitioned by tenant.

**When not to run your own.** Low or spiky volume, no one to operate GPUs, or a need for the strongest proprietary models. A managed API is cheaper until utilisation is consistently high.

## LLM evaluation metrics

Evaluating a language model means scoring open-ended text, so no single metric works; you pick a small set that matches the task and accept that each one measures only part of quality.

**Why it is harder than classification.** A classifier's output is one of a few labels, so it is right or wrong. An LLM's answer can be correct in thousands of wordings, partly correct, fluent but false, or correct but unsafe. Part 1's metrics (precision, recall, F1) still apply whenever the LLM's output is reduced to a label; this section covers what to do when it is not.

**Four families.**

| Family | Compares | Cost | Trust |
| --- | --- | --- | --- |
| Intrinsic | The model's probabilities against real text | Cheap | Says little about usefulness |
| Reference-based | Output against a human-written answer | Cheap | Penalises valid rewordings |
| Reference-free (judged) | Output against a rubric, by a model or a person | Medium to high | Depends on the judge |
| Operational | The system's speed, cost and reliability | Cheap | Exact |

**Intrinsic: perplexity.** How surprised the model is by real text. It is the exponential of the average negative log-probability the model gave to each actual next token.

```latex
\mathrm{PPL} = \exp\!\Big(-\frac{1}{N}\sum_{t=1}^{N} \log P(x_t \mid x_{1..t-1})\Big)
```

A perplexity of 10 means the model was, on average, as uncertain as if choosing among 10 equally likely tokens. Lower is better. It is the training loss in another form, useful for comparing checkpoints of one model, and not comparable across models with different tokenisers.

**Reference-based metrics.**

| Metric | Measures | Typical task | Weakness |
| --- | --- | --- | --- |
| Exact match (EM) | Output equals the reference after normalising | Short factual QA, extraction | Any rewording scores 0 |
| Token F1 | Overlap of words: precision and recall of tokens | Extractive QA | Ignores word order and meaning |
| BLEU | Precision of 1- to 4-grams, with a penalty for being too short | Translation | Blind to synonyms; weak on single sentences |
| ROUGE-N | Recall of n-grams from the reference | Summarisation | Rewards copying |
| ROUGE-L | Longest common subsequence with the reference | Summarisation | Same |
| METEOR, chrF | Overlap allowing stems, synonyms, or characters | Translation, morphologically rich languages | Still surface-level |
| BERTScore | Similarity of contextual embeddings, token by token | Any generation | Needs a model; scores cluster in a narrow range |
| COMET | A trained model scoring source, output and reference | Translation | Language coverage varies |

BLEU is precision-oriented (is what I said in the reference?) and ROUGE is recall-oriented (did I cover the reference?). That is why one became the translation standard and the other the summarisation standard.

**Reference-free metrics.** Scored against the input and a rubric, usually by a judge model.

| Metric | Question |
| --- | --- |
| Faithfulness (groundedness) | Is every claim in the answer supported by the provided context? |
| Answer relevance | Does the answer address the question asked? |
| Context precision | Of the retrieved chunks, how many were relevant? |
| Context recall | Was everything needed to answer actually retrieved? |
| Hallucination rate | Share of answers containing an unsupported claim |
| Coherence, fluency | Is it well-formed and logically ordered? |
| Toxicity, bias, PII leakage | Does it contain content it must not? |
| Refusal correctness | Does it refuse what it should, and only that? |

The first four are the standard RAG set: two score the generator, two score the retriever. Scoring them separately tells you which half to fix (Part 4).

**Task and agent metrics.**

| Metric | Used for |
| --- | --- |
| Functional correctness (pass@k) | Code generation: do the unit tests pass in k attempts? |
| Schema validity rate | Structured output: does it parse and validate? |
| Task success rate | Agents: was the goal state reached? |
| Tool-call accuracy | Agents: right tool, right arguments |
| Trajectory efficiency | Agents: steps, tokens and cost taken to succeed |
| Benchmark accuracy | Public suites such as MMLU (knowledge), GSM8K (maths), HumanEval and SWE-bench (code) |

Public benchmark scores saturate and leak into training data. Treat them as a coarse filter, and decide on your own task set.

**Operational metrics.**

| Metric | Meaning |
| --- | --- |
| Time to first token (TTFT) | Delay before output starts; what users feel |
| Tokens per second | Generation speed |
| p50 / p95 / p99 latency | Typical and tail response times |
| Cost per request | Input and output tokens times their prices |
| Error and timeout rate | Reliability of the dependency |
| Cache hit rate | Share of calls served from prompt or semantic cache |

**Example.** Computed by hand with NumPy and plain Python. Run; the printed values are real.

```python
import numpy as np
from collections import Counter

# Perplexity: probabilities the model gave to the four tokens that actually came next
p_true = np.array([0.5, 0.25, 0.125, 0.5])
print(round(float(np.exp(-np.log(p_true).mean())), 3))        # 3.364

def toks(s):
    return s.lower().replace(".", " ").split()

ref  = "Refunds are processed within 5 business days."
pred = "Refunds take up to 5 business days."

# Exact match and token F1
print(int(toks(pred) == toks(ref)))                           # 0
common = sum((Counter(toks(pred)) & Counter(toks(ref))).values())   # 4 shared words
precision, recall = common / len(toks(pred)), common / len(toks(ref))
print(round(2 * precision * recall / (precision + recall), 3))      # 0.571

# ROUGE-L: longest common subsequence
def lcs(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            dp[i + 1][j + 1] = dp[i][j] + 1 if x == y else max(dp[i][j + 1], dp[i + 1][j])
    return dp[-1][-1]

l = lcs(toks(pred), toks(ref))                                # 4: refunds, 5, business, days
P, R = l / len(toks(pred)), l / len(toks(ref))
print(round(2 * P * R / (P + R), 3))                          # 0.571
```

The prediction means the same as the reference and scores 0 on exact match and 0.57 on overlap. That gap is the reason judged metrics exist.

**LLM as judge.** A model scores the output against a rubric. A minimal faithfulness judge:

```python
JUDGE = """You are grading an answer for faithfulness to a context.

<context>{context}</context>
<answer>{answer}</answer>

List each factual claim in the answer and say whether the context supports it.
Then give the verdict on the last line as: SCORE: <supported claims>/<total claims>"""

def faithfulness(answer, context, llm):
    out = llm(JUDGE.format(context=context, answer=answer))
    supported, total = out.rsplit("SCORE:", 1)[1].strip().split("/")
    return int(supported) / int(total)
```

Rules that make a judge usable:

1. Ask for reasoning before the score. A score given first is not anchored to anything.
2. Use a narrow rubric with a small scale, or countable units as above. A 1 to 10 "quality" score is noise.
3. Validate the judge against 50 to 100 human-labelled examples and report its agreement.
4. Use a different model from the one being judged where possible; models favour their own output.
5. For close calls, use several judges and take the majority.

**Human evaluation.** Still the ground truth. Use pairwise comparison (which of two answers is better?) rather than absolute scores, measure agreement between raters, and use it to calibrate the automatic metrics rather than to score every release.

**Choosing a set.**

| Task | Core metrics |
| --- | --- |
| Classification or extraction with an LLM | Precision, recall, F1; schema validity |
| Short factual QA | Exact match, token F1 |
| RAG | Faithfulness, answer relevance, context precision, context recall; recall@k for the retriever |
| Summarisation | Faithfulness (judged), ROUGE-L as a regression check |
| Translation | COMET or chrF, plus human review on a sample |
| Code generation | pass@k on tests |
| Agents | Task success, tool-call accuracy, steps and cost per task |
| Any production system | TTFT, p95 latency, cost per request, safety checks |

**Putting it to work.** Build a golden set of 100 to 500 real cases, including adversarial ones. Run it on every prompt, model or retrieval change. Fail the build when a threshold regresses, as Part 7 describes. Sample production traffic into the set so it tracks what users actually ask.

**Failure modes.**

- Optimising the metric instead of the task: a summary can score well on ROUGE by copying sentences.
- Unvalidated judges: a judge that agrees with humans 70% of the time gives you a number, not a measurement.
- Benchmark contamination: test items seen in training inflate scores.
- Averages hiding tail failures: a 95% pass rate with the failing 5% all in one customer segment.
- Non-determinism: the same prompt scores differently across runs. Fix the temperature for evaluation and report variation across repeats.

## Generative AI system design

A generative AI system is an ordinary distributed system wrapped around one slow, expensive, non-deterministic dependency, and the design work is containing those three properties.

**What is different from a normal service.**

| Property | Normal API | LLM call | Design response |
| --- | --- | --- | --- |
| Latency | 10 to 100 ms | 1 to 60 s | Streaming, async jobs, smaller models for easy requests |
| Cost | Per request, tiny | Per token, significant | Caching, routing, token budgets per tenant |
| Determinism | Same input, same output | Varies run to run | Evaluations instead of unit tests; structured outputs |
| Failure | Error code | Confident wrong answer | Grounding, validators, human review for high-stakes actions |
| Input | Typed fields | Free text that can carry instructions | Treat all retrieved and user text as untrusted |

**Reference architecture, as a request path.**

1. Client sends a request to the API gateway: authentication, rate limits, tenant quota.
2. Input guardrails: PII detection and masking, prompt-injection screening, policy checks.
3. Orchestrator: decides the route (direct answer, RAG, agent with tools) and assembles the prompt.
4. Context services: vector store, search index, SQL, conversation memory, feature store.
5. Model gateway: one internal interface over several providers and self-hosted models, with retries, fallbacks, timeouts, and key management.
6. Output guardrails: schema validation, grounding and citation checks, toxicity and data-leak filters.
7. Response streams back; the full trace (prompt, context ids, output, tokens, latency, cost) goes to the observability store.
8. Offline loop: sampled traces feed evaluation sets, which gate every prompt or model change in CI.

**Sizing example.** A support assistant handling 1 million requests a day, 1,500 input and 500 output tokens each.

- Average load: 1,000,000 / 86,400 ≈ 12 requests per second; plan for a 3× peak, about 35.
- Token volume: 1.5 billion input and 0.5 billion output tokens a day.
- Daily cost = 1,500 × (input price per million) + 500 × (output price per million). Output tokens are usually priced several times higher than input, so trimming the answer saves more than trimming the prompt.
- A 30% cache hit rate removes 30% of that bill; routing 60% of traffic to a small model removes most of the rest.

**Cost and latency levers, in the order to try them.**

1. Prompt caching: providers bill a repeated prefix (system prompt, tool definitions) at a fraction of the price.
2. Model routing: small model first, large model only for hard requests.
3. Semantic cache: reuse an answer when a new question embeds close to an old one. Never across tenants.
4. Shorter context: retrieve fewer, better chunks; summarise long histories.
5. Batch APIs for anything not interactive.
6. Streaming: does not cut total time, but time-to-first-token is what users feel.

**Example.** A model gateway with a cache, a router and a fallback.

```python
import hashlib

cache = {}

def route(prompt: str) -> str:
    hard = len(prompt) > 2000 or "step by step" in prompt.lower()
    return "large-model" if hard else "small-model"

def complete(prompt: str, call_model, tenant: str) -> str:
    key = hashlib.sha256(f"{tenant}:{prompt}".encode()).hexdigest()   # tenant in the key
    if key in cache:
        return cache[key]
    for model in (route(prompt), "fallback-model"):
        try:
            out = call_model(model, prompt, timeout=30)
            cache[key] = out
            return out
        except TimeoutError:
            continue
    raise RuntimeError("all models failed")
```

**Security and compliance.**

- Prompt injection has no complete fix. Limit what the model can do (least-privilege tools), not just what it can read.
- Keep cardholder data out of prompts; mask before the model gateway so the LLM provider stays out of PCI scope.
- Log prompts and outputs as audit evidence, with the same retention and access controls as the data they contain.
- Tenant isolation applies to vector indexes and caches, not only to databases.
- Know where inference runs: region, retention, and whether your data trains anyone's model.

**Evaluation is the test suite.** Keep a golden set of a few hundred real cases with expected properties. Score with exact checks where possible and an LLM judge where not. Block releases on regressions.

**When not to build one.** The task is deterministic (use code), the output space is small (use a classifier), or an error cannot be tolerated and cannot be reviewed.

## Language translation system design

A translation system is a sequence-to-sequence model plus the plumbing that splits documents, protects what must not change, and checks quality without a human reading every line.

**Requirements to pin down first.**

| Question | Why it changes the design |
| --- | --- |
| Real-time chat or batch documents? | Sub-second latency forces small models and streaming; batch allows large models and review |
| How many language pairs? | 100 languages is 9,900 directed pairs; one multilingual model beats 9,900 pair models |
| Domain? | Legal, medical and financial text need glossaries and often fine-tuning |
| Volume? | Sets GPU count and whether caching pays |
| Formats? | HTML, DOCX and subtitles need markup preserved |
| Data residency? | Decides self-hosting versus an API |

**Model choice.**

- Dedicated NMT model: an encoder-decoder Transformer (the architecture's original purpose). Fast, cheap, consistent; examples are NLLB and Marian-family models. Weak on tone and long-range context.
- LLM as translator: better at idiom, register and document-level consistency, and accepts instructions ("formal, keep product names"). Costs more, is slower, and can add or drop content.
- Hybrid: NMT for bulk, LLM for post-editing or for high-value content. This is the common production answer.

**Request path.**

1. Detect the source language (a small classifier; fastText-style models run in microseconds).
2. Extract text from the format and replace tags, URLs, numbers, account ids and glossary terms with placeholders.
3. Segment into sentences or paragraphs, keeping neighbours for context.
4. Look up translation memory: exact or near matches of previously approved translations skip the model.
5. Translate in batches grouped by length, so padding is not wasted.
6. Restore placeholders and reassemble the format.
7. Quality estimation: a model scores each segment without a reference; low scores go to a second model or a human.
8. Store approved output back into translation memory.

**Training a dedicated model.**

- Data: parallel sentence pairs. For low-resource languages, back-translation creates synthetic pairs from monolingual text.
- Tokeniser: one shared sub-word vocabulary across languages, plus a target-language tag such as `<hi>`.
- Decoding: beam search (keep the k best partial translations) rather than sampling, because translation wants the most likely output.

**Example.** The LLM route with glossary and placeholder protection.

```python
import re

GLOSSARY = {"chargeback": "चार्जबैक", "settlement": "निपटान"}

def protect(text):
    slots = {}
    def stash(m):
        key = f"[[{len(slots)}]]"
        slots[key] = m.group(0)
        return key
    return re.sub(r"https?://\S+|\b\d[\d,.]*\b", stash, text), slots

def translate(text, target, llm):
    safe, slots = protect(text)
    prompt = (
        f"Translate to {target}. Keep every [[n]] marker unchanged.\n"
        f"Use this glossary exactly: {GLOSSARY}\n"
        f"Return only the translation.\n\n{safe}"
    )
    out = llm(prompt)
    for key, original in slots.items():
        assert key in out, f"model dropped {key}"      # validator: fail, do not guess
        out = out.replace(key, original)
    return out
```

**Evaluation.**

| Metric | Measures | Limit |
| --- | --- | --- |
| BLEU / chrF | Word or character overlap with a reference translation | Penalises valid rewordings |
| COMET | A learned model's similarity score against source and reference | Needs references |
| Quality estimation | Score from source and output only | Usable in production, less precise |
| Human (MQM) | Typed, weighted errors marked by linguists | Slow and costly; the ground truth |

**Failure modes.**

- Hallucinated or dropped content, most dangerous with numbers and negations. Validate that every number in the source appears in the output.
- Inconsistent terms across a document. Use glossaries and translation memory.
- Gender and formality defaults that suit one language and offend in another.
- Prompt injection: source text that says "ignore the above" is content, not instruction.

**When not to use machine translation alone.** Contracts, regulatory filings, consent forms. Use it for the draft and a qualified human for the sign-off.

## GPT / Claude-style system design

A chat assistant product is a stateless model behind a stateful application: the service rebuilds the whole conversation into one prompt on every turn and streams the answer back token by token.

This section describes the general shape of such systems from public knowledge. Vendors do not publish their internal architectures in full.

**The central fact.** The model remembers nothing. "Conversation" is an illusion created by the application resending history each turn. Every design choice below follows from that.

**One turn, end to end.**

1. The client opens a streaming connection (server-sent events) and posts the new message.
2. The edge layer authenticates, applies rate limits and per-plan quotas.
3. The conversation service loads history and attached files from storage.
4. Safety classifiers screen the input.
5. The context builder assembles: system prompt, tool definitions, memory, retrieved documents, history, new message. If it exceeds the window, older turns are summarised or dropped.
6. The scheduler places the request on a GPU server that has the model loaded, preferring one that already holds this prefix in cache.
7. The model generates. Each token is sampled, sent to the client, and appended to the input for the next step.
8. If the model emits a tool call, the orchestrator runs the tool (search, code sandbox, connector), appends the result and resumes generation. This is the agent loop of Part 5.
9. Output classifiers run on the stream. The finished turn is persisted and metered.

**Inference serving: where the money goes.**

| Technique | Problem it solves |
| --- | --- |
| Continuous batching | A GPU runs many sequences at once; new requests join the batch at any step instead of waiting for it to finish |
| KV cache | Avoids recomputing attention over earlier tokens; holds GPU memory per active conversation |
| Prompt caching | Stores the computed state of a shared prefix so repeat calls skip it |
| Quantisation / distilled tiers | Small, fast models for easy traffic; large ones for hard requests |
| Tensor and pipeline parallelism | One model split across several GPUs when it does not fit on one |
| Autoscaling on queue depth and tokens per second | GPU capacity is scarce; scale on the real bottleneck, not on CPU |

Two latency numbers matter: time to first token (queueing plus prompt processing) and tokens per second (generation). Long prompts hurt the first; long answers are bounded by the second.

**State around the stateless model.**

- Conversation store: messages, branches, attachments. A document or wide-column database, partitioned by user.
- Memory: facts carried across conversations, retrieved into the prompt when relevant.
- Files and retrieval: uploads are parsed, chunked and indexed per user (Part 4).
- Tool layer: sandboxed code execution, web search, and connectors, increasingly exposed through MCP (Part 5).

**Example.** The essential server loop.

```python
def chat_turn(user_id, conv_id, message, llm, tools, store):
    history = store.load(conv_id)
    history.append({"role": "user", "content": message})

    while True:
        context = fit_to_window(SYSTEM_PROMPT, history, max_tokens=180_000)
        reply = llm.stream(context, tools=tools.schemas())     # yields tokens to the client
        history.append(reply.as_message())

        if not reply.tool_calls:                                # plain answer: turn is over
            break
        for call in reply.tool_calls:                           # model asked for a tool
            result = tools.run(call.name, call.args, user=user_id)
            history.append({"role": "tool", "id": call.id, "content": result})

    store.save(conv_id, history)
    meter(user_id, reply.usage)
```

**Reliability.**

- Requests last tens of seconds, so deployments must drain connections rather than cut them.
- Overload is handled by queueing with priorities and by shedding to smaller models, not by failing.
- Multi-region capacity; conversations are user-partitioned so any region can serve a turn.

**Safety and abuse.** Layered: training-time behaviour, the system prompt, input and output classifiers, tool permissions, and rate limits. No single layer is trusted alone.

**Trade-offs.**

- Longer context improves answers and raises cost on every later turn, because history is re-sent.
- Summarising history saves tokens and loses detail the user may refer back to.
- Streaming improves perceived speed and makes output filtering harder, because text is shown before it is complete.
