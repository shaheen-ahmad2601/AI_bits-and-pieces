# LLM Internals: From Prompt to Response

### A first-principles textbook for software engineers

> **Who this is for:** an experienced developer (Python, TypeScript, backend) who is new to neural networks and the math behind them.
> **What you'll get:** every step a Large Language Model (LLM) takes, from the raw string you type to the text it sends back. Each step comes with formulas, worked numbers, tensor shapes, code, and diagrams.
> **Ground rule:** nothing is hidden behind "the model processes the input." If a number changes, we show how.

---

## How to Read This Guide

- **Read in order.** Each chapter uses ideas from the one before it. One change from the order you asked for: **vector math (Chapter 2) comes before embeddings (Chapter 3)**, because embeddings are hard to follow until you know what a vector and a dot product are.
- **Do the arithmetic by hand at least once.** The small examples are sized so you can check them on paper. I computed all of them with NumPy, so you can trust them as answers.
- **Run the code.** Every NumPy snippet runs on its own (`pip install numpy`). PyTorch snippets need `pip install torch`.
- **Look for these markers:**
  - 🧠 **Intuition**: the mental model
  - ⚠️ **Misconception**: something people commonly get wrong
  - 🏋️ **Training vs 🚀 Inference**: where the two differ
  - ✏️ **Exercise**: practice problem (answers at the end of the chapter)

### Our running example

Throughout the book we follow this sentence:

```
"The cat sat on the mat"
```

We'll turn it into tokens, then IDs, then vectors, then push it through attention and feed-forward layers, and finally predict the next token.

### The dimensions we use

Real models are huge. To keep examples readable, we use a **toy model** whose shapes match real ones in structure but not size:

| Symbol | Meaning | Toy value | GPT-2 small | Llama-2-7B |
|---|---|---|---|---|
| `V` | vocabulary size | 10 | 50,257 | 32,000 |
| `T` | sequence length (tokens) | 6 | ≤1,024 | ≤4,096 |
| `B` | batch size | 1 | any | any |
| `d_model` | vector width per token | 8 (sometimes 4) | 768 | 4,096 |
| `n_heads` | attention heads | 2 | 12 | 32 |
| `d_head` | width per head = `d_model / n_heads` | 4 (sometimes 2) | 64 | 128 |
| `d_ff` | feed-forward hidden width | 32 | 3,072 | 11,008 |
| `L` | number of transformer layers | 2 | 12 | 32 |

---

## Table of Contents

- [Chapter 0 — The Big Picture](#chapter-0--the-big-picture)
- [Chapter 1 — Tokenization: How Text Becomes Numbers](#chapter-1--tokenization-how-text-becomes-numbers)
- [Chapter 2 — Vector Mathematics: The Language of the Model](#chapter-2--vector-mathematics-the-language-of-the-model)
- [Chapter 3 — Embeddings: How Numbers Become Meaning](#chapter-3--embeddings-how-numbers-become-meaning)
- [Chapter 4 — The Transformer Architecture](#chapter-4--the-transformer-architecture)
- [Chapter 5 — Self-Attention, Step by Step](#chapter-5--self-attention-step-by-step)
- [Chapter 6 — Multi-Head Attention](#chapter-6--multi-head-attention)
- [Chapter 7 — The Complete Forward Pass](#chapter-7--the-complete-forward-pass)
- [Chapter 8 — Logits and Probabilities](#chapter-8--logits-and-probabilities)
- [Chapter 9 — Text Generation and Decoding](#chapter-9--text-generation-and-decoding)
- [Chapter 10 — How Neural Networks Learn](#chapter-10--how-neural-networks-learn)
- [Chapter 11 — LLM Training Stages](#chapter-11--llm-training-stages)
- [Chapter 12 — Inference Engineering](#chapter-12--inference-engineering)
- [Chapter 13 — Advanced Internals and Limitations](#chapter-13--advanced-internals-and-limitations)
- [Chapter 14 — Capstone: A Complete Mini-GPT in NumPy](#chapter-14--capstone-a-complete-mini-gpt-in-numpy)
- [Appendix A — Misconceptions Cheat Sheet](#appendix-a--misconceptions-cheat-sheet)
- [Appendix B — Glossary](#appendix-b--glossary)
- [Appendix C — Where to Go Next](#appendix-c--where-to-go-next)

---

## Chapter 0 — The Big Picture

Before the details, here is the whole journey in one place. Come back to this diagram whenever you lose your bearings.

```mermaid
flowchart TD
    A["User prompt (string)<br/>'The cat sat on the'"] --> B["Tokenizer<br/>string → token IDs<br/>[464, 3797, 3332, 319, 262]"]
    B --> C["Embedding lookup<br/>IDs → vectors<br/>shape (T, d_model)"]
    C --> D["+ Position information<br/>(learned / sinusoidal / RoPE)"]
    D --> E["Transformer block 1<br/>attention + feed-forward"]
    E --> F["Transformer block 2 … L"]
    F --> G["Final LayerNorm"]
    G --> H["Unembedding (LM head)<br/>vector → one score per vocab word<br/>shape (T, V)"]
    H --> I["Take last position's logits<br/>shape (V,)"]
    I --> J["Softmax + sampling<br/>(temperature, top-k, top-p)"]
    J --> K["Next token ID e.g. 2603 ('mat')"]
    K --> L{"Stop?<br/>EOS / max tokens"}
    L -- no --> M["Append token to input"] --> B2["(reuse KV cache)"] --> E
    L -- yes --> N["Detokenize → response string"]
```

### The one sentence that explains an LLM

> **An LLM is a function that takes a list of token IDs and returns a probability distribution over which token comes next.**

That's it. Everything else in this book is about:

1. **How that function is built** (Chapters 1–8): tokenizer, embeddings, attention, feed-forward layers, output projection.
2. **How we call it repeatedly to write text** (Chapter 9): pick a token, append it, call again.
3. **How the function's numbers (weights) are learned** (Chapters 10–11): show it trillions of tokens and nudge the weights to make the right next token more likely.
4. **How to run it fast and cheaply** (Chapters 12–13).

### A software-engineering analogy

| Software concept | LLM equivalent |
|---|---|
| A pure function `f(input) → output` | The forward pass: `f(token_ids) → next-token probabilities` |
| The function's source code | The **architecture** (transformer), the same for every model of a family |
| Configuration constants baked into the binary | The **weights/parameters**: billions of floats, learned rather than written by hand |
| A `while` loop calling the function | **Autoregressive generation** |
| Compilation | **Training**: an optimization process that "writes" the constants |
| A memoization cache | The **KV cache** |

🧠 **Intuition.** Nobody programs the model to know French or Python. Engineers write the *shape* of the function (maybe ~500 lines of PyTorch). Training then fills in billions of numbers so that the function predicts text well. Knowledge ends up stored, in a distributed way, in those numbers.

### Training vs inference, at a glance

| | 🏋️ Training | 🚀 Inference |
|---|---|---|
| Goal | Change weights so predictions improve | Use fixed weights to generate text |
| Input | Huge batches of known text | Your prompt |
| Predictions per pass | One per position, all at once (parallel) | Effectively one new token per pass |
| Needs gradients? | Yes (backpropagation) | No |
| Memory hog | Weights + gradients + optimizer state + activations | Weights + KV cache |
| Output | Updated weights | Generated tokens |

---

## Chapter 1 — Tokenization: How Text Becomes Numbers

### 1.1 Why we can't feed text directly

Neural networks only do arithmetic: multiplications and additions on numbers. A string like `"cat"` is not a number. We need a **reversible mapping** from text to a sequence of integers, and back again.

There are three obvious options:

| Approach | Units for "The cat sat" | Problem |
|---|---|---|
| **Characters** | `T,h,e, ,c,a,t, ,s,a,t` (11 units) | Sequences get very long; each unit carries little meaning; attention cost grows with length squared (Chapter 5) |
| **Whole words** | `The, cat, sat` (3 units) | The vocabulary explodes (every name, typo, URL, code identifier); unknown words become `<UNK>` and the information is lost |
| **Subwords** ✅ | `The, ▁cat, ▁sat` | A good middle ground: common words are one token, rare words split into known pieces |

Modern LLMs use **subword tokenization**.

### 1.2 Key vocabulary

- **Token**: one unit of text in the model's vocabulary, such as `"The"`, `" cat"`, `"ing"`, `"{"`, or a single byte.
- **Vocabulary**: the fixed list of every token the model knows. Its size is `V`, usually 32k–256k.
- **Token ID**: the token's **index** in that list. An integer from `0` to `V-1`.
- **Tokenizer**: the program that converts `string ↔ list[int]`. It is separate from the neural network, and it is trained before the model.

⚠️ **Misconception: "A token ID means something."**
A token ID is **just an array index**, like a row number in a database table. ID 3797 is not "bigger" or "more" than ID 464. The number carries no meaning at all. It only tells the model *which row of the embedding table to read* (Chapter 3). Swap two IDs consistently in both the tokenizer and the embedding table and the model behaves exactly the same.

### 1.3 Byte-Pair Encoding (BPE), step by step

BPE is used by GPT-2/3/4, Llama, Mistral, and most other modern models. The idea: **start with single characters (or bytes), then repeatedly merge the most frequent adjacent pair into a new token.**

#### Training the tokenizer (done once, before model training)

Toy corpus with word frequencies:

```
"low"    ×5
"lower"  ×2
"newest" ×6
"widest" ×3
```

**Step 0: split everything into characters.** We add an end-of-word marker `_` so the tokenizer can tell `"est"` at the end of a word from `"est"` in the middle.

```
l o w _        ×5
l o w e r _    ×2
n e w e s t _  ×6
w i d e s t _  ×3
```

Initial vocabulary: `{l, o, w, e, r, n, s, t, i, d, _}` (11 tokens)

**Step 1: count every adjacent pair, weighted by word frequency.**

| Pair | Count | Where it comes from |
|---|---|---|
| `e s` | 6 + 3 = **9** | newest, widest |
| `s t` | 6 + 3 = **9** | newest, widest |
| `t _` | 6 + 3 = **9** | newest, widest |
| `l o` | 5 + 2 = 7 | low, lower |
| `o w` | 5 + 2 = 7 | low, lower |
| `w e` | 2 + 6 = 8 | lower, newest |
| ... | ... | ... |

There's a tie at 9; we break it by taking the first one, **`e s` → `es`**.

```
l o w _          ×5
l o w e r _      ×2
n e w es t _     ×6
w i d es t _     ×3
```

**Step 2: count again.** Now `es t` appears 9 times, so merge **`es t` → `est`**.

**Step 3:** `est _` appears 9 times, so merge **`est _` → `est_`**.

**Step 4:** `l o` appears 7 times, so merge **`l o` → `lo`**. Then `lo w` (7) gives **`low`**, and so on.

After N merges, the vocabulary is the 11 base symbols plus N merged tokens. The tokenizer saves two things:

1. **The vocabulary**: `token string → ID`
2. **The ordered merge list**: `[(e,s), (es,t), (est,_), (l,o), (lo,w), ...]`

#### Using the tokenizer (encoding new text)

To encode `"lowest"`:

```
l o w e s t _          start with characters
l o w es t _           apply merge #1 (e,s)
l o w est _            apply merge #2 (es,t)
l o w est_             apply merge #3 (est,_)
lo w est_              apply merge #4 (l,o)
low est_               apply merge #5 (lo,w)
→ tokens: ["low", "est_"]
```

The word `"lowest"` never appeared in training, yet it encodes cleanly into two meaningful pieces. **This is why subword tokenizers never hit an unknown word.**

#### Byte-level BPE

GPT-2 and later run BPE on **UTF-8 bytes** instead of characters. The base vocabulary is the 256 possible byte values, so *any* string (emoji, Chinese, binary garbage) can be encoded. In the worst case each byte becomes its own token.

#### Runnable toy BPE trainer

```python
from collections import Counter

def get_pair_counts(words: dict[tuple, int]) -> Counter:
    """Count adjacent symbol pairs, weighted by word frequency."""
    pairs = Counter()
    for symbols, freq in words.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += freq
    return pairs

def merge_pair(words, pair):
    """Replace every occurrence of `pair` with the merged symbol."""
    merged = {}
    for symbols, freq in words.items():
        out, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                out.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        merged[tuple(out)] = freq
    return merged

corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
words = {tuple(w) + ("_",): f for w, f in corpus.items()}

merges = []
for step in range(6):
    pairs = get_pair_counts(words)
    best = max(pairs, key=pairs.get)          # most frequent pair
    merges.append(best)
    words = merge_pair(words, best)
    print(f"merge {step+1}: {best} -> {''.join(best)}")
print(words)
```

### 1.4 WordPiece (BERT) and other algorithms

| Algorithm | Used by | How it chooses merges |
|---|---|---|
| **BPE** | GPT family, Llama, Mistral | Merge the **most frequent** pair |
| **WordPiece** | BERT, DistilBERT | Merge the pair that most increases training-data likelihood: score = `count(ab) / (count(a) × count(b))`. This prefers pairs that appear together *more than chance would predict*, not merely pairs that are common |
| **Unigram LM** | T5, ALBERT (via SentencePiece) | Start with a big vocabulary and **prune** tokens that contribute least to likelihood |
| **SentencePiece** | Llama 1/2, T5 | A *library/framework*, not an algorithm. It runs BPE or Unigram directly on raw text and treats spaces as the symbol `▁`, so no pre-splitting on spaces is needed |

WordPiece marks continuation pieces with `##`: `"playing"` → `["play", "##ing"]`.

### 1.5 Our running example, tokenized

With the GPT-2 tokenizer:

```
"The cat sat on the mat"
→ ["The", " cat", " sat", " on", " the", " mat"]
→ [464,   3797,   3332,   319,   262,    2603]
```

Notes:

- **The leading space belongs to the token.** `" cat"` (with a space) and `"cat"` (without) are *different tokens with different IDs*. That's why tokenization is sensitive to whitespace.
- `"The"` (ID 464) and `" the"` (ID 262) are also different tokens: capitalization and spacing both matter.

You can verify this yourself:

```python
# pip install tiktoken
import tiktoken
enc = tiktoken.get_encoding("gpt2")
ids = enc.encode("The cat sat on the mat")
print(ids)                                # [464, 3797, 3332, 319, 262, 2603]
print([enc.decode([i]) for i in ids])     # ['The', ' cat', ' sat', ' on', ' the', ' mat']
print(enc.n_vocab)                        # 50257
```

### 1.6 Special tokens

Special tokens are reserved IDs that mark structure rather than text:

| Token (examples) | Purpose |
|---|---|
| `<|endoftext|>`, `</s>`, `<eos>` | **End of sequence.** In training it separates documents; in generation, producing it means "stop" |
| `<s>`, `<bos>` | **Beginning of sequence** |
| `<pad>` | **Padding**: filler so sequences in a batch have equal length (masked out so it has no effect) |
| `<unk>` | Unknown (rare in byte-level BPE, because nothing is ever unknown) |
| `[CLS]`, `[SEP]`, `[MASK]` | BERT-specific: classification summary, separator, masked-word training |
| `<|im_start|>`, `<|im_end|>`, `[INST]` | **Chat-template** markers that separate system / user / assistant turns |

#### Chat templates: how "conversations" become one token stream

The model has no built-in idea of "messages." A chat is **flattened into a single string** with special markers. For example (ChatML style):

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What sat on the mat?<|im_end|>
<|im_start|>assistant
```

The model then continues the text from there. It learned during fine-tuning (Chapter 11) that text after `assistant\n` should be a helpful reply that ends with `<|im_end|>`.

⚠️ **Misconception:** "The model sees my messages separately." It doesn't. It sees one long token sequence. The "roles" exist only because of these markers and the training that taught the model what they mean.

### 1.7 The context window

The **context window** is the maximum number of tokens (prompt + generated output) that the model can process at once, for example 4,096, 128k, or 1M.

Why is there a limit?

1. **Position information** (Chapter 3) was trained on sequences up to a certain length. Beyond it the model sees positions it never learned.
2. **Compute**: attention compares every token with every other token, so cost grows as `O(T²)` (Chapter 5).
3. **Memory**: the KV cache grows linearly with `T` (Chapter 12).

Rough conversions for English: **1 token ≈ 4 characters ≈ 0.75 words**. Code, non-English text, and numbers usually need more tokens per word.

### 1.8 Consequences of tokenization you've probably noticed

- **Counting letters is hard.** `"strawberry"` might be the tokens `["str", "aw", "berry"]`. The model never "sees" individual `r`s, only token IDs.
- **Arithmetic is awkward.** `"12345"` might be split as `["123", "45"]`. Digit grouping is inconsistent, so learning column arithmetic is harder.
- **Non-English costs more.** A sentence in Hindi might use 3–5× more tokens than the same sentence in English, which means more cost and less effective context.
- **Trailing spaces change behavior.** `"Hello "` ends with a lone space token, which is rare in training data, so completions can get strange.

### 1.9 Shape summary

```
Input:   str                                      "The cat sat on the mat"
Output:  list[int] → tensor of shape (T,)         [464, 3797, 3332, 319, 262, 2603]   T = 6
Batched: tensor of shape (B, T), dtype int64       [[464, 3797, 3332, 319, 262, 2603]]  B = 1
```

✏️ **Exercises**

1. Continue the BPE example: after the merges `es`, `est`, `est_`, `lo`, `low`, what is the next merge?
2. Why can byte-level BPE never produce an `<unk>` token?
3. A model has a 4,096-token context window. Your prompt is 3,900 tokens. What is the most the model can generate?
4. Why are `" the"` and `"The"` different token IDs, and what does that suggest about how the model must learn their relationship?

<details><summary>Answers</summary>

1. Count the pairs in `low_ ×5`, `low e r _ ×2`, `n e w est_ ×6`, `w i d est_ ×3`: `low _` = 5, `n e`, `e w`, `w est_` = 6 each, `low e` = 2, `w i`, `i d`, `d est_` = 3 each. The highest is **6**, a tie between `n e`, `e w` and `w est_`; with first-seen tie-breaking it's `(n, e)`. (The real tie-break rule depends on the implementation.)
2. Its base vocabulary contains all 256 byte values, and every string is a sequence of bytes, so the worst case is one token per byte.
3. 4,096 − 3,900 = **196 tokens** (fewer if the template adds special tokens).
4. The tokenizer treats them as unrelated symbols. The model has to *learn* from data that their embeddings should be similar (Chapter 3).
</details>

---
## Chapter 2 — Vector Mathematics: The Language of the Model

Everything inside an LLM is one of four operations: **lookups, matrix multiplications, element-wise functions, and normalizations.** This chapter gives you exactly the math you need, with nothing extra.

### 2.1 Scalars, vectors, matrices, tensors

| Name | What it is | Python analogy | Shape | Example |
|---|---|---|---|---|
| **Scalar** | One number | `float` | `()` | `3.7` |
| **Vector** | An ordered list of numbers | `list[float]` | `(n,)` | `[0.9, 0.8, 0.1]` |
| **Matrix** | A 2-D grid of numbers | `list[list[float]]` | `(rows, cols)` | a 3×4 table |
| **Tensor** | An array with any number of axes | nested lists, N levels deep | `(a, b, c, ...)` | `(batch, tokens, d_model)` |

A **dimension** (in the vector sense) is one slot of a vector. `[0.9, 0.8, 0.1]` is a **3-dimensional vector**. The word "dimension" is also used for a tensor *axis*, as in "a 3-D tensor." Context tells you which meaning is intended.

🧠 **Intuition: why vectors?** Think of a vector as a set of coordinates for a point in space. In 2-D, `[3, 4]` is a point 3 right and 4 up. An LLM places each token at a point in, say, 4,096-D space. **Similar meanings end up near each other.** We can't picture 4,096 dimensions, but the math works identically to 2-D and 3-D.

Why so many dimensions? Each dimension is like a column in a feature table. With 3 columns you can only describe "animal-ness," "size," and "vehicle-ness." With 4,096 you can encode grammar, tense, topic, sentiment, formality, and thousands of subtle features at once. (In practice, features don't map neatly to single dimensions; they're spread across *directions*, which are combinations of dimensions.)

### 2.2 Vector addition and scaling

**Addition** is element-wise:

$$\mathbf{a} + \mathbf{b} = [a_1 + b_1,\ a_2 + b_2,\ \dots,\ a_n + b_n]$$

`[1, 2] + [3, 4] = [4, 6]`

**Scaling** multiplies every element by a scalar `c`:

$$c\mathbf{a} = [c\,a_1,\ c\,a_2,\ \dots]$$

`0.5 × [4, 6] = [2, 3]`

**Where LLMs use these:** adding position information to token embeddings (Ch. 3), residual connections (Ch. 4), and taking weighted sums of value vectors in attention (Ch. 5).

### 2.3 The dot product, the most important operation in this book

**Formula:**

$$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{n} a_i\, b_i = a_1 b_1 + a_2 b_2 + \dots + a_n b_n$$

- `a`, `b`: two vectors of the **same length** `n`
- `a_i`: the i-th element of `a`
- The result is a **single number** (a scalar)

**Worked example:**

```
a = [1, 2, 3]
b = [4, 5, 6]
a · b = 1×4 + 2×5 + 3×6 = 4 + 10 + 18 = 32
```

**What it means.** The dot product measures **how much two vectors point in the same direction**, scaled by their lengths:

- Large positive: they point the same way (similar)
- About zero: perpendicular (unrelated)
- Large negative: opposite directions

🧠 **Intuition as a "match score."** Suppose a vector encodes features `[is_animal, is_small, is_vehicle]`:

```
cat = [0.9, 0.8, 0.1]
dog = [0.8, 0.9, 0.2]
car = [0.1, 0.2, 0.9]

cat · dog = 0.72 + 0.72 + 0.02 = 1.46   ← high: they share features
cat · car = 0.09 + 0.16 + 0.09 = 0.34   ← low:  few shared features
```

**This is exactly how attention decides which tokens to look at (Chapter 5):** a dot product between a "what I'm looking for" vector and a "what I contain" vector.

### 2.4 Vector length (norm) and cosine similarity

The **length** (L2 norm) of a vector is its distance from the origin, by Pythagoras:

$$\|\mathbf{a}\| = \sqrt{a_1^2 + a_2^2 + \dots + a_n^2} = \sqrt{\mathbf{a}\cdot\mathbf{a}}$$

`‖[3, 4]‖ = √(9 + 16) = 5`

The dot product mixes up *direction* and *length*. A very long vector gets high dot products with everything. **Cosine similarity** removes the length and keeps only direction:

$$\cos(\theta) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|}$$

The result always lies between −1 (opposite) and +1 (identical direction).

**Worked example:**

```
‖cat‖ = √(0.81 + 0.64 + 0.01) = √1.46 = 1.2083
‖dog‖ = √(0.64 + 0.81 + 0.04) = √1.49 = 1.2207
‖car‖ = √(0.01 + 0.04 + 0.81) = √0.86 = 0.9274

cos(cat, dog) = 1.46 / (1.2083 × 1.2207) = 0.990   ← nearly the same direction
cos(cat, car) = 0.34 / (1.2083 × 0.9274) = 0.303
```

**Where it's used:** comparing embeddings (semantic search, RAG retrieval). Inside the transformer, attention uses the raw **dot product** (scaled), not the cosine. Chapter 5 explains why.

### 2.5 Matrices and matrix multiplication

A matrix `W` of shape `(m, n)` has `m` rows and `n` columns.

**Matrix multiplication** `C = A @ B` requires:

$$A: (m, k), \quad B: (k, n) \quad\Rightarrow\quad C: (m, n)$$

$$C_{ij} = \sum_{p=1}^{k} A_{ip}\,B_{pj}$$

In words: **entry `(i, j)` of `C` is the dot product of row `i` of `A` with column `j` of `B`.** The inner sizes (`k`) must match, and they "cancel out."

**Worked example:**

```
A = [[1, 2, 3],        B = [[ 7,  8],
     [4, 5, 6]]             [ 9, 10],
     shape (2, 3)           [11, 12]]
                            shape (3, 2)

C[0,0] = row0(A) · col0(B) = 1×7 + 2×9 + 3×11 = 7 + 18 + 33 = 58
C[0,1] = row0(A) · col1(B) = 1×8 + 2×10 + 3×12 = 8 + 20 + 36 = 64
C[1,0] = row1(A) · col0(B) = 4×7 + 5×9 + 6×11 = 28 + 45 + 66 = 139
C[1,1] = row1(A) · col1(B) = 4×8 + 5×10 + 6×12 = 32 + 50 + 72 = 154

C = [[ 58,  64],
     [139, 154]]    shape (2, 2)
```

🧠 **Intuition: a matrix is a function that transforms vectors.** Multiplying a vector of size `k` by a `(k, n)` matrix produces a vector of size `n`. Each output element is a dot product, a different "weighted recipe" of the input elements. **A neural network "layer" is mostly this: `output = input @ W`.** The weights `W` are the learned recipes.

🧠 **Why matrices instead of loops?** Multiplying `(T, d) @ (d, d)` transforms *all T tokens at once*. GPUs have thousands of cores built for exactly this operation, which is why LLMs run on GPUs.

**Cost:** `(m, k) @ (k, n)` takes `m × k × n` multiply-adds. Remember this; it's how we estimate compute in Chapter 12.

### 2.6 The transpose

The **transpose** `Aᵀ` flips a matrix over its diagonal: rows become columns.

```
A = [[1, 2, 3],          Aᵀ = [[1, 4],
     [4, 5, 6]]                [2, 5],
     shape (2, 3)              [3, 6]]   shape (3, 2)
```

$$(A^\top)_{ij} = A_{ji}$$

**Why attention needs it.** We have a matrix `Q` of shape `(T, d)` (one query per token) and `K` of shape `(T, d)` (one key per token). We want *every query dotted with every key*. `Q @ K` fails, because `(T, d) @ (T, d)` has mismatched inner sizes. But:

$$Q K^\top : (T, d) @ (d, T) = (T, T)$$

Entry `(i, j)` = row `i` of `Q` · row `j` of `K` = **how much token `i` should attend to token `j`.** One matrix multiplication computes every pairwise score.

### 2.7 Tensors and batched operations

Real code processes many sequences at once. A batch of activations has shape `(B, T, d_model)`:

- `B` = how many sequences
- `T` = tokens per sequence
- `d_model` = numbers per token

When you write `x @ W` with `x: (B, T, d)` and `W: (d, n)`, PyTorch/NumPy apply the matrix to **every token of every sequence**, giving `(B, T, n)`. Leading axes are treated as "batch" axes. This rule is called **broadcasting**.

```python
import numpy as np

B, T, d, n = 2, 6, 8, 16
x = np.random.randn(B, T, d)     # 2 sentences, 6 tokens each, 8 numbers per token
W = np.random.randn(d, n)        # one weight matrix shared by all tokens
y = x @ W
print(y.shape)                   # (2, 6, 16)
```

### 2.8 Element-wise operations and broadcasting

Many operations act on each number independently: `exp(x)`, `max(0, x)`, `x * y`. **Broadcasting** stretches a smaller array across a bigger one:

```python
import numpy as np
x = np.ones((6, 8))          # 6 tokens × 8 dims
bias = np.arange(8)          # shape (8,)
print((x + bias).shape)      # (6, 8): the same bias is added to every token
```

### 2.9 How it all maps to an LLM

| Math operation | Where it shows up in an LLM |
|---|---|
| Array indexing | Embedding lookup (Ch. 3) |
| Vector addition | Position info, residual connections (Ch. 3–4) |
| Dot product | Attention scores (Ch. 5), logits (Ch. 8) |
| Matrix multiplication | Q/K/V projections, feed-forward layers, output projection |
| Transpose | `Q Kᵀ` in attention; tying input/output embeddings |
| Element-wise functions | Activations (GELU/SwiGLU), softmax's `exp` |
| Mean / variance | LayerNorm / RMSNorm (Ch. 4) |

✏️ **Exercises**

1. Compute `[2, -1, 0] · [1, 3, 5]`.
2. What shape is the result of `(4, 7) @ (7, 3)`? How many multiply-adds does it take?
3. Q has shape `(10, 64)` and K has shape `(10, 64)`. What is the shape of `Q @ K.T`, and what does entry `(3, 7)` represent?
4. Why is cosine similarity unaffected if you multiply a vector by 10?

<details><summary>Answers</summary>

1. 2 − 3 + 0 = **−1**
2. `(4, 3)`; 4 × 7 × 3 = **84** multiply-adds
3. `(10, 10)`; the (unscaled) score for how much token 3 attends to token 7
4. Both the numerator (dot product) and the denominator (norm) are multiplied by 10, so the factors cancel
</details>

---

## Chapter 3 — Embeddings: How Numbers Become Meaning

### 3.1 The problem with raw IDs

Token IDs are arbitrary indices (Chapter 1). If we fed `3797` (" cat") straight into arithmetic, the network would treat it as "bigger than" `464` ("The"), which is meaningless. We need a representation where:

- each token gets **many numbers** (so it can carry many features), and
- **similar tokens get similar numbers** (so what the model learns about "cat" carries over to "kitten").

### 3.2 The embedding matrix

The model contains a learned matrix called the **embedding matrix** (or token embedding table):

$$E \in \mathbb{R}^{V \times d_{model}}$$

- `V` rows: **one row per vocabulary token**
- `d_model` columns: the length of each token's vector
- The notation `ℝ^{V × d}` just means "a V-by-d grid of real numbers"

For Llama-2-7B: `E` is `32,000 × 4,096` ≈ **131 million parameters**, just for the lookup table.

### 3.3 The embedding lookup, which is just indexing

**Embedding lookup = select row `id` from `E`.**

$$\mathbf{x}_t = E[\text{id}_t]$$

There's no multiplication, no math; it's literally `E[id]`, like `array[index]` or `SELECT * FROM embeddings WHERE id = 3797`.

**Worked example (toy):** vocabulary of 10 tokens, `d_model = 4`.

```
Toy vocabulary:  0:<eos>  1:The  2:cat  3:sat  4:on  5:the  6:mat  7:dog  8:ran  9:.

E (10 × 4), values learned by training (made up here):
id  token    dim0   dim1   dim2   dim3
0   <eos>   [ 0.0,   0.0,   0.0,   0.1]
1   The     [ 0.1,  -0.3,   0.5,   0.2]
2   cat     [ 0.9,   0.8,  -0.1,   0.3]
3   sat     [-0.2,   0.4,   0.7,  -0.5]
4   on      [ 0.3,  -0.6,   0.1,   0.8]
5   the     [ 0.1,  -0.2,   0.5,   0.3]   ← close to "The"
6   mat     [ 0.7,  -0.1,   0.2,   0.4]
7   dog     [ 0.8,   0.9,  -0.2,   0.2]   ← close to "cat"
8   ran     [-0.3,   0.5,   0.6,  -0.4]   ← close to "sat"
9   .       [ 0.0,   0.1,   0.0,  -0.9]

Input IDs for "The cat sat on the mat": [1, 2, 3, 4, 5, 6]

X = E[[1, 2, 3, 4, 5, 6]] =
[[ 0.1, -0.3,  0.5,  0.2],    ← The
 [ 0.9,  0.8, -0.1,  0.3],    ← cat
 [-0.2,  0.4,  0.7, -0.5],    ← sat
 [ 0.3, -0.6,  0.1,  0.8],    ← on
 [ 0.1, -0.2,  0.5,  0.3],    ← the
 [ 0.7, -0.1,  0.2,  0.4]]    ← mat
shape: (T=6, d_model=4)
```

**Shapes:**

```
token_ids: (B, T)              int64
E:         (V, d_model)        float
X = E[token_ids]: (B, T, d_model)
```

#### Equivalent view: one-hot × matrix

A one-hot vector for ID 2 is `[0, 0, 1, 0, 0, 0, 0, 0, 0, 0]` (a 1 in position 2). Multiply it by `E`:

$$\text{onehot}(2) \cdot E = \text{row 2 of } E$$

Every row is multiplied by 0 except row 2. So the embedding lookup **is** a matrix multiplication with a one-hot vector; indexing is just the efficient way to compute it. This view matters for training: gradients flow only into the rows that were used.

```python
import numpy as np
V, d = 10, 4
E = np.random.randn(V, d) * 0.1
ids = np.array([1, 2, 3, 4, 5, 6])

X = E[ids]                          # fast lookup
onehot = np.eye(V)[ids]             # (6, 10)
assert np.allclose(X, onehot @ E)   # same result, much slower
print(X.shape)                      # (6, 4)
```

PyTorch:

```python
import torch, torch.nn as nn
emb = nn.Embedding(num_embeddings=32000, embedding_dim=4096)
ids = torch.tensor([[1, 450, 6635, 3290, 373, 278, 1775]])  # (B=1, T=7)
x = emb(ids)
print(x.shape)   # torch.Size([1, 7, 4096])
```

### 3.4 Where do the embedding values come from?

They start as **small random numbers**. During training (Chapter 10), every time the model makes a prediction error, gradients flow back and **nudge the rows of the tokens that were used**. Over billions of examples, tokens used in similar contexts get pushed toward similar vectors. This is the **distributional hypothesis**: *"You shall know a word by the company it keeps."*

Nobody labels dimension 0 as "animal-ness." The structure **emerges** because it helps prediction.

🧠 **The famous analogy:** in good embedding spaces, `vec("king") − vec("man") + vec("woman") ≈ vec("queen")`. Directions in the space encode relationships (here roughly "gender"). This is a simplified picture; real LLM embeddings are messier, but the intuition that *directions carry meaning* holds.

⚠️ **Misconception: "The embedding of a word is its meaning."** The input embedding is only a *starting point*. The word "bank" has **one** input embedding whether you mean a river bank or a money bank. Attention layers then mix in context, so by layer 10 the vector for "bank" in "river bank" is very different from the one in "bank account." These context-dependent vectors are called **contextual embeddings** or **hidden states**.

### 3.5 Why position information is needed

Attention (Chapter 5) works with weighted sums, and sums don't care about order: `a + b = b + a`. Without position information:

```
"The cat ate the mouse"
"The mouse ate the cat"
```

would contain the same set of token vectors, and the model **could not tell them apart**. We must inject position somehow. There are three main approaches.

### 3.6 Approach 1: learned absolute position embeddings (GPT-2, BERT)

Use a second lookup table `P ∈ ℝ^{T_max × d_model}`, one row per position:

$$\mathbf{h}_t = E[\text{id}_t] + P[t]$$

```
X_tok: (T, d)   +   P[0:T]: (T, d)   →   H: (T, d)
```

Simple and effective, but the model can't handle positions beyond `T_max`, because those rows were never trained (and don't exist).

### 3.7 Approach 2: sinusoidal encodings (original Transformer, 2017)

A fixed formula, with nothing learned:

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \qquad PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

- `pos`: the token's position (0, 1, 2, …)
- `i`: index of the dimension pair (0 … d/2 − 1)
- `d`: d_model

Each pair of dimensions is a sine/cosine "clock" ticking at a different speed. Low dimensions tick fast and high dimensions tick slowly, like the second, minute, and hour hands. Together they give every position a unique fingerprint.

**Worked example** (`d = 4`, `pos = 1`):

```
i = 0: frequency = 1 / 10000^(0/4) = 1        → sin(1)    = 0.8415,  cos(1)    = 0.5403
i = 1: frequency = 1 / 10000^(2/4) = 1/100    → sin(0.01) = 0.0100,  cos(0.01) = 1.0000
PE[1] = [0.8415, 0.5403, 0.0100, 1.0000]
```

### 3.8 Approach 3: Rotary Position Embedding (RoPE), used by Llama, Mistral, Qwen and most modern LLMs

RoPE **doesn't add anything to the embeddings**. Instead, inside each attention layer, it **rotates the query and key vectors** by an angle proportional to their position.

#### Rotation in 2-D

Rotating a 2-D vector `[x, y]` by angle θ:

$$\begin{bmatrix} x' \\ y' \end{bmatrix} = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}\begin{bmatrix} x \\ y \end{bmatrix}$$

**Worked example** (base angle θ = 30° = π/6, vector `[1, 0]`):

```
Position 1: rotate by 1 × 30° = 30°  → [cos 30°, sin 30°] = [0.866, 0.500]
Position 2: rotate by 2 × 30° = 60°  → [cos 60°, sin 60°] = [0.500, 0.866]
```

#### Why rotation encodes *relative* position

Take a query at position `m` (rotated by `mθ`) and a key at position `n` (rotated by `nθ`). Their dot product depends only on the **angle between them**, which is `(m − n)θ`:

$$\langle R_{m\theta}\,\mathbf{q},\ R_{n\theta}\,\mathbf{k} \rangle = \langle \mathbf{q},\ R_{(n-m)\theta}\,\mathbf{k} \rangle$$

So the attention score between two tokens depends on their **content** (q, k) and their **distance** (m − n), not on absolute positions. "cat" three tokens before "sat" looks the same whether it occurs at position 5 or 5,000. That's what we want.

#### RoPE in full dimensions

A `d_head`-dimensional vector is split into `d_head/2` pairs. Pair `i` rotates with its own frequency:

$$\theta_i = \text{base}^{-2i/d_{head}}, \quad \text{base} = 10000 \text{ (typically)}$$

Pair 0 rotates fast (θ = 1 radian per position) and the last pair rotates very slowly. Like sinusoidal encodings, it uses many clock speeds.

```python
import numpy as np

def rope(x, positions, base=10000.0):
    """x: (T, d_head) queries or keys. Rotates each (even, odd) pair of dims."""
    T, d = x.shape
    i = np.arange(d // 2)
    theta = base ** (-2 * i / d)                    # (d/2,) one frequency per pair
    angles = positions[:, None] * theta[None, :]    # (T, d/2)
    cos, sin = np.cos(angles), np.sin(angles)
    x_even, x_odd = x[:, 0::2], x[:, 1::2]          # split into pairs
    out = np.empty_like(x)
    out[:, 0::2] = x_even * cos - x_odd * sin       # 2-D rotation formula
    out[:, 1::2] = x_even * sin + x_odd * cos
    return out

q = np.random.randn(6, 8)
k = np.random.randn(6, 8)
pos = np.arange(6)
# Relative-position property: shifting all positions by 100 leaves scores unchanged
s1 = rope(q, pos) @ rope(k, pos).T
s2 = rope(q, pos + 100) @ rope(k, pos + 100).T
print(np.allclose(s1, s2))   # True
```

| Method | Where applied | Learned? | Encodes | Extrapolates past training length? |
|---|---|---|---|---|
| Learned absolute | Added to embeddings | Yes | Absolute position | No |
| Sinusoidal | Added to embeddings | No | Absolute (relative is recoverable) | Poorly |
| **RoPE** | Rotates Q and K in each layer | No (fixed formula) | **Relative** position | Somewhat; much better with scaling tricks (Ch. 13) |
| ALiBi | Bias added to attention scores | No | Relative (distance penalty) | Fairly well |

### 3.9 Shapes at the end of the embedding stage

```
token_ids              (B, T)               e.g. (1, 6)
token embeddings       (B, T, d_model)      e.g. (1, 6, 4096)
+ position (GPT-2 style)(B, T, d_model)
= residual stream h⁰   (B, T, d_model)      ← enters transformer block 1
(With RoPE, nothing is added here; rotation happens later, inside attention.)
```

The vector flowing through the model is called the **residual stream** or **hidden state**. Every layer reads it and writes back into it (Chapter 4).

✏️ **Exercises**

1. A model has V = 50,257 and d_model = 768. How many parameters are in its token embedding matrix?
2. Explain why an embedding lookup gives gradients only to the rows of tokens that appear in the batch.
3. With RoPE, why does the score between positions 3 and 7 equal the score between positions 103 and 107 (for the same q, k content)?

<details><summary>Answers</summary>

1. 50,257 × 768 = **38,597,376** (≈ 38.6M)
2. The lookup equals `onehot @ E`; the gradient for `E` is `onehotᵀ @ grad`, which is zero for every row whose one-hot entry is 0.
3. The score depends only on the rotation difference (m − n)θ, and 7 − 3 = 107 − 103 = 4.
</details>

---
## Chapter 4 — The Transformer Architecture

### 4.1 Where the transformer came from

Before 2017, language models were mostly **RNNs/LSTMs**: they read one token at a time and carried a single "memory" vector forward. That had two problems:

1. **No parallelism.** Token 100 can't be processed until token 99 is done, so training on GPUs is slow.
2. **Forgetting.** Information from token 1 has to survive 99 updates to reach token 100.

The 2017 paper *"Attention Is All You Need"* introduced the **transformer**: **every token can look directly at every other token (attention), and all positions are processed in parallel.**

### 4.2 Encoder vs decoder vs decoder-only

The original transformer was built for translation and had two halves:

```mermaid
flowchart LR
    subgraph ENC["Encoder (reads the source)"]
      E1["Bidirectional self-attention<br/>every token sees every token"] --> E2[Feed-forward] --> E3["× N layers"]
    end
    subgraph DEC["Decoder (writes the target)"]
      D1["Causal self-attention<br/>tokens see only the past"] --> D2["Cross-attention<br/>looks at encoder output"] --> D3[Feed-forward] --> D4["× N layers"]
    end
    SRC["'Le chat est assis'"] --> ENC
    ENC -- "context vectors" --> D2
    TGT["'The cat is' (so far)"] --> DEC
    DEC --> OUT["next word: 'sitting'"]
```

| Type | Attention | Examples | Good for |
|---|---|---|---|
| **Encoder-only** | Bidirectional (sees left and right context) | BERT, RoBERTa | Classification, embeddings, search; **not** generation |
| **Encoder-decoder** | Encoder bidirectional + decoder causal + cross-attention | T5, BART, original Transformer | Translation, summarization |
| **Decoder-only** | Causal (sees only the left/past) | GPT, Llama, Claude, Mistral, Qwen | **General text generation**; the architecture of nearly every modern chat LLM |

**Why decoder-only won for LLMs:**

- It's **simple**: a single stack of identical blocks.
- **Every token is a training example.** In a 1,000-token document, the model learns to predict token 2 from token 1, token 3 from tokens 1–2, …, token 1,000 from tokens 1–999, all in one parallel pass.
- Any task can be phrased as "continue this text," which makes the training objective universal.

**The rest of this book describes decoder-only transformers.**

### 4.3 The decoder-only architecture

```mermaid
flowchart TD
    IN["Token IDs (B, T)"] --> EMB["Token Embedding (V × d)"]
    EMB --> R0(("h⁰ residual stream<br/>(B, T, d)"))
    R0 --> BLK1
    subgraph BLK1["Transformer Block ℓ  (repeated L times)"]
        direction TB
        N1["RMSNorm / LayerNorm"] --> ATT["Masked Multi-Head Self-Attention<br/>(RoPE applied to Q, K)"]
        ATT --> ADD1(("+"))
        ADD1 --> N2["RMSNorm / LayerNorm"] --> FFN["Feed-Forward Network<br/>(SwiGLU / GELU MLP)"]
        FFN --> ADD2(("+"))
    end
    R0 -. "residual (skip) connection" .-> ADD1
    ADD1 -. "residual (skip) connection" .-> ADD2
    BLK1 --> MORE["… blocks 2 … L …"]
    MORE --> NF["Final Norm"]
    NF --> HEAD["LM Head: Linear d → V"]
    HEAD --> LOG["Logits (B, T, V)"]
```

A single block, written as equations (this is the **pre-norm** layout used by GPT-2 and later, and by Llama):

$$\mathbf{h}' = \mathbf{h} + \text{Attention}(\text{Norm}(\mathbf{h}))$$
$$\mathbf{h}_{\text{out}} = \mathbf{h}' + \text{FFN}(\text{Norm}(\mathbf{h}'))$$

That's the whole block. The rest of this chapter explains each piece (residual `+`, Norm, FFN) and Chapters 5–6 explain Attention.

**A useful mental model:**

- **Attention = communication.** Tokens exchange information with each other ("which earlier tokens matter to me?").
- **FFN = computation.** Each token independently processes what it gathered ("given this, what features apply?"). The FFN is also where much of the factual knowledge is thought to be stored.
- **Residual stream = shared memory bus.** Every layer reads from it and adds its results back.

### 4.4 Residual connections

**Formula:**

$$\mathbf{y} = \mathbf{x} + F(\mathbf{x})$$

- `x`: the input to a sublayer
- `F`: the sublayer (attention or FFN)
- `y`: the output. Note that we **add** the sublayer's result to its input rather than replacing it.

**Worked example:**

```
x    = [1.0, 2.0, 3.0, 4.0]
F(x) = [0.1, -0.2, 0.0, 0.3]    (a small "edit" computed by the sublayer)
y    = [1.1, 1.8, 3.0, 4.3]
```

**Why it exists:**

1. **Information preservation.** Each layer only has to learn a *change* (a "delta"), not reconstruct everything. If a layer has nothing useful to add, it can output roughly zero and the input passes through untouched.
2. **Gradient flow during training.** The derivative of `y = x + F(x)` with respect to `x` is `1 + F'(x)`. That constant **1** is a highway that carries gradients straight back to early layers. Without it, gradients get multiplied by many small numbers across 32–100+ layers and **vanish** (shrink to ~0), so early layers stop learning.

**What happens without it:** deep networks (more than ~10 layers) become very hard to train. That was the problem that ResNets (2015) solved for image models.

🧠 **The residual stream view.** Picture a `d_model`-wide bus running from the embedding to the output. Each attention and FFN sublayer *reads* the bus (after normalization) and *writes* an update onto it by addition. The final prediction reads the sum of all those updates.

### 4.5 Layer normalization

**Problem:** as vectors pass through many layers of additions and multiplications, their scale can drift. Some vectors grow huge while others shrink, which destabilizes training (exploding values, saturated softmax).

**LayerNorm** rescales each token's vector to mean 0 and variance 1, then applies a learned scale and shift.

$$\mu = \frac{1}{d}\sum_{i=1}^{d} x_i \qquad \sigma^2 = \frac{1}{d}\sum_{i=1}^{d}(x_i - \mu)^2$$

$$\text{LayerNorm}(\mathbf{x})_i = \gamma_i \cdot \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta_i$$

- `x`: one token's vector (length `d`)
- `μ`: the mean of its elements
- `σ²`: their variance (average squared distance from the mean)
- `ε`: a tiny constant (e.g. 1e-5) that prevents division by zero
- `γ` (gamma), `β` (beta): **learned** vectors of length `d` (scale and shift), initialized to 1 and 0

**Worked example** (`x = [1, 2, 3, 4]`, γ = 1, β = 0):

```
μ  = (1 + 2 + 3 + 4) / 4 = 2.5
σ² = ((−1.5)² + (−0.5)² + 0.5² + 1.5²) / 4 = (2.25 + 0.25 + 0.25 + 2.25) / 4 = 1.25
√σ² = 1.118

normalized = [(1−2.5)/1.118, (2−2.5)/1.118, (3−2.5)/1.118, (4−2.5)/1.118]
           = [−1.342, −0.447, 0.447, 1.342]
```

Now the vector has mean 0 and variance 1, whatever its original scale.

⚠️ **"Layer" norm normalizes across the features of one token,** not across the batch. (That's *BatchNorm*, which is rarely used in LLMs.) Each token is normalized independently.

#### RMSNorm, used by Llama and most modern models

A simplified version: skip the mean subtraction and the β shift.

$$\text{RMSNorm}(\mathbf{x})_i = \gamma_i \cdot \frac{x_i}{\sqrt{\frac{1}{d}\sum_j x_j^2 + \epsilon}}$$

**Worked example** (`x = [1, 2, 3, 4]`):

```
RMS = √((1 + 4 + 9 + 16) / 4) = √7.5 = 2.739
RMSNorm(x) = [0.365, 0.730, 1.095, 1.461]
```

It's cheaper and works just as well in practice.

#### Pre-norm vs post-norm

- **Post-norm** (original 2017): `y = Norm(x + F(x))`
- **Pre-norm** (modern): `y = x + F(Norm(x))`

Pre-norm leaves the residual highway clean (no normalization sits on it), so very deep models train much more stably. Because the stream itself is never normalized, a **final norm** is applied before the output layer.

```python
import numpy as np

def layer_norm(x, gamma, beta, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)        # (T, 1)
    var = x.var(axis=-1, keepdims=True)        # (T, 1)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta

def rms_norm(x, gamma, eps=1e-6):
    rms = np.sqrt((x ** 2).mean(axis=-1, keepdims=True) + eps)
    return gamma * x / rms

x = np.array([[1., 2., 3., 4.]])
print(layer_norm(x, np.ones(4), np.zeros(4)))  # [[-1.342 -0.447  0.447  1.342]]
print(rms_norm(x, np.ones(4)))                 # [[0.365 0.730 1.095 1.461]]
```

### 4.6 The feed-forward network (FFN / MLP)

After attention mixes information *between* tokens, the FFN processes **each token on its own** (the same weights are applied to every position).

**Classic FFN (GPT-2):**

$$\text{FFN}(\mathbf{x}) = \text{GELU}(\mathbf{x}W_1 + \mathbf{b}_1)\,W_2 + \mathbf{b}_2$$

| Symbol | Shape | Meaning |
|---|---|---|
| `x` | `(d_model,)` | One token's normalized vector |
| `W₁` | `(d_model, d_ff)` | "Up-projection": expands to a wider space, usually `d_ff = 4 × d_model` |
| `b₁` | `(d_ff,)` | Bias |
| GELU | element-wise | Non-linear activation |
| `W₂` | `(d_ff, d_model)` | "Down-projection": back to model width |
| `b₂` | `(d_model,)` | Bias |

**Shapes through the FFN:**

```
(B, T, d_model) → @W₁ → (B, T, d_ff) → GELU → (B, T, d_ff) → @W₂ → (B, T, d_model)
e.g.  (1, 6, 768) → (1, 6, 3072) → (1, 6, 3072) → (1, 6, 768)
```

**Worked example** (`d_model = 2`, `d_ff = 4`, no biases):

```
x  = [1.0, −1.0]
W₁ = [[1, 0, 1, −1],
      [0, 1, 1,  1]]

x @ W₁ = [1×1 + (−1)×0,  1×0 + (−1)×1,  1×1 + (−1)×1,  1×(−1) + (−1)×1]
       = [1, −1, 0, −2]

GELU   = [0.841, −0.159, 0.000, −0.046]     (see 4.7)

W₂ = [[ 1, 0],
      [ 0, 1],
      [ 1, 1],
      [−1, 1]]

GELU(...) @ W₂ = [0.841 + 0 + 0 + 0.046,  0 − 0.159 + 0 − 0.046]
               = [0.887, −0.204]
```

🧠 **Intuition: FFN as a key-value memory.** Each of the `d_ff` hidden units acts like a pattern detector. Column `j` of `W₁` is a "key" pattern; the dot product `x · W₁[:, j]` measures how strongly the token matches it. The activation keeps the strong matches, and row `j` of `W₂` is the "value" that gets written back into the residual stream when that pattern fires. For example, a neuron might fire on "capital of France" and write a direction associated with "Paris."

### 4.7 Activation functions: why non-linearity matters

**Without an activation**, two matrix multiplications collapse into one:

$$(\mathbf{x}W_1)W_2 = \mathbf{x}(W_1W_2) = \mathbf{x}W'$$

Stacking 100 linear layers is no more powerful than a single linear layer. You'd only ever be able to model straight-line relationships. **The non-linear activation between layers is what lets a network approximate complex functions.**

#### ReLU (the classic)

$$\text{ReLU}(x) = \max(0, x)$$

`ReLU([−2, −1, 0, 1, 2]) = [0, 0, 0, 1, 2]`. It's simple, but neurons whose input is always negative get zero gradient and can "die."

#### GELU (GPT-2, BERT)

$$\text{GELU}(x) = x \cdot \Phi(x)$$

`Φ(x)` is the probability that a standard normal random variable is less than `x`: about 0 for very negative x, 0.5 at 0, about 1 for large x. So GELU is "x, weighted by how positive x is": a smooth ReLU that lets small negative values through slightly.

| x | −2 | −1 | 0 | 1 | 2 |
|---|---|---|---|---|---|
| ReLU | 0 | 0 | 0 | 1 | 2 |
| GELU | −0.045 | −0.159 | 0 | 0.841 | 1.954 |
| SiLU/Swish | −0.238 | −0.269 | 0 | 0.731 | 1.762 |

#### SwiGLU (Llama, Mistral, PaLM, most modern LLMs)

A **gated** FFN with three weight matrices instead of two:

$$\text{FFN}_{\text{SwiGLU}}(\mathbf{x}) = \big(\text{SiLU}(\mathbf{x}W_{\text{gate}}) \odot (\mathbf{x}W_{\text{up}})\big)\,W_{\text{down}}$$

- `SiLU(z) = z · σ(z)`, where `σ(z) = 1/(1+e^{−z})` is the sigmoid (squashes any number into 0…1)
- `⊙`: element-wise multiplication
- `W_gate`, `W_up`: `(d_model, d_ff)`; `W_down`: `(d_ff, d_model)`

🧠 One branch computes candidate features (`x W_up`). The other computes a **gate** (`SiLU(x W_gate)`) that decides, feature by feature, how much of each candidate to let through. That multiplicative interaction makes the layer more expressive per parameter. Because there are three matrices instead of two, `d_ff` is usually reduced to about `(8/3) × d_model` to keep the parameter count similar. For Llama-2-7B that's 11,008 ≈ 2.69 × 4,096.

**Scalar worked example:** `x·W_gate = 1`, `x·W_up = 3` → `SiLU(1) × 3 = 0.731 × 3 = 2.193`. If instead `x·W_gate = −2` → `SiLU(−2) × 3 = −0.238 × 3 = −0.714`. The gate mostly closes.

```python
import numpy as np

def silu(z): return z / (1 + np.exp(-z))

def swiglu_ffn(x, W_gate, W_up, W_down):
    return (silu(x @ W_gate) * (x @ W_up)) @ W_down

d, d_ff = 8, 22
rng = np.random.default_rng(0)
x = rng.standard_normal((6, d))                          # 6 tokens
W_gate, W_up = rng.standard_normal((2, d, d_ff)) * 0.1
W_down = rng.standard_normal((d_ff, d)) * 0.1
print(swiglu_ffn(x, W_gate, W_up, W_down).shape)       # (6, 8)
```

### 4.8 Parameter count of a real model (Llama-2-7B)

`d = 4096`, `d_ff = 11008`, `L = 32`, `V = 32000`

| Component | Formula | Parameters |
|---|---|---|
| Attention (Q, K, V, O) per layer | `4 × d × d` | 67,108,864 |
| SwiGLU FFN per layer | `3 × d × d_ff` | 135,266,304 |
| 2 RMSNorms per layer | `2 × d` | 8,192 |
| **Per layer** | | **≈ 202.4 M** |
| × 32 layers | | ≈ 6,476 M |
| Token embedding | `V × d` | 131 M |
| LM head (untied) | `d × V` | 131 M |
| **Total** | | **≈ 6.74 B** ✅ (matches the published "7B") |

Note that **about two-thirds of the parameters are in the FFNs.**

✏️ **Exercises**

1. Why can't you remove the activation function from the FFN?
2. Compute LayerNorm of `[2, 2, 2, 2]`. What special case does ε handle here?
3. GPT-2 small: d = 768, d_ff = 3072, 12 layers, GELU FFN with biases. How many parameters does one FFN have?

<details><summary>Answers</summary>

1. Without it, `W₁` and `W₂` collapse into a single linear map, and the network loses its ability to represent non-linear functions.
2. μ = 2 and σ² = 0, so the numerator is all zeros. Without ε we'd compute 0/0 = NaN. With ε the result is `[0, 0, 0, 0]` (then shifted by β).
3. 768×3072 + 3072 + 3072×768 + 768 = **4,722,432**
</details>

---

## Chapter 5 — Self-Attention, Step by Step

This is the heart of the transformer. Take it slowly.

### 5.1 The problem attention solves

Consider: *"The animal didn't cross the street because **it** was too tired."*

To represent **"it"** correctly, the model has to pull information from **"animal"** (not "street"). Attention gives every token a way to:

1. **Ask a question** about what it needs,
2. **Compare** that question against what every other token offers,
3. **Gather** a weighted mix of information from the best matches.

🧠 **Database analogy.** Attention is a *soft* dictionary lookup:

| Hash map | Attention |
|---|---|
| `query` | **Q**: what this token is looking for |
| each entry's `key` | **K**: what each token advertises about itself |
| each entry's `value` | **V**: the information each token actually hands over |
| Exact match: return 1 value | **Similarity match: return a weighted average of *all* values**, weighted by how well each key matches the query |

### 5.2 Step 1: compute Q, K, V

Each token's vector `x` (after normalization) is multiplied by **three different learned matrices**:

$$Q = XW_Q, \qquad K = XW_K, \qquad V = XW_V$$

| Symbol | Shape | Meaning |
|---|---|---|
| `X` | `(T, d_model)` | One row per token (input to the attention layer) |
| `W_Q, W_K, W_V` | `(d_model, d_k)` | Learned projection matrices |
| `Q, K, V` | `(T, d_k)` | One query, key, and value vector per token |

**Why three different projections of the same input?** A token's role as a *searcher* (Q), its role as something to be *found* (K), and the *content* it shares (V) are different jobs. "it" should *search* for "a noun that could be a subject," but what it *offers* to others might be "a pronoun at the start of a clause." Separate matrices let the model learn each role independently.

**Worked example.** Three tokens, "The cat sat", `d_model = 4`, `d_k = 2`.

```
X (3 × 4):
The  [1, 0, 1, 0]
cat  [0, 2, 0, 2]
sat  [1, 1, 1, 1]

W_Q (4×2) = [[1,0],    W_K (4×2) = [[0,1],    W_V (4×2) = [[1,0],
             [0,1],                 [1,0],                 [0,1],
             [1,0],                 [0,1],                 [0,1],
             [0,1]]                 [1,0]]                 [1,0]]
```

Compute `Q = X @ W_Q`, row by row (each entry is a dot product of a token row with a W column):

```
Q[The] = [1·1+0·0+1·1+0·0, 1·0+0·1+1·0+0·1] = [2, 0]
Q[cat] = [0+0+0+0,         0+2+0+2]         = [0, 4]
Q[sat] = [1+0+1+0,         0+1+0+1]         = [2, 2]
```

The same process gives K and V:

```
       Q        K        V
The  [2, 0]   [0, 2]   [1, 1]
cat  [0, 4]   [4, 0]   [2, 2]
sat  [2, 2]   [2, 2]   [2, 2]
```

### 5.3 Step 2: attention scores, `Q Kᵀ`

The score for "how much should token `i` attend to token `j`" is the dot product `qᵢ · kⱼ`. All of them at once:

$$S = QK^\top \quad\text{shape } (T, d_k) @ (d_k, T) = (T, T)$$

```
Kᵀ = [[0, 4, 2],
      [2, 0, 2]]

S[The, The] = [2,0]·[0,2] = 0      S[The, cat] = [2,0]·[4,0] = 8     S[The, sat] = [2,0]·[2,2] = 4
S[cat, The] = [0,4]·[0,2] = 8      S[cat, cat] = [0,4]·[4,0] = 0     S[cat, sat] = [0,4]·[2,2] = 8
S[sat, The] = [2,2]·[0,2] = 4      S[sat, cat] = [2,2]·[4,0] = 8     S[sat, sat] = [2,2]·[2,2] = 8

                keys →   The  cat  sat
S =   queries  The     [  0,   8,   4 ]
         ↓     cat     [  8,   0,   8 ]
               sat     [  4,   8,   8 ]
```

Row `i` holds token `i`'s raw interest in every token.

### 5.4 Step 3: scale by √d_k

$$S_{\text{scaled}} = \frac{QK^\top}{\sqrt{d_k}}$$

Here `d_k = 2`, so we divide by √2 ≈ 1.414:

```
S_scaled = [[0.000, 5.657, 2.828],
            [5.657, 0.000, 5.657],
            [2.828, 5.657, 5.657]]
```

**Why scale?** If the elements of `q` and `k` are random with variance 1, their dot product (a sum of `d_k` products) has **variance `d_k`**, so its typical size grows like `√d_k`:

| d_k | Std of raw dot product | Std after ÷√d_k |
|---|---|---|
| 4 | 2.0 | 1.0 |
| 64 | 8.0 | 1.0 |
| 128 | 11.3 | 1.0 |

(These numbers were measured with 100,000 random vectors.)

With `d_k = 128`, raw scores of ±30 are common. Softmax on such large numbers becomes **almost one-hot**: one weight near 1.0 and the rest near 0. In that **saturated** region, the gradients are nearly zero and learning stalls. Dividing by `√d_k` keeps the scores in a range where softmax stays smooth and trainable.

### 5.5 Step 4: causal mask (decoder-only models)

During training we predict *every* next token in parallel. If "The" could see "cat" in the attention, predicting "cat" from "The" would be cheating: the answer would already be in the input. So **each token may only attend to itself and earlier tokens.**

We enforce this by setting future positions to −∞ **before** softmax:

$$M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases} \qquad S_{\text{masked}} = S_{\text{scaled}} + M$$

```
Mask M:                       S_masked:
[[0,  −∞,  −∞],               [[0.000,   −∞,    −∞  ],
 [0,   0,  −∞],                [5.657, 0.000,   −∞  ],
 [0,   0,   0]]                [2.828, 5.657, 5.657]]
```

Since `e^(−∞) = 0`, masked positions get **exactly zero** attention weight after softmax. The mask is a lower-triangular pattern, which is why it's also called a **triangular mask**.

🧠 Why −∞ and not 0? Setting a score to 0 doesn't remove it: `e⁰ = 1`, which is a real weight. Only −∞ turns into probability 0. (In code we use a very large negative number like −1e9, or `-inf` with care.)

### 5.6 Step 5: softmax turns scores into weights

**Formula** (applied to each row independently):

$$\text{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j} e^{z_j}}$$

- `z`: a vector of raw scores (any real numbers)
- `e^{z_i}`: the exponential, which makes every value positive and amplifies differences
- Dividing by the sum makes the outputs **add up to 1**

**What softmax guarantees:** every output is between 0 and 1, the outputs sum to 1, and the ordering is preserved (a bigger score always gets a bigger weight).

**Row 1 ("The"):** only itself is visible → `[1, 0, 0]`

**Row 2 ("cat"):** scores `[5.657, 0.000, −∞]`

```
e^5.657 = 286.26     e^0 = 1.00      e^−∞ = 0
sum = 287.26
weights = [286.26/287.26, 1/287.26, 0] = [0.9965, 0.0035, 0]
```

**Row 3 ("sat"):** scores `[2.828, 5.657, 5.657]`

```
e^2.828 = 16.92     e^5.657 = 286.26     e^5.657 = 286.26
sum = 589.44
weights = [0.0287, 0.4856, 0.4856]
```

```
Attention weights A (each row sums to 1):
              The      cat      sat
The   [    1.0000,  0.0000,  0.0000 ]
cat   [    0.9965,  0.0035,  0.0000 ]
sat   [    0.0287,  0.4856,  0.4856 ]
```

Reading row 3: "sat" pays 48.6% attention to "cat," 48.6% to itself, and 2.9% to "The."

💡 **Numerical stability trick.** `e^1000` overflows. Since softmax(z) = softmax(z − c) for any constant c, implementations subtract the row maximum first: `exp(z - z.max())`. The largest exponent is then `e⁰ = 1`.

### 5.7 Step 6: weighted sum of values

$$\text{Output} = A\,V \quad\text{shape } (T, T) @ (T, d_k) = (T, d_k)$$

Each output row is a **weighted average of the value vectors**, using that row's attention weights.

```
V:  The [1, 1]   cat [2, 2]   sat [2, 2]

out[The] = 1.0·[1,1]                                   = [1.000, 1.000]
out[cat] = 0.9965·[1,1] + 0.0035·[2,2]                 = [1.0035, 1.0035]
out[sat] = 0.0287·[1,1] + 0.4856·[2,2] + 0.4856·[2,2]  = [1.9713, 1.9713]
```

**The new vector for "sat" is now mostly information pulled from "cat" and itself.** That's how context flows between tokens. After this layer, "sat" "knows" who did the sitting.

### 5.8 The complete formula

Putting it together, this is **scaled dot-product attention**:

$$\boxed{\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V}$$

```mermaid
flowchart LR
    X["X (T, d_model)"] --> WQ["@ W_Q"] --> Q["Q (T, d_k)"]
    X --> WK["@ W_K"] --> K["K (T, d_k)"]
    X --> WV["@ W_V"] --> V["V (T, d_k)"]
    Q --> MM1["Q @ Kᵀ<br/>(T, T)"]
    K --> MM1
    MM1 --> SC["÷ √d_k"] --> MSK["+ causal mask"] --> SM["softmax per row<br/>A (T, T)"]
    SM --> MM2["A @ V<br/>(T, d_k)"]
    V --> MM2
    MM2 --> OUT["Output (T, d_k)"]
```

### 5.9 Code: attention from scratch, reproducing the example above

```python
import numpy as np
np.set_printoptions(precision=4, suppress=True)

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)       # stability trick
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

def causal_self_attention(X, W_q, W_k, W_v):
    T = X.shape[0]
    Q, K, V = X @ W_q, X @ W_k, X @ W_v             # (T, d_k) each
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)                 # (T, T)
    mask = np.triu(np.ones((T, T)), k=1).astype(bool)  # True above diagonal = future
    scores = np.where(mask, -1e9, scores)
    A = softmax(scores, axis=-1)                    # (T, T), rows sum to 1
    return A @ V, A                                 # (T, d_k), (T, T)

X   = np.array([[1,0,1,0],[0,2,0,2],[1,1,1,1]], dtype=float)
W_q = np.array([[1,0],[0,1],[1,0],[0,1]], dtype=float)
W_k = np.array([[0,1],[1,0],[0,1],[1,0]], dtype=float)
W_v = np.array([[1,0],[0,1],[0,1],[1,0]], dtype=float)

out, A = causal_self_attention(X, W_q, W_k, W_v)
print(A)    # [[1. 0. 0.] [0.9965 0.0035 0.] [0.0287 0.4856 0.4856]]
print(out)  # [[1. 1.] [1.0035 1.0035] [1.9713 1.9713]]
```

PyTorch has a fused version, which also uses FlashAttention on supported GPUs (Ch. 13):

```python
import torch
import torch.nn.functional as F
q = k = v = torch.randn(1, 8, 6, 64)     # (B, heads, T, d_head)
out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print(out.shape)                          # torch.Size([1, 8, 6, 64])
```

### 5.10 What would break without each piece?

| Remove | Consequence |
|---|---|
| Separate W_Q / W_K | Scores become `x·x`-style similarity: tokens mostly attend to copies of themselves and can't learn asymmetric relations ("verb looks for its subject") |
| √d_k scaling | Softmax saturates in large models, gradients vanish, training becomes unstable |
| Causal mask | Training "cheats" by seeing the answer; at inference the model has never learned to predict without seeing the future, so it fails |
| Softmax | Weights can be negative or unbounded; the output is no longer a stable weighted average |
| V projection | Tokens would have to share their raw representation instead of a learned "message" |

### 5.11 Cost: why long contexts are expensive

`Q Kᵀ` produces a `T × T` matrix. Double the context and you get **4×** the attention compute (and memory, in naive implementations). At T = 100,000, that's 10 billion scores **per head per layer**. This quadratic cost is the reason behind FlashAttention, sparse attention, and the KV cache (Chapters 12–13).

⚠️ **Misconception: "Attention weights explain the model's reasoning."** They show where information was *routed* in one head of one layer. The meaning of what was moved depends on V, on the output projection, and on dozens of other heads and layers. Attention maps are a clue, not an explanation.

✏️ **Exercises**

1. Recompute row 3's attention weights **without** the √d_k scaling. Are they more or less "peaked"?
2. In the example, why does "The" always attend 100% to itself?
3. If T = 2,048, what shape is the attention-weight matrix for one head? How many entries are masked?

<details><summary>Answers</summary>

1. Scores are [4, 8, 8] → exps [54.6, 2981, 2981] → weights ≈ [0.009, 0.4955, 0.4955]. **More peaked**: the small weight shrinks from 0.029 to 0.009.
2. Because of the causal mask, it's the first token and can only see itself. One visible element always gets softmax weight 1.
3. (2048, 2048). Masked entries are above the diagonal: 2048 × 2047 / 2 = **2,096,128**.
</details>

---

## Chapter 6 — Multi-Head Attention

### 6.1 Why one head isn't enough

A single attention pattern is **one** weighted average per token. But a token often needs several kinds of information at once. For "sat" in "The cat sat on the mat":

- **Who** sat? → attend to "cat" (syntax: subject)
- **What tense/form?** → attend to nearby verbs and auxiliaries
- **Where?** → later layers might link "sat" with "mat"

One softmax has to split a single budget of 100% attention across all these needs, and averaging them **blurs** them together. **Multi-head attention runs several attention operations in parallel, each with its own W_Q, W_K, W_V**, so each head can specialize.

Researchers have found heads that track the previous token, heads that link pronouns to nouns, heads that copy repeated patterns ("induction heads," which are key to in-context learning), and so on.

### 6.2 How heads split the dimensions

Rather than giving each head the full `d_model`, we **split** it:

$$d_{head} = \frac{d_{model}}{n_{heads}}$$

Llama-2-7B: 4096 / 32 = 128 per head. Toy model: 8 / 2 = 4.

So total compute is about the same as one big head, but we get `n_heads` independent attention patterns.

### 6.3 The math

For each head `h = 1 … H`:

$$\text{head}_h = \text{Attention}(XW_Q^{(h)},\ XW_K^{(h)},\ XW_V^{(h)}) \qquad W^{(h)} \in \mathbb{R}^{d_{model} \times d_{head}}$$

Then **concatenate** the heads and apply an **output projection**:

$$\text{MultiHead}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_H)\,W_O \qquad W_O \in \mathbb{R}^{d_{model} \times d_{model}}$$

**Why `W_O`?** Concatenation just places the heads' outputs side by side, in separate slots. `W_O` **mixes** them, letting information found by head 1 combine with what head 2 found, and maps the result back into the residual stream's "coordinate system."

### 6.4 Implementation trick: one big matrix, then reshape

In practice we don't keep H separate small matrices. We use one `(d_model, d_model)` matrix per Q, K, V and **reshape** the result into heads:

```
X                    (B, T, d_model)              (1, 6, 8)
Q = X @ W_Q          (B, T, d_model)              (1, 6, 8)
reshape              (B, T, H, d_head)            (1, 6, 2, 4)
transpose(1, 2)      (B, H, T, d_head)            (1, 2, 6, 4)    ← heads become a batch axis
scores = Q @ Kᵀ      (B, H, T, T)                 (1, 2, 6, 6)    ← one T×T map per head
softmax(mask(...))   (B, H, T, T)
A @ V                (B, H, T, d_head)            (1, 2, 6, 4)
transpose(1, 2)      (B, T, H, d_head)            (1, 6, 2, 4)
reshape (concat)     (B, T, d_model)              (1, 6, 8)
@ W_O                (B, T, d_model)              (1, 6, 8)       ← back to residual stream
```

```mermaid
flowchart TD
    X["X (B, T, d_model)"] --> P["Q, K, V projections<br/>(B, T, d_model) each"]
    P --> S["Split into H heads<br/>(B, H, T, d_head)"]
    S --> H1["Head 1<br/>softmax(QKᵀ/√d + M)V"]
    S --> H2["Head 2"]
    S --> HD["…"]
    S --> HH["Head H"]
    H1 --> C["Concatenate<br/>(B, T, H·d_head = d_model)"]
    H2 --> C
    HD --> C
    HH --> C
    C --> O["@ W_O (d_model × d_model)"] --> Y["Output (B, T, d_model)<br/>added to residual stream"]
```

### 6.5 Code

**NumPy:**

```python
import numpy as np

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

def multi_head_attention(X, W_q, W_k, W_v, W_o, n_heads):
    T, d_model = X.shape
    d_head = d_model // n_heads

    def split(M):                                   # (T, d_model) -> (H, T, d_head)
        return M.reshape(T, n_heads, d_head).transpose(1, 0, 2)

    Q, K, V = split(X @ W_q), split(X @ W_k), split(X @ W_v)
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d_head)      # (H, T, T)
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores = np.where(mask, -1e9, scores)
    A = softmax(scores)                                      # (H, T, T)
    heads = A @ V                                            # (H, T, d_head)
    concat = heads.transpose(1, 0, 2).reshape(T, d_model)    # (T, d_model)
    return concat @ W_o, A

rng = np.random.default_rng(42)
T, d_model, H = 6, 8, 2
X = rng.standard_normal((T, d_model))
W_q, W_k, W_v, W_o = (rng.standard_normal((d_model, d_model)) * 0.3 for _ in range(4))
out, A = multi_head_attention(X, W_q, W_k, W_v, W_o, H)
print(out.shape, A.shape)        # (6, 8) (2, 6, 6)
print(A[0].sum(axis=-1))         # [1. 1. 1. 1. 1. 1.]
```

**PyTorch module** (the way real codebases write it):

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)  # W_Q, W_K, W_V fused
        self.proj = nn.Linear(d_model, d_model, bias=False)     # W_O

    def forward(self, x):                        # x: (B, T, d_model)
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)   # each (B, T, C)
        # (B, T, C) -> (B, H, T, d_head)
        q, k, v = (t.view(B, T, self.n_heads, self.d_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (B, H, T, d_head)
        y = y.transpose(1, 2).contiguous().view(B, T, C)            # concat heads
        return self.proj(y)                                          # (B, T, C)

attn = CausalSelfAttention(d_model=64, n_heads=8)
print(attn(torch.randn(2, 10, 64)).shape)   # torch.Size([2, 10, 64])
```

### 6.6 Variants: MQA and GQA (reducing memory at inference)

At inference we store K and V for every past token (the KV cache, Chapter 12). With 32 heads, that's 32 sets of K/V per layer. Two variants shrink it:

| Variant | Q heads | K/V heads | KV-cache size | Used by |
|---|---|---|---|---|
| **Multi-Head (MHA)** | H | H | 1× | GPT-2, Llama-2-7B |
| **Multi-Query (MQA)** | H | 1 (shared by all) | 1/H | PaLM, Falcon |
| **Grouped-Query (GQA)** | H | G groups (e.g. 8) | G/H | Llama-2-70B, Llama 3, Mistral |

In GQA with 32 query heads and 8 KV heads, each group of 4 query heads shares one K/V pair. Quality stays close to MHA while the cache shrinks 4×.

⚠️ **Misconception: "More heads = more parameters."** With `d_head = d_model / H`, the projection matrices are always `d_model × d_model`, whatever H is. Heads *partition* the same parameters; they don't add new ones.

✏️ **Exercises**

1. d_model = 4096, 32 heads. What is d_head? What is the shape of the attention-score tensor for B = 1, T = 1000?
2. Why is it a bad idea to have 4096 heads of size 1?
3. A model uses GQA with 64 query heads and 8 KV heads. How many query heads share each KV head?

<details><summary>Answers</summary>

1. 128; (1, 32, 1000, 1000)
2. Each dot product would involve one number. A 1-D query/key can only express "same sign or opposite sign," far too little for meaningful matching.
3. 64 / 8 = **8**
</details>

---
## Chapter 7 — The Complete Forward Pass

The **forward pass** is one full evaluation of the model: token IDs in, next-token scores out. Now that you know every component, we trace the whole thing for **"The cat sat on the"** (5 tokens), with the goal of predicting **"mat"**.

We'll use realistic **Llama-2-7B shapes** (d = 4096, H = 32, d_head = 128, d_ff = 11008, L = 32, V = 32000) so you can see the real sizes.

### 7.1 Stage-by-stage trace

```
STAGE                                   OPERATION                                         SHAPE
──────────────────────────────────────────────────────────────────────────────────────────────────────
0  Prompt string                        "The cat sat on the"                              str
1  Tokenize                             [1, 450, 6635, 3290, 373, 278]  (incl. <s>=1)     (1, 6)      int64
   (Llama-2 tokenizer IDs, shown for illustration; T = 6 with BOS)
2  Embedding lookup  h⁰ = E[ids]        index rows of E (32000 × 4096)                    (1, 6, 4096)

── for ℓ = 1 … 32  (each transformer block) ──────────────────────────────────────────────────────────
3  a  = RMSNorm(h)                      per-token rescale, × γ                            (1, 6, 4096)
4  Q = a W_Q, K = a W_K, V = a W_V      three (4096 × 4096) matmuls                        (1, 6, 4096) each
5  split heads                          reshape + transpose                               (1, 32, 6, 128)
6  RoPE(Q), RoPE(K)                     rotate each (even, odd) pair by position angle    (1, 32, 6, 128)
7  S = Q Kᵀ / √128                      per head                                          (1, 32, 6, 6)
8  S + causal mask                      −∞ above diagonal                                 (1, 32, 6, 6)
9  A = softmax(S)                       row-wise; rows sum to 1                           (1, 32, 6, 6)
10 O = A V                              weighted sum of values                            (1, 32, 6, 128)
11 merge heads                          transpose + reshape (concat)                      (1, 6, 4096)
12 attn_out = O W_O                     (4096 × 4096) matmul                              (1, 6, 4096)
13 h = h + attn_out                     RESIDUAL ADD #1                                   (1, 6, 4096)
14 b = RMSNorm(h)                                                                         (1, 6, 4096)
15 g = SiLU(b W_gate), u = b W_up       two (4096 × 11008) matmuls                        (1, 6, 11008)
16 f = (g ⊙ u) W_down                   gate, then (11008 × 4096) matmul                  (1, 6, 4096)
17 h = h + f                            RESIDUAL ADD #2                                   (1, 6, 4096)
── end loop ──────────────────────────────────────────────────────────────────────────────────────────

18 h = RMSNorm_final(h)                                                                   (1, 6, 4096)
19 logits = h W_U                       LM head (4096 × 32000)                            (1, 6, 32000)
20 take last position                   logits[:, -1, :]                                  (1, 32000)
21 probs = softmax(logits / temperature)                                                  (1, 32000)
22 sample → next_id                     e.g. 1775 ("▁mat")                                (1,)
```

### 7.2 What each position's output means

The model produces logits at **every** position, not just the last one:

| Position | Has seen | Logits there predict |
|---|---|---|
| 0 (`<s>`) | `<s>` | the first word, e.g. "The" |
| 1 ("The") | `<s> The` | "cat"? |
| 2 ("cat") | `<s> The cat` | "sat"? |
| 3 ("sat") | `… cat sat` | "on"? |
| 4 ("on") | `… sat on` | "the"? |
| 5 ("the") | `… on the` | **"mat"?** ← the one we use for generation |

- 🏋️ **Training uses all 6 predictions** (each is compared to the true next token, giving 6 loss terms from one pass).
- 🚀 **Inference uses only the last one** (the others are discarded, or never computed thanks to the KV cache; see Chapter 12).

### 7.3 How information flows to the last position

The final position ("the") is the only one whose vector produces our prediction. So how does it "know" about "cat" and "sat"?

- In each block, its **attention** pulls information from all earlier positions into its residual stream.
- Earlier positions have *themselves* already gathered information from their predecessors in previous layers.
- After 32 layers of this, the last vector holds a rich summary of the whole prompt, tuned specifically to help predict what comes next.

```mermaid
flowchart LR
    subgraph L1["Layer 1"]
      a1[The] --> c1[cat]
      a1 --> s1[sat]
      c1 --> s1
    end
    subgraph L2["Layer 2"]
      s2[sat] --> o2[on]
      c2[cat] --> o2
    end
    subgraph LN["Layer 32"]
      x["… all earlier tokens …"] --> t["'the' (last)<br/>→ predicts 'mat'"]
    end
    L1 --> L2 --> LN
```

🧠 **Rough layer roles** (an empirical tendency, not a rule):
- **Early layers:** local syntax, token identity, "what word is this, really?"
- **Middle layers:** semantic relationships, facts, entity tracking
- **Late layers:** shaping the representation into a specific next-token prediction

### 7.4 FLOPs in one forward pass

A useful rule of thumb: **a forward pass costs about `2 × N_params` FLOPs per token** (one multiply plus one add per weight), plus attention's `T²` term.

Llama-2-7B: 2 × 6.7B ≈ **13.4 GFLOPs per token**. For a 1,000-token prompt that's ~13.4 TFLOPs, a fraction of a second on a modern GPU.

### 7.5 A complete block in PyTorch

```python
import torch, torch.nn as nn, torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__(); self.eps = eps; self.weight = nn.Parameter(torch.ones(d))
    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

def rope(x, base=10000.0):                      # x: (B, H, T, d_head)
    T, d = x.shape[-2], x.shape[-1]
    theta = base ** (-torch.arange(0, d, 2, device=x.device).float() / d)   # (d/2,)
    ang = torch.arange(T, device=x.device).float()[:, None] * theta[None]   # (T, d/2)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out

class Block(nn.Module):
    def __init__(self, d, n_heads, d_ff):
        super().__init__()
        self.h, self.dh = n_heads, d // n_heads
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.w_gate = nn.Linear(d, d_ff, bias=False)
        self.w_up   = nn.Linear(d, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d, bias=False)

    def forward(self, x):                                   # (B, T, d)
        B, T, d = x.shape
        a = self.norm1(x)
        q, k, v = (w(a).view(B, T, self.h, self.dh).transpose(1, 2)
                   for w in (self.wq, self.wk, self.wv))     # (B, H, T, dh)
        q, k = rope(q), rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(y.transpose(1, 2).reshape(B, T, d))  # residual 1
        b = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(b)) * self.w_up(b))  # residual 2
        return x

class TinyLlama(nn.Module):
    def __init__(self, V=32000, d=256, n_heads=8, d_ff=688, L=4):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.blocks = nn.ModuleList(Block(d, n_heads, d_ff) for _ in range(L))
        self.norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, V, bias=False)

    def forward(self, ids):                     # (B, T)
        x = self.emb(ids)                       # (B, T, d)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.norm(x))       # (B, T, V) logits

model = TinyLlama()
logits = model(torch.tensor([[1, 450, 6635, 3290, 373, 278]]))
print(logits.shape)                             # torch.Size([1, 6, 32000])
print(sum(p.numel() for p in model.parameters()) / 1e6, "M params")
```

This really is the whole architecture of a Llama-style model. Real implementations add a KV cache, GQA, and fused kernels, but the math is the same.

⚠️ **Misconception: "The model plans the whole answer and then writes it."** Each forward pass outputs exactly **one** next-token distribution. Any "planning" has to be encoded inside the hidden states at each step. Models do show signs of looking ahead internally, but the interface is strictly one token at a time.

---

## Chapter 8 — Logits and Probabilities

### 8.1 The vocabulary projection (LM head / unembedding)

After the final norm, each position has a vector `h ∈ ℝ^{d_model}`. We need **one score per vocabulary token**. A matrix multiplication does it:

$$\mathbf{z} = \mathbf{h}\,W_U \qquad W_U \in \mathbb{R}^{d_{model} \times V}$$

- `z` has length `V`; these scores are the **logits**
- `z_j = h · W_U[:, j]`: the logit for token `j` is a **dot product** between the hidden state and token j's "output embedding" (column j)

🧠 The model's final hidden state is a vector that "points toward" the right next token. The logit measures how well it aligns with each candidate token's direction.

**Weight tying:** many models (GPT-2, Gemma) set `W_U = Eᵀ`, reusing the input embedding matrix. That saves V × d parameters, and it makes sense: a token's input meaning and output meaning should be related. Llama-2 does **not** tie them.

### 8.2 Worked example

`d_model = 4`, final hidden state for the last position of "The cat sat on the":

```
h = [1.0, 0.5, −0.5, 2.0]

Output embeddings (columns of W_U, shown as rows for readability) for 5 candidates:
mat    [ 0.8,  0.1, −0.3,  1.2]
floor  [ 0.6,  0.2, −0.1,  0.9]
dog    [ 0.1,  0.9,  0.2, −0.4]
sat    [−0.5,  0.3,  0.8,  0.1]
.      [ 0.0, −0.2,  0.1,  0.3]

Logits (dot products):
mat   = 1.0·0.8 + 0.5·0.1 + (−0.5)(−0.3) + 2.0·1.2 = 0.80 + 0.05 + 0.15 + 2.40 =  3.40
floor = 0.60 + 0.10 + 0.05 + 1.80                                               =  2.55
dog   = 0.10 + 0.45 − 0.10 − 0.80                                               = −0.35
sat   = −0.50 + 0.15 − 0.40 + 0.20                                              = −0.55
.     = 0.00 − 0.10 − 0.05 + 0.60                                               =  0.45
```

### 8.3 What a logit is, and isn't

- A **logit** is an unnormalized score. It can be any real number: negative, positive, large.
- Only **differences** between logits matter. Adding 100 to every logit doesn't change the probabilities, because softmax is shift-invariant.
- Formally, a logit is a log-probability **up to a constant**: `z_j = log p_j + C`.

### 8.4 Softmax: from logits to probabilities

$$p_j = \frac{e^{z_j}}{\sum_{k=1}^{V} e^{z_k}}$$

```
exp:   mat 29.96   floor 12.81   dog 0.70   sat 0.58   . 1.57      (sum = 45.62)
probs: mat 0.6568  floor 0.2807  dog 0.0154  sat 0.0126  . 0.0344   (sum = 1.0000)
```

(In a real model the sum runs over all 32,000 tokens; here we pretend only these 5 exist.)

Note how the exponential **amplifies** gaps: a logit difference of 0.85 (mat vs floor) becomes a probability ratio of e^0.85 ≈ 2.3×.

**Why exp?** It's always positive (probabilities can't be negative), it's monotonic (a higher score means a higher probability), it's smooth (so we can differentiate it), and it pairs naturally with the log in the cross-entropy loss (Chapter 10), giving a very clean gradient.

### 8.5 The resulting distribution

The model's actual output is a **full probability distribution**:

```
P(next | "The cat sat on the") =
  mat    ██████████████████████████  65.7%
  floor  ███████████                 28.1%
  .      █                            3.4%
  dog    ▌                            1.5%
  sat    ▌                            1.3%
```

The model doesn't "choose" anything. It describes a distribution. **The choice is made by a separate decoding procedure** (Chapter 9) that you control with parameters like temperature.

### 8.6 Log-probabilities

Probabilities of long sequences multiply, and the products quickly underflow (0.1^100 = 1e-100). So we work in **log space**, where products become sums:

$$\log P(\text{sequence}) = \sum_t \log p(\text{token}_t \mid \text{previous tokens})$$

`log(0.6568) = −0.420`. APIs that return "logprobs" are giving you exactly these numbers.

```python
import numpy as np
z = np.array([3.40, 2.55, -0.35, -0.55, 0.45])
p = np.exp(z - z.max()); p /= p.sum()
print(p.round(4))                   # [0.6568 0.2807 0.0154 0.0126 0.0344]
log_p = z - (z.max() + np.log(np.exp(z - z.max()).sum()))   # stable log-softmax
print(log_p.round(3))               # [-0.42  -1.27  -4.17  -4.37  -3.37]
```

⚠️ **Misconception: "High probability = true."** Probabilities measure what's *likely as text given the training data*, not what's factually correct. A confident wrong answer is still a high-probability continuation. That's one root of hallucination (Chapter 13).

---

## Chapter 9 — Text Generation and Decoding

### 9.1 Autoregressive generation

"Autoregressive" means **each output is fed back in as input**. Generation is a loop:

```python
def generate(model, tokenizer, prompt, max_new_tokens=50):
    ids = tokenizer.encode(prompt)
    for _ in range(max_new_tokens):
        logits = model(ids)               # (T, V)
        next_logits = logits[-1]          # (V,): only the last position matters
        next_id = choose(next_logits)     # decoding strategy (this chapter)
        if next_id == tokenizer.eos_id:   # stopping criterion
            break
        ids.append(next_id)               # feed it back in
    return tokenizer.decode(ids)
```

```mermaid
sequenceDiagram
    participant U as User
    participant T as Tokenizer
    participant M as Model
    participant D as Decoder (sampler)
    U->>T: "The cat sat on the"
    T->>M: [464, 3797, 3332, 319, 262]
    loop until EOS or max tokens
        M->>D: logits for last position (V,)
        D->>D: temperature → top-k/top-p → sample
        D->>M: append next_id (e.g. " mat")
    end
    M->>T: all generated IDs
    T->>U: " mat and purred."
```

**Streaming** (text appearing word by word in a chat UI) is just this loop sending each token to the client as soon as it's chosen.

### 9.2 Greedy decoding

Always pick the most likely token:

$$\text{next} = \arg\max_j\ p_j$$

From our example: `mat` (65.7%). It's deterministic, fast, and good for short factual answers. But it tends to produce **repetitive loops** ("I think that I think that I think…") and bland text, and it can miss sequences that are better overall because of a slightly worse first token.

**Beam search** keeps the top-B partial sequences at each step and returns the one with the best total log-probability. It's useful for translation; it's rarely used for chat because its outputs are generic.

### 9.3 Temperature

Divide logits by a temperature `τ` before softmax:

$$p_j = \frac{e^{z_j / \tau}}{\sum_k e^{z_k / \tau}}$$

- `τ < 1` sharpens the distribution (more confident, more deterministic)
- `τ = 1` leaves it unchanged
- `τ > 1` flattens it (more random, more "creative")
- `τ → 0` approaches greedy decoding

**Worked example**, logits `[2.0, 1.0, 0.1]`:

| τ | Scaled logits | exp | Probabilities |
|---|---|---|---|
| 0.5 | [4.0, 2.0, 0.2] | [54.60, 7.39, 1.22] | **[0.864, 0.117, 0.019]** |
| 1.0 | [2.0, 1.0, 0.1] | [7.39, 2.72, 1.11] | **[0.659, 0.242, 0.099]** |
| 2.0 | [1.0, 0.5, 0.05] | [2.72, 1.65, 1.05] | **[0.502, 0.304, 0.194]** |

The top token goes from 86% → 66% → 50% as temperature rises.

⚠️ **Misconception: "Temperature 0 makes the model 'more accurate'."** It makes output *deterministic* (in theory; GPU arithmetic can still introduce tiny variations). It doesn't add knowledge. For reasoning tasks, moderate sampling with several attempts can even beat greedy decoding.

### 9.4 Top-k sampling

Keep only the `k` highest-probability tokens, renormalize, then sample.

**Example**, probs `[0.50, 0.25, 0.15, 0.07, 0.03]` with k = 2:

```
keep [0.50, 0.25] → sum 0.75 → renormalize → [0.667, 0.333]
```

It cuts off the long tail of nonsense tokens. The weakness is that a fixed k is wrong in both directions: when the model is very sure, k = 50 still allows 49 bad options; when many words are plausible, k = 5 is too restrictive.

### 9.5 Top-p (nucleus) sampling

Keep the **smallest set of top tokens whose cumulative probability reaches p**, then renormalize.

**Example**, same probs, p = 0.9:

```
sorted:     0.50   0.25   0.15   0.07   0.03
cumulative: 0.50   0.75   0.90 ← reaches 0.9, stop here
keep [0.50, 0.25, 0.15] → sum 0.90 → [0.556, 0.278, 0.167]
```

The number of candidates **adapts** to the model's confidence: when it's sure, the nucleus might hold 1–2 tokens; when it's uncertain, it might hold 100.

**Min-p** (a newer alternative): keep tokens with `p ≥ min_p × p_max`. For example, with min_p = 0.1 and p_max = 0.5, keep tokens with p ≥ 0.05.

### 9.6 Repetition penalties

Language models are prone to loops. Common fixes adjust logits **before** softmax, based on the tokens generated so far:

**Repetition penalty** (CTRL-style, Hugging Face `repetition_penalty`, r > 1):

$$z_j \leftarrow \begin{cases} z_j / r & \text{if } z_j > 0 \\ z_j \times r & \text{if } z_j \le 0 \end{cases} \quad \text{for every token } j \text{ already present}$$

Example with r = 1.2: a seen token with logit 3.0 → 2.5; one with logit −1.0 → −1.2. Both become less likely.

**Frequency and presence penalties** (OpenAI-style API parameters):

$$z_j \leftarrow z_j - \alpha_{\text{freq}} \cdot \text{count}_j - \alpha_{\text{pres}} \cdot \mathbb{1}[\text{count}_j > 0]$$

The frequency penalty grows with each repetition; the presence penalty is a flat one-time cost for having appeared at all.

### 9.7 Stopping criteria

Generation ends when any of these happens:

1. The model emits an **EOS / end-of-turn token** (`<|endoftext|>`, `</s>`, `<|im_end|>`, …)
2. **`max_new_tokens`** is reached
3. A user-defined **stop sequence** appears (e.g. `"\nUser:"`)
4. The **context window** is full

### 9.8 The full sampling pipeline, in order

```mermaid
flowchart LR
    A["logits (V,)"] --> B["repetition / frequency<br/>penalties"] --> C["÷ temperature"] --> D["top-k filter"] --> E["top-p filter"] --> F["softmax"] --> G["random sample<br/>(or argmax if greedy)"] --> H["next token ID"]
```

```python
import numpy as np

def sample_next(logits, generated, temperature=0.8, top_k=50, top_p=0.9,
                rep_penalty=1.1, rng=np.random.default_rng()):
    z = logits.astype(float).copy()
    # 1. repetition penalty
    for t in set(generated):
        z[t] = z[t] / rep_penalty if z[t] > 0 else z[t] * rep_penalty
    # 2. greedy shortcut
    if temperature == 0:
        return int(np.argmax(z))
    # 3. temperature
    z = z / temperature
    # 4. top-k: mask everything below the k-th largest logit
    if top_k and top_k < len(z):
        kth = np.sort(z)[-top_k]
        z[z < kth] = -np.inf
    # 5. softmax
    p = np.exp(z - z.max()); p /= p.sum()
    # 6. top-p (nucleus)
    order = np.argsort(-p)
    cum = np.cumsum(p[order])
    cutoff = np.searchsorted(cum, top_p) + 1     # smallest prefix reaching top_p
    keep = order[:cutoff]
    p_final = np.zeros_like(p); p_final[keep] = p[keep]; p_final /= p_final.sum()
    # 7. sample
    return int(rng.choice(len(p_final), p=p_final))

logits = np.array([3.40, 2.55, -0.35, -0.55, 0.45])   # mat, floor, dog, sat, .
print(sample_next(logits, generated=[3], temperature=0))   # 0 -> "mat" (greedy)
print([sample_next(logits, [3], 1.0, top_k=3, top_p=0.9) for _ in range(10)])
```

### 9.9 Why generation is sequential

Token 7 can't be computed before token 6 exists, because it depends on it. Training is parallel across positions (we already know all the tokens); **generation is inherently serial.** A 500-token answer needs 500 forward passes. That's why output tokens cost more than input tokens and why inference engineering (Chapter 12) matters so much.

✏️ **Exercises**

1. Logits `[2, 1, 0.1]` at τ = 0.1: what's the approximate probability of the top token?
2. Probs `[0.4, 0.3, 0.2, 0.1]`, top-p = 0.65. Which tokens survive, and what are their renormalized probabilities?
3. Why apply the repetition penalty *before* temperature and not after softmax?

<details><summary>Answers</summary>

1. Scaled logits [20, 10, 1]; e^20 dwarfs e^10, so p ≈ 1 − e^−10 ≈ **0.99995**: essentially greedy.
2. Cumulative: 0.4, 0.7 → keep the first two (0.7 ≥ 0.65): **[0.571, 0.429]**
3. Penalties are defined on logits (scores); applied there, they flow consistently through temperature and filtering. Editing probabilities afterwards would require renormalizing and breaks the "score → distribution" pipeline.
</details>

---
## Chapter 10 — How Neural Networks Learn

So far the weights (E, W_Q, W_K, W_V, W_O, FFN matrices, norms, W_U) were just "given." This chapter explains how they get their values.

### 10.1 Neurons, weights, and biases

A single **neuron** computes:

$$y = f(\mathbf{w}\cdot\mathbf{x} + b)$$

- `x`: input vector
- `w`: **weights**, one per input, saying how much each input matters (and in which direction)
- `b`: **bias**, a learned offset that shifts the threshold at which the neuron "fires"
- `f`: an activation function

A **layer** is many neurons side by side, which is exactly a matrix multiplication: `y = f(xW + b)`. Every `nn.Linear` in Chapter 7 is a layer of neurons. **"Parameters" = all the weights and biases.** Llama-2-7B has 6.74 billion of them.

(Many modern LLMs drop the biases in their linear layers; empirically they add little.)

### 10.2 The learning problem

We have a function `f(input; θ)` where **θ** (theta) stands for *all* the parameters. We want θ such that the model's predictions match the data. Learning has three ingredients:

1. A **loss function** that measures how wrong the prediction is (one number)
2. **Gradients** that say, for every parameter, which direction reduces the loss
3. An **optimizer** that takes a small step in that direction, repeated millions of times

```mermaid
flowchart LR
    D["Batch of text"] --> F["Forward pass<br/>(compute logits)"]
    F --> L["Loss<br/>(cross-entropy)"]
    L --> B["Backward pass<br/>(backpropagation → gradients)"]
    B --> O["Optimizer step<br/>(AdamW updates θ)"]
    O --> F
```

### 10.3 Loss for language models: cross-entropy

For each position, the model outputs probabilities `p` over V tokens. The training data says the true next token is `y`. The **cross-entropy loss** is:

$$\mathcal{L} = -\log p_y$$

That is, **the negative log of the probability the model assigned to the correct token.**

**Worked example** (from Chapter 8, true next token = "mat"):

```
p(mat) = 0.6568     →  loss = −ln(0.6568) = 0.420
```

How the loss behaves:

| p(correct) | Loss | Interpretation |
|---|---|---|
| 1.00 | 0.000 | Perfect |
| 0.66 | 0.420 | Decent |
| 0.10 | 2.303 | Poor |
| 0.01 | 4.605 | Bad |
| → 0 | → ∞ | Confidently wrong is punished without limit |

For a whole sequence we average over positions (and over the batch):

$$\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \log p_\theta(x_{t+1} \mid x_{\le t})$$

**Perplexity** = `exp(average loss)`. A loss of 2.0 corresponds to perplexity e² ≈ 7.4, which you can read as "the model is as uncertain as if choosing uniformly among ~7.4 tokens."

🧠 **Why "cross-entropy"?** The full formula is `−Σ_j q_j log p_j`, where `q` is the true distribution. For next-token prediction, `q` is one-hot (1 for the true token, 0 elsewhere), so only the `−log p_y` term survives.

**Why log and not just `1 − p`?** The log punishes confident mistakes far more and has a much nicer gradient when combined with softmax (10.6). It also comes directly from **maximum likelihood**: minimizing `−log p` over the data is the same as maximizing the probability the model assigns to the real text.

### 10.4 Gradients: which way is downhill?

A **derivative** measures how much the output changes when you nudge the input:

$$\frac{df}{dx} \approx \frac{f(x + \epsilon) - f(x)}{\epsilon}$$

Example: `f(w) = w²` has `df/dw = 2w`. At `w = 3`, the slope is 6: increasing w slightly increases f by about 6× as much.

A **gradient** is the vector of partial derivatives with respect to every parameter:

$$\nabla_\theta \mathcal{L} = \left[\frac{\partial \mathcal{L}}{\partial \theta_1},\ \frac{\partial \mathcal{L}}{\partial \theta_2},\ \dots\right]$$

It has **exactly the same shape as the parameters**: one number per weight. It points in the direction of *steepest increase* in loss. So we move the opposite way.

🧠 **Hiking analogy.** You're on a foggy mountain (the loss surface in billions of dimensions) and want to reach the valley. You can't see far, but you can feel the slope under your feet (the gradient). Take a small step downhill. Repeat.

### 10.5 Gradient descent

$$\theta \leftarrow \theta - \eta\, \nabla_\theta \mathcal{L}$$

- `η` (eta): the **learning rate**, the step size (e.g. 3e-4)

**Worked example:** a one-weight model `ŷ = w·x`, loss `L = (ŷ − y)²`, with data `x = 3, y = 12` (so the ideal is w = 4), starting at w = 2, η = 0.01.

```
Step 1:
  ŷ = 2 × 3 = 6
  L = (6 − 12)² = 36
  dL/dw = 2(ŷ − y) · x = 2 × (−6) × 3 = −36       ← negative: increasing w lowers the loss
  w ← 2 − 0.01 × (−36) = 2.36

Step 2:
  ŷ = 2.36 × 3 = 7.08,  L = (7.08 − 12)² = 24.2   ← loss dropped from 36
  dL/dw = 2 × (−4.92) × 3 = −29.52
  w ← 2.36 + 0.2952 = 2.655
…converges toward w = 4
```

**The learning rate matters:**
- Too small → painfully slow training
- Too large → overshoots the valley and diverges (the loss explodes to NaN)

**Stochastic / mini-batch gradient descent:** computing the gradient over all training data is impossible (trillions of tokens), so each step uses a **mini-batch** (e.g. 4 million tokens). The gradient is noisy but cheap, and the noise even helps generalization.

### 10.6 Backpropagation: the chain rule at scale

A network is a chain of functions: `loss = L(f₃(f₂(f₁(x))))`. The **chain rule** says derivatives along a chain multiply:

$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial f_3}\cdot\frac{\partial f_3}{\partial f_2}\cdot\frac{\partial f_2}{\partial f_1}\cdot\frac{\partial f_1}{\partial x}$$

**Backpropagation** applies this efficiently: run forward and save intermediate values, then walk **backwards** from the loss, multiplying local derivatives and handing each layer the gradient of the loss with respect to its output.

#### Worked example: a 2-weight network

Network: `h = ReLU(w₁ · x)`, `ŷ = w₂ · h`, `L = (ŷ − y)²`
Values: `x = 2, y = 2, w₁ = 0.5, w₂ = 3`

**Forward pass** (save everything):
```
z  = w₁·x = 0.5 × 2 = 1.0
h  = ReLU(1.0) = 1.0
ŷ  = w₂·h = 3 × 1.0 = 3.0
L  = (3 − 2)² = 1.0
```

**Backward pass** (chain rule, from the loss backwards):
```
∂L/∂ŷ  = 2(ŷ − y)            = 2(3 − 2) = 2
∂L/∂w₂ = ∂L/∂ŷ · ∂ŷ/∂w₂ = 2 · h         = 2 × 1.0 = 2
∂L/∂h  = ∂L/∂ŷ · ∂ŷ/∂h  = 2 · w₂        = 2 × 3   = 6
∂L/∂z  = ∂L/∂h · ReLU'(z) = 6 × 1       = 6        (ReLU' = 1 because z > 0)
∂L/∂w₁ = ∂L/∂z · ∂z/∂w₁ = 6 · x         = 6 × 2   = 12
```

**Update** (η = 0.01):
```
w₂ ← 3 − 0.01 × 2  = 2.98
w₁ ← 0.5 − 0.01 × 12 = 0.38
New forward: h = 0.76, ŷ = 2.2648, L = 0.0701   ← loss fell from 1.0 to 0.07
```

**Verify with code** (numerical vs analytical gradient):

```python
def loss(w1, w2, x=2.0, y=2.0):
    h = max(0.0, w1 * x)
    return (w2 * h - y) ** 2

w1, w2, eps = 0.5, 3.0, 1e-6
num_dw1 = (loss(w1 + eps, w2) - loss(w1 - eps, w2)) / (2 * eps)
num_dw2 = (loss(w1, w2 + eps) - loss(w1, w2 - eps)) / (2 * eps)
print(round(num_dw1, 4), round(num_dw2, 4))      # 12.0 2.0 (matches the hand calculation)
print(loss(w1 - 0.01 * 12, w2 - 0.01 * 2))       # 0.0701...
```

In PyTorch, `loss.backward()` does this automatically for billions of parameters (**autograd**): every operation records how to compute its local derivative.

```python
import torch
w1 = torch.tensor(0.5, requires_grad=True)
w2 = torch.tensor(3.0, requires_grad=True)
x, y = torch.tensor(2.0), torch.tensor(2.0)
L = (w2 * torch.relu(w1 * x) - y) ** 2
L.backward()
print(w1.grad, w2.grad)     # tensor(12.) tensor(2.)
```

#### The single most important gradient in LLMs: softmax + cross-entropy

For logits `z`, probabilities `p = softmax(z)`, and true token `y`:

$$\frac{\partial \mathcal{L}}{\partial z_j} = p_j - \mathbb{1}[j = y]$$

**"Predicted probability minus the truth."** Using our Chapter 8 example (true token "mat"):

```
p       = [0.6568, 0.2807, 0.0154, 0.0126, 0.0344]     (mat, floor, dog, sat, .)
one-hot = [1,      0,      0,      0,      0     ]
grad z  = [−0.3432, 0.2807, 0.0154, 0.0126, 0.0344]
```

Gradient descent *subtracts* the gradient, so the logit for "mat" goes **up** and every other logit goes **down** in proportion to how much probability it wrongly took. Then this gradient flows backwards through `W_U`, through all 32 blocks, into the attention and FFN weights and the embedding rows, adjusting each one a tiny bit.

<details><summary>Derivation (optional)</summary>

L = −z_y + log Σ_k e^{z_k}. Differentiate with respect to z_j: the first term gives −1 if j = y; the second gives e^{z_j} / Σ_k e^{z_k} = p_j. So ∂L/∂z_j = p_j − 1[j = y].
</details>

### 10.7 Optimizers: SGD, Momentum, Adam, AdamW

Plain gradient descent uses the same step size for every parameter. Real loss landscapes are steep in some directions and flat in others, so that's inefficient.

**Momentum** keeps a running average of past gradients, like a ball rolling downhill that builds speed and smooths out the noise.

**Adam** (Adaptive Moment Estimation) keeps **two** running averages *per parameter*:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t \qquad \text{(1st moment: mean gradient = direction)}$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2 \qquad \text{(2nd moment: mean squared gradient = scale)}$$
$$\hat m_t = \frac{m_t}{1-\beta_1^t}, \quad \hat v_t = \frac{v_t}{1-\beta_2^t} \qquad \text{(bias correction, since m, v start at 0)}$$
$$\theta_t = \theta_{t-1} - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}$$

- `g_t`: the current gradient
- `β₁ = 0.9`, `β₂ = 0.95–0.999`: decay rates
- `ε ≈ 1e-8`: avoids division by zero

**Worked example** (the 1-weight problem: w = 2, g = −36, η = 0.1, step t = 1):

```
m₁ = 0.9·0 + 0.1·(−36)      = −3.6
v₁ = 0.999·0 + 0.001·(1296) = 1.296
m̂₁ = −3.6 / (1 − 0.9)        = −36
v̂₁ = 1.296 / (1 − 0.999)     = 1296
step = 0.1 × (−36) / (√1296) = 0.1 × (−36/36) = −0.1
w ← 2 − (−0.1) = 2.1
```

Notice that the step size is ≈ η **regardless of how big the gradient was**. Adam normalizes each parameter's step by its typical gradient size, so parameters with tiny gradients still learn, and those with huge gradients don't blow up.

**AdamW** adds **decoupled weight decay**: `θ ← θ − η·λ·θ` each step (λ ≈ 0.1), which gently pulls weights toward zero to prevent overfitting. AdamW is the standard optimizer for LLM training.

```python
import torch
model = torch.nn.Linear(10, 1)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
x, y = torch.randn(32, 10), torch.randn(32, 1)
for step in range(100):
    loss = ((model(x) - y) ** 2).mean()
    opt.zero_grad()       # clear old gradients
    loss.backward()       # backprop: fill .grad for every parameter
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # guard against spikes
    opt.step()            # AdamW update
```

**Memory cost:** Adam stores `m` and `v` for *every* parameter, so the optimizer state is twice the model size.

### 10.8 Other training essentials

| Technique | What it does | Why |
|---|---|---|
| **Learning-rate warmup** | Start with η ≈ 0 and ramp up over the first ~2,000 steps | Adam's statistics are unreliable at first; big early steps can wreck the model |
| **Cosine decay** | Slowly lower η to ~10% of its peak | Big steps to explore early, small steps to settle in late |
| **Gradient clipping** | If ‖g‖ > 1.0, rescale g to norm 1.0 | Prevents rare huge gradients from destroying training |
| **Mixed precision (bf16)** | Do matmuls in 16-bit and keep a master copy of the weights in 32-bit | Roughly 2× faster and half the activation memory |
| **Initialization** | Small random weights (e.g. std 0.02) | All-zero weights would make every neuron identical forever |
| **Dropout** | Randomly zero activations during training | Regularization (often 0 in big LLM pretraining) |

**Training memory rule of thumb** (mixed precision + AdamW): about **16 bytes per parameter**: bf16 weights (2) + bf16 gradients (2) + fp32 master weights (4) + Adam m (4) + Adam v (4), *plus* activations. A 7B model needs ~112 GB before activations, which is why training needs many GPUs while inference can fit on one.

### 10.9 Training vs inference, again

| | 🏋️ Training step | 🚀 Inference step |
|---|---|---|
| Forward pass | Yes, all positions in parallel | Yes |
| Save activations | Yes (needed for backprop) | No |
| Loss | Yes | No (no labels) |
| Backward pass | Yes (≈ 2× the forward cost) | No |
| Optimizer update | Yes | No; **weights are frozen** |
| Compute per token | ≈ **6 × N** FLOPs | ≈ **2 × N** FLOPs |

⚠️ **Misconception: "The model learns from my conversation."** During inference the weights never change. The model can *use* information in its context window ("in-context learning"), but that's temporary: it lives only in the activations of the current pass. A conversation can only end up in the weights if it's later used as training data in a separate training run.

✏️ **Exercises**

1. The model gives the true token probability 0.25. What's the loss? What's the gradient for the true token's logit?
2. In 10.5, compute step 3's new w.
3. Why does Adam's first step have size ≈ η no matter the gradient magnitude?

<details><summary>Answers</summary>

1. −ln(0.25) = **1.386**; gradient = 0.25 − 1 = **−0.75**
2. ŷ = 2.655 × 3 = 7.965; grad = 2(7.965 − 12)(3) = −24.21; w = 2.655 + 0.2421 = **2.897**
3. After bias correction, m̂₁ = g and v̂₁ = g², so the step is η·g/|g| = ±η.
</details>

---

## Chapter 11 — LLM Training Stages

A modern chat model is built in stages. Each stage uses the same machinery (forward, loss, backward, update) with different data and objectives.

```mermaid
flowchart LR
    A["Random weights"] --> B["1. Pretraining<br/>trillions of tokens<br/>next-token prediction"]
    B --> C["Base model<br/>(autocompletes text)"]
    C --> D["2. Supervised fine-tuning (SFT)<br/>~10k–1M curated<br/>prompt → response pairs"]
    D --> E["Instruction-following model"]
    E --> F["3. Preference tuning<br/>RLHF (reward model + PPO)<br/>or DPO"]
    F --> G["Chat / assistant model"]
    G --> H["4. (optional) Quantization,<br/>distillation for deployment"]
```

### 11.1 Pretraining

**Objective:** next-token prediction (cross-entropy) on a vast corpus: web pages, books, code, papers, often 1–15+ trillion tokens.

**What happens:** to predict the next token well across *all* of that text, the model is forced to learn grammar, facts, reasoning patterns, coding conventions, multiple languages, and more. **All of these capabilities come from one simple objective.**

**How a batch is built:**

```
Raw documents → tokenize → concatenate with <eos> separators → cut into chunks of T+1 tokens

chunk = [464, 3797, 3332, 319, 262, 2603, 13]      ("The cat sat on the mat.")
input  = chunk[:-1] = [464, 3797, 3332, 319, 262, 2603]
target = chunk[1:]  = [3797, 3332, 319, 262, 2603, 13]
```

**Inputs and targets are the same sequence shifted by one.** Position t's target is token t+1. Thanks to the causal mask, one forward pass yields T predictions and T loss terms.

```python
import torch.nn.functional as F
# logits: (B, T, V), targets: (B, T)
loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
```

**Scale numbers:**
- **Compute:** training FLOPs ≈ **6 × N × D** (N = parameters, D = training tokens). Llama-2-7B: 6 × 6.7e9 × 2e12 ≈ **8 × 10²²** FLOPs.
- **Chinchilla scaling (2022):** for a fixed compute budget, the best results came from roughly **20 tokens per parameter**. Modern models often train far past that (Llama 3 8B: ~15T tokens, ~1,900 tokens per parameter) because a smaller, over-trained model is cheaper to *serve*.

**Result: a base model.** Ask it "What is the capital of France?" and it might continue with "What is the capital of Germany? What is the capital of…", because it's completing a document that looks like a quiz, not answering you.

### 11.2 Supervised fine-tuning (SFT) / instruction tuning

**Objective:** the same cross-entropy loss, but on curated **(prompt, ideal response)** pairs written or checked by humans (or strong models), formatted with the chat template.

**Key detail: loss masking.** We compute loss only on the **response** tokens, not on the prompt:

```
tokens:  <|user|> What sat on the mat ? <|assistant|> The cat . <|end|>
mask:       0      0    0  0   0   0  0       0        1   1  1    1
```

The model learns to *produce* answers, not to imitate user questions.

```python
loss_per_token = F.cross_entropy(logits.view(-1, V), targets.view(-1), reduction="none")
loss = (loss_per_token * loss_mask.view(-1)).sum() / loss_mask.sum()
```

**Instruction tuning** is SFT on a broad mix of tasks phrased as instructions ("Summarize…", "Translate…", "Write a function…"), so the model generalizes to instructions it hasn't seen.

SFT uses far less data than pretraining (thousands to millions of examples) and teaches **format and behavior** much more than new knowledge.

### 11.3 RLHF: Reinforcement Learning from Human Feedback

SFT can only imitate demonstrations. But it's often easier for humans to **compare** two answers than to write the perfect one. RLHF uses those comparisons.

**Step 1: collect preferences.** For a prompt, sample two responses; a human picks the better one → `(prompt, chosen y_w, rejected y_l)`.

**Step 2: train a reward model** `r(x, y)`, usually the LLM with its LM head replaced by a single-number output, using the **Bradley–Terry** loss:

$$\mathcal{L}_{RM} = -\log \sigma\big(r(x, y_w) - r(x, y_l)\big)$$

`σ(z) = 1/(1+e^{−z})` (sigmoid). The loss is small when the chosen response scores well above the rejected one.

Example: `r_w = 2.0`, `r_l = 0.5` → `σ(1.5) = 0.818` → loss = **0.201**. If the scores were reversed, σ(−1.5) = 0.182 → loss = 1.70.

**Step 3: optimize the LLM against the reward model** with RL (usually **PPO**). The model generates responses, the reward model scores them, and the policy is updated to raise the reward, **with a KL penalty** that keeps it close to the SFT model:

$$\max_\theta\ \mathbb{E}\big[r(x,y)\big] - \beta\,\text{KL}\big(\pi_\theta(y|x)\ \|\ \pi_{\text{SFT}}(y|x)\big)$$

**Why the KL penalty?** Without it, the model finds "reward hacks," weird outputs that fool the reward model (e.g. extreme verbosity or flattery), and drifts into gibberish.

### 11.4 DPO: Direct Preference Optimization

DPO (2023) gets RLHF-like results **without a separate reward model or RL loop**. It uses the same preference pairs and a simple classification-style loss:

$$\mathcal{L}_{DPO} = -\log\sigma\!\left(\beta\left[\log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right]\right)$$

- `π_θ`: the model being trained; `π_ref`: a frozen copy of the SFT model
- `log π(y|x)`: the sum of the token log-probs of the full response
- `β`: how far the model may move from the reference (e.g. 0.1)

**Worked example** (β = 0.1):
```
Chosen:   log π_θ = −10,  log π_ref = −12  → log ratio = +2
Rejected: log π_θ = −15,  log π_ref = −14  → log ratio = −1
β × (2 − (−1)) = 0.3   →   loss = −log σ(0.3) = −log(0.574) = 0.554
```

Minimizing the loss raises the likelihood of chosen responses and lowers that of rejected ones, relative to the reference. It's simpler, more stable, and cheaper than PPO, and it's widely used.

**Other post-training methods you'll hear about:**
- **RLAIF / Constitutional AI**: preferences produced by an AI model following written principles
- **RL with verifiable rewards**: for math and code, reward = "did the answer check out / did the tests pass?" This is central to training "reasoning" models that produce long chains of thought.
- **Distillation**: train a small model to imitate a large model's outputs or probability distributions

### 11.5 Quantization (as a post-training step)

After training, weights are often converted from 16-bit to 8-bit or 4-bit numbers so the model is smaller and faster to serve. It's not really "training," but it's the last step before deployment. Details are in Chapter 12.

| Stage | Data | Loss | Teaches |
|---|---|---|---|
| Pretraining | Trillions of raw tokens | Cross-entropy, all tokens | Knowledge, language, skills |
| SFT | Curated prompt→response | Cross-entropy, response tokens only | Following instructions, format, persona |
| RLHF / DPO | Human (or AI) preference pairs | Reward + KL / DPO loss | Helpfulness, harmlessness, tone, judgment |
| Quantization | Small calibration set (or none) | Minimize reconstruction error | Nothing new; it compresses |

⚠️ **Misconception: "Fine-tuning is how you add knowledge."** SFT and RLHF mostly shape *behavior*. Adding lots of new facts by fine-tuning is unreliable and can raise hallucination. For new or private knowledge, **retrieval** (putting the documents in the context, i.e. RAG) usually works better.

---
## Chapter 12 — Inference Engineering

Training happens once; inference happens billions of times. This chapter explains what limits speed and memory when you *serve* a model, and the techniques used to get around those limits.

### 12.1 The naive approach and its waste

The naive generation loop (Chapter 9) re-runs the **entire sequence** through the model for every new token:

```
step 1: process [The, cat, sat, on, the]          → "mat"
step 2: process [The, cat, sat, on, the, mat]     → "."
step 3: process [The, cat, sat, on, the, mat, .]  → <eos>
```

But because of the causal mask, **the K and V vectors for "The", "cat", … never change** when new tokens are added: a token's K and V depend only on itself and tokens before it. Recomputing them every step is pure waste, and the cost grows quadratically with output length.

### 12.2 The KV cache

**Idea:** store each layer's K and V for every processed token. For a new token, compute only *its* Q, K, V, append its K and V to the cache, and attend against the whole cache.

```
Without cache, step n:  Q, K, V for all n tokens     → (n, d) work per projection
With cache, step n:     Q, K, V for 1 new token      → (1, d) work per projection
                        attention: q_new (1, d) · K_cacheᵀ (d, n) → (1, n) scores
```

```mermaid
flowchart LR
    subgraph Step_n["Decode step n (one new token)"]
      X["new token x (1, d)"] --> QKV["compute q, k, v<br/>(1, d) each"]
      QKV -->|append k, v| C["KV cache<br/>K: (n, d), V: (n, d)"]
      QKV -->|q| ATT["softmax(q Kᵀ/√d) V<br/>(1, n) → (1, d)"]
      C --> ATT
      ATT --> REST["→ W_O → FFN → next layer…"]
    end
```

Shapes (per layer, per sequence, with heads):

```
K_cache, V_cache:  (B, H_kv, T_so_far, d_head)
new q:             (B, H, 1, d_head)
scores:            (B, H, 1, T_so_far)
```

**Why only K and V, not Q?** A query is only used once, by its own token, at the moment it's processed. Keys and values are read by **every future token**.

### 12.3 Prefill vs decode

Generation therefore has two very different phases:

| | **Prefill** (prompt processing) | **Decode** (token generation) |
|---|---|---|
| Input | All prompt tokens at once | 1 new token per step |
| Work | Big matmuls `(T, d) @ (d, d)`, fully parallel | Skinny matmuls `(1, d) @ (d, d)` |
| Produces | The KV cache for the prompt + the first output token | One token per step + cache grows by 1 |
| Bottleneck | **Compute** (GPU arithmetic units) | **Memory bandwidth** (reading the weights) |
| User-facing metric | **TTFT** (time to first token) | **TPOT / ITL** (time per output token) |

#### Why decode is memory-bound

To generate **one** token, the GPU must read **every weight** from memory (14 GB for a 7B model in fp16) and do only ~2 FLOPs per weight. GPUs can do far more arithmetic per second than they can move bytes, so the arithmetic units mostly sit idle waiting for data.

**Upper-bound speed estimate** for single-sequence decoding:

$$\text{tokens/sec} \lesssim \frac{\text{memory bandwidth (bytes/s)}}{\text{model size (bytes)}}$$

| Hardware | Bandwidth | 7B fp16 (14 GB) | 7B 4-bit (~4 GB) |
|---|---|---|---|
| Laptop, Apple M-series base chip | ~100–120 GB/s | ~8 tok/s | ~25–30 tok/s |
| RTX 4090 | ~1,000 GB/s | ~70 tok/s | ~250 tok/s |
| H100 SXM | ~3,350 GB/s | ~240 tok/s | ~800 tok/s |

(These are ceilings; real numbers come in lower.) This one formula explains why **quantization speeds up local inference**: fewer bytes to read per token.

### 12.4 Memory requirements (VRAM)

$$\text{Memory} \approx \underbrace{N \times \text{bytes per param}}_{\text{weights}} + \underbrace{\text{KV cache}}_{\text{grows with context × batch}} + \text{activations/overhead}$$

**Weights:**

| Precision | Bytes/param | 7B model | 70B model |
|---|---|---|---|
| fp32 | 4 | 28 GB | 280 GB |
| fp16 / bf16 | 2 | 14 GB | 140 GB |
| int8 | 1 | 7 GB | 70 GB |
| int4 | 0.5 (+ scales ≈ 0.56) | ~3.9 GB | ~39 GB |

**KV cache size:**

$$\text{KV bytes} = 2 \times L \times H_{kv} \times d_{head} \times T \times B \times \text{bytes}$$

(The 2 is for K and V.)

**Llama-2-7B** (L = 32, H_kv = 32, d_head = 128, fp16):
```
per token = 2 × 32 × 32 × 128 × 2 bytes = 524,288 bytes = 0.5 MiB
4,096-token context = 2 GiB per sequence
batch of 16 at full context = 32 GiB   ← bigger than the weights!
```

**Llama-3-8B** (GQA: H_kv = 8):
```
per token = 2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KiB   (4× smaller, thanks to GQA)
```

This is why GQA/MQA (Chapter 6) exist, and why long contexts are expensive to serve.

### 12.5 Batching

Since decode is bandwidth-bound, serving **many users at once** is almost free per user: read the weights once and apply them to 32 tokens from 32 different conversations. The matmul goes from `(1, d) @ (d, d)` to `(32, d) @ (d, d)`, the same memory traffic for the weights with 32× the useful work.

- **Static batching:** wait for N requests, run them together, and wait until *all* finish. Short requests sit idle waiting for long ones.
- **Continuous (in-flight) batching:** after each decode step, finished sequences leave the batch and new ones join. This is standard in vLLM, TGI, TensorRT-LLM, and SGLang.
- **PagedAttention (vLLM):** stores the KV cache in fixed-size blocks, like OS virtual-memory pages, so memory isn't wasted on reserved-but-unused context. It also enables sharing a common prompt prefix between requests.

**The latency vs throughput trade-off:**
- **Latency:** how fast *one* user gets tokens (TTFT, tokens/s per user)
- **Throughput:** total tokens/s across *all* users
- Bigger batches raise throughput but eventually slow down each individual user.

### 12.6 Quantization in depth

**Idea:** store weights with fewer bits by mapping floats onto a small integer grid plus a scale factor.

**Symmetric absmax int8 quantization:**

$$s = \frac{\max|w|}{127}, \qquad q = \text{round}(w / s), \qquad \hat w = q \cdot s$$

**Worked example:** `w = [0.5, −1.2, 0.3, 2.0]`

```
s = 2.0 / 127 = 0.015748
q = round([31.75, −76.2, 19.05, 127.0]) = [32, −76, 19, 127]      ← stored as int8 (1 byte each)
ŵ = q × s = [0.5039, −1.1969, 0.2992, 2.0000]                    ← dequantized
error ≈ [0.004, 0.003, 0.001, 0.000]
```

**int4** (range −7…7, s = 2.0/7 = 0.2857):
```
q = [2, −4, 1, 7]  →  ŵ = [0.571, −1.143, 0.286, 2.000]           ← errors ~0.06–0.07, much coarser
```

**Why it works anyway:**
- **Group-wise scales.** Each block of, say, 32–128 weights gets its own scale, so one large outlier doesn't ruin the precision of everything else.
- **Smart methods.** **GPTQ** chooses rounding to minimize each layer's *output* error on calibration data; **AWQ** protects the weights that matter most to activations.
- Large models are **redundant**, and small per-weight errors partly cancel out.

**Common formats:** GGUF (llama.cpp/Ollama: Q4_K_M, Q8_0, …), GPTQ, AWQ, bitsandbytes (NF4), FP8 on new GPUs.

**Rule of thumb:** 8-bit is nearly lossless. 4-bit loses a little quality (more on small models and hard reasoning). A larger model at 4-bit usually beats a smaller model at 16-bit for the same memory.

⚠️ Quantizing the **KV cache** (e.g. to fp8) is a separate option that shrinks memory for long contexts.

```python
import numpy as np

def quantize_int8_groupwise(w, group=4):
    w = w.reshape(-1, group)
    scale = np.abs(w).max(axis=1, keepdims=True) / 127.0   # one scale per group
    q = np.round(w / scale).astype(np.int8)
    return q, scale

def dequantize(q, scale):
    return (q.astype(np.float32) * scale).reshape(-1)

w = np.array([0.5, -1.2, 0.3, 2.0, 0.01, -0.02, 0.015, 0.005], dtype=np.float32)
q, s = quantize_int8_groupwise(w)
print(q)                                   # the 2nd group gets its own small scale
print(np.abs(dequantize(q, s) - w).max())  # small reconstruction error
```

### 12.7 GPU vs CPU execution

| | GPU | CPU |
|---|---|---|
| Cores | Thousands of simple cores built for matmul (Tensor Cores) | A few to dozens of complex cores |
| Memory bandwidth | 1–3+ TB/s (HBM/GDDR) | 50–100 GB/s (DDR5); Apple unified memory 100–800 GB/s |
| Best for | Prefill, batching, training | Small quantized models, single user |

**Apple Silicon** is a special case: CPU and GPU share one fast **unified memory** pool, so a laptop with 16–32 GB can run 7–13B models at 4-bit via llama.cpp, Ollama, or MLX.

**Offloading:** when a model doesn't fit in VRAM, some layers can run on the CPU (llama.cpp `--n-gpu-layers`). It works, but the slow layers dominate the speed.

### 12.8 Other speed-ups

- **Speculative decoding:** a small "draft" model quickly proposes k tokens; the big model verifies all k **in one parallel forward pass** (like a mini prefill) and keeps the longest correct prefix. The output distribution is mathematically unchanged, and you often get 2–3× faster decoding.
- **Prefix (prompt) caching:** reuse the KV cache of a shared system prompt or document across requests.
- **Tensor / pipeline parallelism:** split one model across several GPUs (each holds part of every matrix, or a subset of the layers).
- **Kernel fusion / FlashAttention:** fewer memory round-trips (Chapter 13).

### 12.9 Code: a KV cache in NumPy

```python
import numpy as np

def softmax(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)

class CachedAttention:
    """Single-head causal attention with a KV cache."""
    def __init__(self, d, rng):
        self.Wq, self.Wk, self.Wv = (rng.standard_normal((d, d)) * 0.3 for _ in range(3))
        self.K = np.zeros((0, d)); self.V = np.zeros((0, d))

    def prefill(self, X):                         # X: (T, d), the whole prompt
        T, d = X.shape
        Q, K, V = X @ self.Wq, X @ self.Wk, X @ self.Wv
        self.K, self.V = K, V                     # fill the cache
        S = Q @ K.T / np.sqrt(d)
        S = np.where(np.triu(np.ones((T, T), bool), 1), -1e9, S)
        return softmax(S) @ V                     # (T, d)

    def decode(self, x):                          # x: (1, d), ONE new token
        q, k, v = x @ self.Wq, x @ self.Wk, x @ self.Wv
        self.K = np.vstack([self.K, k]); self.V = np.vstack([self.V, v])   # append
        s = q @ self.K.T / np.sqrt(x.shape[1])    # (1, T+1): no mask needed, all are past
        return softmax(s) @ self.V                # (1, d)

rng = np.random.default_rng(0)
d, X = 8, np.random.default_rng(1).standard_normal((6, 8))
# Full recomputation over 6 tokens…
full = CachedAttention(d, np.random.default_rng(0)).prefill(X)
# …equals prefill on 5 tokens + one cached decode step
att = CachedAttention(d, np.random.default_rng(0))
att.prefill(X[:5])
last = att.decode(X[5:6])
print(np.allclose(full[5], last[0]))   # True: same result, far less work
```

✏️ **Exercises**

1. A 13B model in 4-bit (≈0.56 bytes/param). Roughly how much memory do the weights need?
2. Llama-2-13B: L = 40, H = 40, d_head = 128 (no GQA). KV cache per token in fp16?
3. Why does batching help decode throughput much more than it helps prefill?

<details><summary>Answers</summary>

1. 13e9 × 0.56 ≈ **7.3 GB**
2. 2 × 40 × 40 × 128 × 2 = **819,200 bytes ≈ 0.78 MiB**
3. Prefill already has many tokens per weight read (compute-bound). Decode has only one, so the GPU sits idle on memory; batching adds tokens per weight read for nearly free.
</details>

---

## Chapter 13 — Advanced Internals and Limitations

### 13.1 Mixture of Experts (MoE)

**Problem:** bigger models know more, but every parameter costs compute on every token.

**Idea:** replace each FFN with **E separate FFNs ("experts")** plus a small **router**. Each token is sent to only the **top-k** experts (usually k = 1–2 of 8–256).

$$\mathbf{g} = \text{softmax}(\text{TopK}(\mathbf{x}W_r)) \qquad \text{MoE}(\mathbf{x}) = \sum_{i \in \text{TopK}} g_i\,\text{FFN}_i(\mathbf{x})$$

- `W_r`: router weights `(d_model, E)`; `x W_r` gives one score per expert
- TopK keeps the k highest scores; softmax over them gives the mixing weights

**Worked example** (4 experts, top-2): router logits `[2.0, 0.5, 1.5, −1.0]`

```
Top-2: expert 0 (2.0) and expert 2 (1.5)
softmax([2.0, 1.5]) = [e²/(e²+e^1.5), e^1.5/(e²+e^1.5)] = [7.389/11.871, 4.482/11.871] = [0.622, 0.378]
output = 0.622 · FFN₀(x) + 0.378 · FFN₂(x)        ← experts 1 and 3 are never computed
```

```mermaid
flowchart LR
    X["token x"] --> R["Router<br/>softmax(top-k(x W_r))"]
    R -- "0.622" --> E0["Expert 0 (FFN)"]
    R -- "0.378" --> E2["Expert 2 (FFN)"]
    R -. skipped .-> E1["Expert 1"]
    R -. skipped .-> E3["Expert 3"]
    E0 --> S(("Σ weighted"))
    E2 --> S
    S --> Y["output"]
```

**Mixtral 8x7B:** 8 experts, top-2 → **46.7B total parameters, but only ~12.9B active per token.** You get the knowledge capacity of a large model at the per-token compute of a much smaller one.

**The catch:** *all* experts must be in memory (you pay VRAM for 46.7B), and training needs a **load-balancing loss** so the router doesn't send everything to a few favorite experts.

⚠️ "Experts" don't specialize in human-readable topics like "math" or "French." Studies find that routing tends to follow lower-level patterns such as token types and syntax.

### 13.2 Sparse and efficient attention

Full attention is `O(T²)`. Ways to reduce it:

| Method | Idea | Used by |
|---|---|---|
| **Sliding window** | Each token attends only to the last W tokens (e.g. 4,096). Information still travels further through stacked layers: L layers × W reach | Mistral 7B, Gemma 2 (alternating layers) |
| **Global + local** | A few tokens attend everywhere; the rest are local | Longformer, BigBird |
| **Strided / block-sparse** | Fixed sparse patterns | Sparse Transformer (OpenAI 2019) |
| **Linear attention / state-space models** | Replace softmax attention with a recurrent state: O(T) | Mamba, RWKV, hybrids |

The trade-off: sparse patterns can miss long-range dependencies that full attention would catch.

### 13.3 FlashAttention

**Insight:** on GPUs, attention is slow mostly because of **memory traffic**, not arithmetic. Naive attention writes the full `T × T` score matrix to slow GPU memory (HBM), reads it back for softmax, writes the result, and reads it again for `@ V`.

**FlashAttention (Dao et al., 2022)** computes *exactly the same result* by:

1. **Tiling:** loading blocks of Q, K, V into the small, very fast on-chip memory (SRAM)
2. Computing that block's scores, softmax contribution, and `@ V` in place
3. **Never materializing the full T × T matrix** in HBM

The trick that makes this possible is the **online softmax**: you can compute softmax in chunks by keeping a running maximum `m` and running sum `ℓ`, and rescaling when a new maximum appears.

**Worked example:** the scores for one query arrive in two chunks: `[1, 3]` then `[2, 5]`.

```
Chunk 1: m = 3,  ℓ = e^(1−3) + e^(3−3) = 0.1353 + 1 = 1.1353
Chunk 2: new max m' = 5
         rescale old sum: ℓ = 1.1353 × e^(3−5) = 1.1353 × 0.1353 = 0.1536
         add new terms:   ℓ = 0.1536 + e^(2−5) + e^(5−5) = 0.1536 + 0.0498 + 1 = 1.2034

Direct over [1, 3, 2, 5] with max 5: e^−4 + e^−2 + e^−3 + e^0 = 0.0183 + 0.1353 + 0.0498 + 1 = 1.2034 ✓
```

(The running output vector gets rescaled the same way.)

**Result:** 2–4× faster attention, memory **O(T)** instead of O(T²), and **exact** output (not an approximation). It's the default in PyTorch's `scaled_dot_product_attention` on supported GPUs.

### 13.4 RoPE scaling and context extension

A model trained with RoPE at 4k context sees rotation angles at 32k that it has never encountered, and quality collapses. Fixes:

- **Position Interpolation (PI):** squeeze positions, `pos' = pos × (L_train / L_new)`, so 32k positions map into the trained 0…4k range. Simple, but it blurs nearby positions; it needs a little fine-tuning.
- **NTK-aware scaling:** instead of squeezing positions, increase RoPE's `base` (e.g. 10,000 → 500,000). High-frequency pairs (local detail) stay almost unchanged; low-frequency pairs stretch.
- **YaRN:** treats different frequency bands differently and adjusts attention temperature. It works well with brief fine-tuning.

Llama 3 uses base 500,000 from the start; long-context models also train on progressively longer sequences.

### 13.5 Hallucinations: why models make things up

A **hallucination** is fluent, confident text that's false. It's not a bug in one component; it follows from what the model *is*:

1. **The objective rewards plausibility, not truth.** Pretraining makes "text that looks like the training data" likely. A made-up citation in the right format *looks* plausible.
2. **The model must always output a distribution.** There's no built-in "I don't know" token unless training teaches that behavior.
3. **Knowledge is compressed and lossy.** Trillions of tokens squeezed into billions of weights: rare facts (an obscure person's birthday) are stored weakly and get "reconstructed" from patterns.
4. **Sampling adds randomness.** A 5%-probability wrong token can be sampled, and then every following token is conditioned on that error (**exposure bias / error compounding**).
5. **Fine-tuning on facts the model doesn't know** can teach it to answer confidently anyway.

**Mitigations:** retrieval (RAG) and tools to ground answers in sources; training the model to abstain; lower temperature for factual tasks; asking for citations and verifying them; self-consistency checks across multiple samples.

### 13.6 Limitations of transformers

| Limitation | Cause |
|---|---|
| **Fixed context window** | Positional training range, O(T²) attention, KV memory |
| **"Lost in the middle"** | Models use information at the start and end of long contexts better than the middle |
| **Fixed compute per token** | Every token gets the same L layers. Hard problems need *more* steps, which is why "thinking" in visible chains of thought helps: it buys extra forward passes |
| **Tokenization artifacts** | Letter counting, spelling, arithmetic on digits (Chapter 1) |
| **Knowledge cutoff** | Weights are frozen at training time |
| **No persistent memory** | Nothing survives between conversations unless it's put back into the context |
| **Reversal curse** | Training on "A is B" doesn't reliably teach "B is A" |
| **Sensitivity to phrasing** | Small prompt changes can change outputs |
| **Hard to interpret** | Knowledge is spread across billions of weights and is hard to inspect (an active field: mechanistic interpretability) |

⚠️ **Misconception: "LLMs just do autocomplete, so they can't reason."** The *interface* is next-token prediction, but predicting text well across all of human writing requires internal computation that we'd call reasoning in many cases. It's also true that this reasoning is uneven, can fail in surprising ways, and is shaped by the training data. Both statements hold.

---
## Chapter 14 — Capstone: A Complete Mini-GPT in NumPy

This chapter puts every piece together in about 120 lines of plain NumPy. No frameworks: every operation in this book appears explicitly.

### 14.1 Part A: the full forward pass and generation loop

The weights are random, so the output will be gibberish. The point is to see **every operation and shape** in one runnable file. (Real weights would make the same code produce real text.)

```python
"""mini_gpt.py: a complete decoder-only transformer forward pass + sampling in NumPy."""
import numpy as np

# ---------------- config ----------------
VOCAB = ["<eos>", "The", " cat", " sat", " on", " the", " mat", " dog", " ran", "."]
V, D, H, D_FF, L, T_MAX = len(VOCAB), 16, 4, 64, 2, 32
D_HEAD = D // H
rng = np.random.default_rng(0)

def init(*shape): return rng.standard_normal(shape) * 0.2

# ---------------- parameters ----------------
params = {
    "E": init(V, D),                                     # token embeddings (V, D)
    "blocks": [dict(
        g1=np.ones(D), g2=np.ones(D),                    # RMSNorm scales
        Wq=init(D, D), Wk=init(D, D), Wv=init(D, D), Wo=init(D, D),
        Wgate=init(D, D_FF), Wup=init(D, D_FF), Wdown=init(D_FF, D),
    ) for _ in range(L)],
    "g_final": np.ones(D),
    "W_U": init(D, V),                                   # LM head (D, V)
}

# ---------------- building blocks ----------------
def rms_norm(x, g, eps=1e-6):
    return g * x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps)

def softmax(z, axis=-1):
    z = z - z.max(axis, keepdims=True); e = np.exp(z); return e / e.sum(axis, keepdims=True)

def silu(z): return z / (1 + np.exp(-z))

def rope(x, base=10000.0):                     # x: (H, T, D_HEAD)
    T, d = x.shape[-2:]
    theta = base ** (-np.arange(0, d, 2) / d)  # (d/2,)
    ang = np.arange(T)[:, None] * theta        # (T, d/2)
    cos, sin = np.cos(ang), np.sin(ang)
    out = np.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * cos - x[..., 1::2] * sin
    out[..., 1::2] = x[..., 0::2] * sin + x[..., 1::2] * cos
    return out

def attention(x, p):                           # x: (T, D)
    T = x.shape[0]
    split = lambda M: M.reshape(T, H, D_HEAD).transpose(1, 0, 2)    # (H, T, D_HEAD)
    q, k, v = split(x @ p["Wq"]), split(x @ p["Wk"]), split(x @ p["Wv"])
    q, k = rope(q), rope(k)
    s = q @ k.transpose(0, 2, 1) / np.sqrt(D_HEAD)                   # (H, T, T)
    s = np.where(np.triu(np.ones((T, T), bool), 1), -1e9, s)         # causal mask
    a = softmax(s)                                                   # (H, T, T)
    out = (a @ v).transpose(1, 0, 2).reshape(T, D)                   # concat heads (T, D)
    return out @ p["Wo"]

def ffn(x, p):                                 # SwiGLU
    return (silu(x @ p["Wgate"]) * (x @ p["Wup"])) @ p["Wdown"]

def forward(ids):
    x = params["E"][ids]                                   # 1. embedding lookup (T, D)
    for p in params["blocks"]:                             # 2. transformer blocks
        x = x + attention(rms_norm(x, p["g1"]), p)         #    residual + attention
        x = x + ffn(rms_norm(x, p["g2"]), p)               #    residual + FFN
    x = rms_norm(x, params["g_final"])                     # 3. final norm
    return x @ params["W_U"]                               # 4. logits (T, V)

def sample(logits, temperature=1.0, top_p=0.9):
    if temperature == 0: return int(np.argmax(logits))
    p = softmax(logits / temperature)
    order = np.argsort(-p); cum = np.cumsum(p[order])
    keep = order[: np.searchsorted(cum, top_p) + 1]
    q = np.zeros_like(p); q[keep] = p[keep]; q /= q.sum()
    return int(rng.choice(V, p=q))

def generate(prompt_ids, max_new=8, **kw):
    ids = list(prompt_ids)
    for _ in range(max_new):
        logits = forward(np.array(ids))         # (T, V)
        nxt = sample(logits[-1], **kw)          # only the last position matters
        if nxt == 0: break                      # <eos>
        ids.append(nxt)
    return ids

prompt = [1, 2, 3, 4, 5]                        # "The cat sat on the"
logits = forward(np.array(prompt))
print("logits shape:", logits.shape)            # (5, 10)
print("P(next):", {w: round(float(p), 3) for w, p in zip(VOCAB, softmax(logits[-1]))})
out = generate(prompt, temperature=0.8)
print("".join(VOCAB[i] for i in out))
```

### 14.2 Part B: watching a model learn (training loop from scratch)

A full transformer backward pass is long to write by hand, so here we train the simplest possible language model, a **bigram model** (an embedding table plus an LM head), using exactly the training math of Chapter 10: softmax, cross-entropy, the `p − y` gradient, backpropagation, and gradient descent. The loss falls, and the model learns to complete our sentence.

```python
"""train_bigram.py: next-token prediction trained with hand-written backprop."""
import numpy as np

VOCAB = ["<eos>", "The", " cat", " sat", " on", " the", " mat", "."]
text = [1, 2, 3, 4, 5, 6, 7, 0]                 # "The cat sat on the mat." <eos>
inputs, targets = np.array(text[:-1]), np.array(text[1:])   # shift by one!
V, D, lr = len(VOCAB), 8, 0.5
rng = np.random.default_rng(0)
E   = rng.standard_normal((V, D)) * 0.1         # embedding (V, D)
W_U = rng.standard_normal((D, V)) * 0.1         # LM head   (D, V)

def softmax(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)

for step in range(301):
    # ---------- forward ----------
    h = E[inputs]                               # (T, D)  embedding lookup
    logits = h @ W_U                            # (T, V)
    p = softmax(logits)                         # (T, V)
    T = len(inputs)
    loss = -np.log(p[np.arange(T), targets]).mean()          # cross-entropy

    # ---------- backward (chain rule) ----------
    dlogits = p.copy()
    dlogits[np.arange(T), targets] -= 1         # p − one_hot(y)
    dlogits /= T                                # because loss is a mean
    dW_U = h.T @ dlogits                        # (D, V)  ∂L/∂W_U
    dh = dlogits @ W_U.T                        # (T, D)  ∂L/∂h
    dE = np.zeros_like(E)
    np.add.at(dE, inputs, dh)                   # gradient only reaches used rows

    # ---------- update (gradient descent) ----------
    W_U -= lr * dW_U
    E   -= lr * dE
    if step % 50 == 0:
        print(f"step {step:3d}  loss {loss:.4f}")

# greedy generation from "The"
ids = [1]
while ids[-1] != 0 and len(ids) < 10:
    ids.append(int(np.argmax(E[ids[-1]] @ W_U)))
print("".join(VOCAB[i] for i in ids[:-1]))      # The cat sat on the mat.
```

What to notice:

- **Inputs and targets are the same text shifted by one** (Chapter 11).
- `dlogits = p − one_hot` is the softmax-cross-entropy gradient from Chapter 10.
- `np.add.at(dE, inputs, dh)` shows that **only used embedding rows get gradient** (Chapter 3).
- A bigram model only sees one previous token. It can't tell " the" in "sat on **the**" from any other " the", so on richer text it fails. **Attention is exactly the fix**: it lets each position look at the whole history.

### 14.3 Where to take it next

1. Add a single attention layer to Part B and derive its backward pass (or switch to PyTorch and let autograd do it).
2. Train the `TinyLlama` class from Chapter 7 on a small text file (e.g. a public-domain book) with the AdamW loop from Chapter 10. Character-level tokens are fine to start.
3. Compare greedy, temperature 0.7, and top-p 0.9 samples from your trained model.
4. Add a KV cache (Chapter 12) and measure the speed-up as the generated length grows.

---

## Appendix A — Misconceptions Cheat Sheet

| Misconception | Reality | Chapter |
|---|---|---|
| Token IDs carry meaning | They're arbitrary indices into the embedding table | 1, 3 |
| The model sees words or letters | It sees subword token IDs, which is why spelling and counting are hard | 1 |
| Chat messages are separate inputs | Everything is flattened into one token sequence with special markers | 1 |
| An embedding is a word's fixed meaning | Input embeddings are context-free; meaning in context builds up through the layers | 3 |
| Attention weights explain reasoning | They show routing in one head; meaning depends on V, W_O, and many other heads | 5 |
| More heads = more parameters | Heads partition the same d_model × d_model matrices | 6 |
| The model plans the full answer, then types it | Each forward pass yields one next-token distribution | 7 |
| The model "chooses" a word | It outputs a distribution; a separate sampler chooses | 8, 9 |
| High probability means true | It means "likely text," not "correct fact" | 8, 13 |
| Temperature 0 means more accurate | It means (nearly) deterministic; no knowledge is added | 9 |
| The model learns from my chats | Inference never changes the weights | 10 |
| Fine-tuning is the best way to add facts | It mostly shapes behavior; retrieval is usually better for facts | 11 |
| Bigger GPU compute = faster chat | Single-user decode is limited by memory bandwidth | 12 |
| 4-bit models are "broken" | Good 4-bit quantization loses little; a bigger 4-bit model often beats a smaller 16-bit one | 12 |
| MoE experts are topic specialists | Routing mostly follows low-level token patterns | 13 |
| FlashAttention is an approximation | It's exact; it only reorganizes memory access | 13 |

### Frequently confused pairs

| Pair | Difference |
|---|---|
| **Token vs token ID** | The text piece (`" cat"`) vs its integer index (3797) |
| **Logit vs probability** | Raw unbounded score vs softmax-normalized value in [0, 1] summing to 1 |
| **Parameter vs activation** | Learned weight (fixed at inference) vs intermediate value computed for the current input |
| **Hidden state vs embedding** | Contextual vector after some layers vs the raw lookup-table row |
| **d_model vs d_head vs d_ff** | Residual width vs per-head width (d_model / H) vs FFN inner width |
| **Context window vs max output tokens** | Total input + output limit vs a cap on how much to generate |
| **Prefill vs decode** | Processing the prompt in parallel (compute-bound) vs generating one token at a time (bandwidth-bound) |
| **Loss vs gradient** | One number measuring error vs a vector (the size of all parameters) saying how to reduce it |
| **Epoch vs step** | One pass over the dataset vs one optimizer update (LLM pretraining often runs ~1 epoch) |
| **Encoder vs decoder** | Bidirectional understanding vs causal generation |
| **Dot product vs cosine similarity** | Raw alignment × lengths vs alignment only (length-normalized) |
| **LayerNorm vs RMSNorm** | Subtract mean and divide by std (+β) vs divide by RMS only |
| **RLHF vs DPO** | Reward model + RL loop vs a direct classification-style loss on preference pairs |

---

## Appendix B — Glossary

| Term | Definition |
|---|---|
| **Activation** | (1) An intermediate value computed during the forward pass; (2) short for activation function |
| **Activation function** | A non-linear element-wise function (ReLU, GELU, SiLU) that lets networks model non-linear relationships |
| **Adam / AdamW** | Optimizers that adapt each parameter's step using running averages of gradients and squared gradients; AdamW adds decoupled weight decay |
| **Attention** | A mechanism where each token computes a weighted average of other tokens' value vectors, weighted by query–key similarity |
| **Autoregressive** | Generating one token at a time, each conditioned on all previous tokens |
| **Backpropagation** | Computing gradients for all parameters by applying the chain rule backwards from the loss |
| **Base model** | A model after pretraining only; it continues text rather than following instructions |
| **Batch** | A group of sequences processed together |
| **Beam search** | Decoding that keeps the top-B partial sequences at each step |
| **Bias (parameter)** | A learned additive offset in a layer |
| **BPE** | Byte-Pair Encoding: a tokenizer built by repeatedly merging the most frequent adjacent pair |
| **Causal mask** | Sets attention scores for future positions to −∞ so tokens can't see ahead |
| **Chain rule** | Derivatives of composed functions multiply: d(f∘g)/dx = f′(g(x))·g′(x) |
| **Context window** | The maximum number of tokens the model can process at once |
| **Continuous batching** | Adding and removing sequences from a running batch after each decode step |
| **Cosine similarity** | The dot product divided by both vectors' lengths, ranging from −1 to 1 |
| **Cross-entropy** | The loss −log p(correct token) |
| **Decode (phase)** | Generating output tokens one at a time using the KV cache |
| **Decoder-only** | A transformer with only causal self-attention blocks (GPT, Llama) |
| **Dimension** | (1) The length of a vector; (2) an axis of a tensor |
| **Dot product** | The sum of element-wise products of two vectors, a measure of alignment |
| **DPO** | Direct Preference Optimization: preference tuning without a reward model or RL |
| **Embedding** | A learned vector representing a token; also the lookup table that holds them |
| **Epoch** | One full pass over the training data |
| **FFN / MLP** | The feed-forward sub-layer: expand, apply a non-linearity, project back |
| **Fine-tuning** | Further training of a pretrained model on specific data |
| **FlashAttention** | An exact, IO-aware attention algorithm that avoids materializing the T×T matrix |
| **FLOP** | One floating-point operation (multiply or add) |
| **GELU** | Gaussian Error Linear Unit: x·Φ(x), a smooth ReLU-like activation |
| **GQA / MQA** | Grouped-/Multi-Query Attention: query heads share fewer K/V heads, shrinking the KV cache |
| **Gradient** | The vector of partial derivatives of the loss with respect to every parameter |
| **Gradient descent** | Updating parameters by θ ← θ − η·∇L |
| **Greedy decoding** | Always choosing the highest-probability token |
| **Hallucination** | Fluent but false or unsupported output |
| **Head** | One independent attention computation inside multi-head attention |
| **Hidden state** | The vector for a token at some layer (the residual stream) |
| **Inference** | Using a trained model to make predictions (no weight updates) |
| **Instruction tuning** | SFT on diverse instruction→response data |
| **KL divergence** | A measure of how one probability distribution differs from another |
| **KV cache** | Stored keys and values of past tokens, reused during decoding |
| **LayerNorm** | Normalizes each token vector to mean 0 and variance 1, then applies a learned scale and shift |
| **Learning rate (η)** | The size of each gradient-descent step |
| **Logits** | Raw, unnormalized scores over the vocabulary before softmax |
| **LM head / unembedding** | The final matrix mapping hidden states (d_model) to logits (V) |
| **Loss function** | A function that scores how wrong predictions are; training minimizes it |
| **Matrix multiplication** | Combining (m,k) and (k,n) matrices into (m,n); each entry is a row·column dot product |
| **MoE** | Mixture of Experts: a router sends each token to a few of many FFN experts |
| **Multi-head attention** | Several attention heads in parallel, concatenated and projected by W_O |
| **Nucleus sampling (top-p)** | Sampling from the smallest set of tokens whose cumulative probability ≥ p |
| **One-hot vector** | A vector of zeros with a single 1, identifying a category |
| **Optimizer** | The algorithm that turns gradients into parameter updates |
| **Parameter / weight** | A learned number in the model |
| **Perplexity** | exp(average cross-entropy): the effective number of choices the model is unsure between |
| **Positional encoding** | Information about token order injected into the model |
| **Prefill** | Processing the whole prompt in one parallel pass to build the KV cache |
| **Pretraining** | Large-scale next-token-prediction training on raw text |
| **Quantization** | Storing weights (or activations, or the KV cache) in fewer bits |
| **Q, K, V** | Query, Key, Value: three projections of each token used in attention |
| **Residual connection** | Adding a sub-layer's input to its output: y = x + F(x) |
| **Residual stream** | The running d_model-wide vector per token that all layers read and write |
| **Reward model** | A model trained to score responses by human preference |
| **RLHF** | Reinforcement Learning from Human Feedback |
| **RMSNorm** | Normalization dividing by the root-mean-square (no mean subtraction) |
| **RoPE** | Rotary Position Embedding: rotates Q and K by position-dependent angles to encode relative position |
| **Sampling** | Randomly choosing the next token according to the (modified) probability distribution |
| **Scaled dot-product attention** | softmax(QKᵀ/√d_k + M)V |
| **SFT** | Supervised Fine-Tuning on curated input→output examples |
| **Softmax** | Converts scores to probabilities: e^{z_i} / Σ e^{z_j} |
| **Special tokens** | Reserved tokens for structure (BOS, EOS, PAD, chat roles) |
| **Speculative decoding** | A draft model proposes tokens; the large model verifies them in parallel |
| **SwiGLU** | A gated FFN: (SiLU(xW_gate) ⊙ xW_up)W_down |
| **Temperature** | Divides logits before softmax: lower is sharper, higher is flatter |
| **Tensor** | A multi-dimensional array |
| **Throughput** | Total tokens processed per second across all requests |
| **Token** | A unit of text in the model's vocabulary |
| **Tokenizer** | Converts text to token IDs and back |
| **Top-k sampling** | Sampling only from the k most likely tokens |
| **Transpose** | Swapping a matrix's rows and columns |
| **TTFT / TPOT** | Time To First Token / Time Per Output Token |
| **Vector** | An ordered list of numbers; a point or direction in space |
| **Vocabulary** | The full set of tokens a tokenizer and model know |
| **Weight decay** | Shrinking weights toward zero each step as regularization |
| **Weight tying** | Using the same matrix for input embeddings and the LM head |

---

## Appendix C — Where to Go Next

**Build it yourself (highest return on time):**
- Andrej Karpathy's *"Neural Networks: Zero to Hero"* video series, especially "Let's build GPT: from scratch, in code, spelled out" and the **nanoGPT** repository
- Karpathy's *"Let's build the GPT Tokenizer"* video and **minbpe** repository

**Visual intuition:**
- 3Blue1Brown, *Neural Networks* series (chapters on backpropagation, transformers, and attention)
- Jay Alammar, *The Illustrated Transformer* and *The Illustrated GPT-2*

**Primary papers (read in this order):**
1. Vaswani et al., 2017: *Attention Is All You Need* (the transformer)
2. Radford et al., 2019: *Language Models are Unsupervised Multitask Learners* (GPT-2)
3. Su et al., 2021: *RoFormer* (RoPE)
4. Hoffmann et al., 2022: *Training Compute-Optimal Large Language Models* (Chinchilla)
5. Ouyang et al., 2022: *Training language models to follow instructions with human feedback* (InstructGPT / RLHF)
6. Dao et al., 2022: *FlashAttention*
7. Touvron et al., 2023: *Llama 2*
8. Rafailov et al., 2023: *Direct Preference Optimization*
9. Kwon et al., 2023: *PagedAttention / vLLM*
10. Jiang et al., 2024: *Mixtral of Experts*

**Interpretability (how models work inside):**
- Anthropic's *Transformer Circuits* thread (e.g. "A Mathematical Framework for Transformer Circuits," "In-context Learning and Induction Heads")

**Hands-on tools:**
- Hugging Face `transformers` (load real models and print every tensor shape)
- `tiktoken` / Hugging Face `tokenizers` (explore tokenization)
- Ollama / llama.cpp / MLX (run quantized models locally and watch tokens/s versus model size)

---

*End of guide. Trace "The cat sat on the mat" through every chapter one more time; if you can explain each shape change and each number along the way, you understand how an LLM works.*
