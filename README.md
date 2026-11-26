# SHEAR

**English** · [Čeština](README.cs.md)

**SHEAR makes a large language model smaller by removing the parts of its experts that it needs least.**

It removes **25 % of the expert parameters** of Qwen3.5-35B-A3B (32.2 → 24.2 billion) in **under 10 minutes** on one H200 GPU. Every expert stays, only narrower.

## 1. What is a Mixture of Experts?

A language model is a program that receives text and guesses what comes next. It contains billions of numbers called **parameters**. Nobody wrote them by hand. They come from **training**: the model guessed the next words in a huge amount of text, and after each mistake the parameters were adjusted a little.

The computation runs in consecutive steps called **layers**. The output of one layer is the input of the next, like a pipeline. Qwen3.5-35B-A3B has 40 of them.

A Mixture of Experts (MoE) model has many small computations in each layer instead of one big one. They are called **experts**, and each has its own parameters. Only some of them run for each word. The **router** chooses them, much like a load balancer chooses servers, except that it decides by the content of the request.

![The router scores every expert, the best ones and the shared expert produce the output](docs/images/01_moe.en.svg)

The model writes text token by token (a token is a word or a piece of one). In the picture it already has “There sits a **cat**” and is working out what comes next.

**“Cat” is the last token already in the text.** It is the one passing through the model now. The **new token** is the one not in the text yet, the “?” in the picture. The model guesses it only at the end.

In every layer, this happens to the token “cat”:

1. The **router** gives every expert a score.
2. Only the **experts with the best scores** run. Higher score, bigger say in the result.
3. The **shared expert** runs for every token.
4. Their outputs are **added together** and continue to the next layer.

After the last layer, the model guesses the new token, such as “and”, and appends it to the text. Now “and” is the last token and everything repeats.

The picture is simplified. Qwen3.5-35B-A3B picks the best **8 of 256** experts in each of its 40 layers, plus one shared expert.

**The problem:** only a few experts run at a time, but all of them have to be stored in memory.

## 2. How does the router choose the experts?

With one **matrix multiplication**:

![The router matrix multiplied by the token vector gives the score of every expert](docs/images/02_router.en.svg)

1. **The token is an array of 2048 numbers** (a vector). A computer cannot calculate with the word "cat", so the model has a table where every token has its own row of 2048 numbers. It is like a lookup by ID. Every layer then changes these numbers according to the preceding words, so "bank" by a river and "bank" with money end up with different numbers.
2. **The router is a matrix of 256 × 2048 parameters.** Each row belongs to one expert and has **2048 parameters**. The token's vector changes, but the parameters are the same for all tokens.
3. **Matrix × vector = 256 scores**, one for each expert. The better a row matches the vector, the higher the score.
4. **The 8 experts with the highest scores run** (3 in the picture).

**Why did expert 2 win?** Its row has the same colours as the vector of "cat", so it got the highest score. Expert 5 has most colours different, so its score is low.

**Where do the router's parameters come from?** They were learned when the original model was trained, like all the others. Whenever the model predicted the next token badly, the parameters of the router and the experts were adjusted a little. Over time, the rows came to match the tokens their expert can help with.

<details>
<summary>Will expert 2 also win for other tokens?</summary>

Not necessarily. Another token resembles other rows, so other experts win.

</details>

<details>
<summary>Is one expert for mathematics and another one for code?</summary>

Nobody assigns topics to them. Each expert finds its own specialisation during training, and it often has no simple name.

</details>

## 3. What do we remove?

Inside each expert, the input passes through **hidden channels** to the output. Every line in the picture is a parameter, a number the model has learned.

Removing a channel also removes **every parameter connected to it**:

![Two of eight hidden channels are removed together with their parameters](docs/images/03_channels.en.svg)

The parameters are stored in matrices. Removing a channel deletes its row and its column, so the matrices really get **smaller**. They are not just filled with zeros.

![Removing channels deletes rows and columns of the parameter matrices](docs/images/04_matrices.en.svg)

We remove channels only from the routed experts. The shared expert keeps its size.

<details>
<summary>What is a hidden channel?</summary>

One small detector inside an expert. It reacts to something in the token, and its output parameters say how that reaction changes the result.

</details>

<details>
<summary>Why 25 %?</summary>

It is the default, and you can change it. Removing more saves more memory but costs more quality.

</details>

<details>
<summary>Why not remove whole experts?</summary>

Every expert may be needed by some tokens. Narrowing lets us remove the replaceable parts of each one and keep the rest.

</details>

## 4. How do we decide which channels?

We let the model work and watch which channels it needs. We run **prompts and texts from 8 areas** through it, which we call the **calibration data**. It works like a profiler: run the program on typical inputs and measure what it really uses.

For each channel we ask: **how much would the output change if it disappeared and the remaining channels tried to replace it?**

- **Big change:** the channel is important, so we keep it.
- **Small change:** the others can replace it, so we remove it.

### What does that look like?

![Channel B duplicates channel A, channel C is unique](docs/images/05_importance.en.svg)

- **B reacts the same as A.** We remove B and strengthen A's output parameters to do the work of both.
- **C reacts differently.** Nothing can replace it, so it stays.

With B gone, A has no duplicate left and becomes important. That is why we **update the estimates after each removal**.

### Why prompts from several areas?

One area is not enough. A channel that looks useless for general text may be essential for code. Each area therefore has a **share** that says how much it counts.

![Prompts from eight areas decide which channels are removed](docs/images/06_calibration.en.svg)

<details>
<summary>Which datasets do we use?</summary>

| Area | Dataset | Share |
|---|---|---|
| General text | WikiText-2 | 40 % |
| Multilingual | Aya | 15 % |
| Knowledge | MMLU auxiliary training set | 15 % |
| Reasoning | GSM8K, MathQA | 6 % |
| Mathematics | MATH | 6 % |
| Code | MBPP | 6 % |
| Science | SciQ | 6 % |
| Dialogue | UltraChat 200k | 6 % |

Calibration uses only training data. Quality is measured on separate test data.

</details>

<details>
<summary>Do we really try removing every channel and run the model again?</summary>

No, that would take too long. We record how strongly the channels react and how often they react together. From this the effect of each removal can be calculated directly.

</details>

<details>
<summary>Why does general text count for 40 %?</summary>

The shares are a choice, not a law. General text is the broadest area. You can change them with <code>--domain-weights</code>.

</details>

<details>
<summary>Does the model learn the answers from these prompts?</summary>

Selection only uses them to measure the channels. Fine-tuning then teaches the layer to copy the original layer's output on them, not the correct answers.

</details>

## 5. Does every expert lose the same amount?

No. All channels in a layer compete with each other. **Experts that matter more stay wide, the others get narrower.**

![Experts keep different numbers of channels](docs/images/07_widths.en.svg)

In the real model every expert starts with 512 channels and keeps **at least 128**. The total removed from each layer is always the same: 25 %.

<details>
<summary>Why at least 128 channels?</summary>

So that experts our prompts rarely use still work. They may be needed for text we did not measure.

</details>

## 6. How do we repair the damage?

We process the model one layer at a time:

![Measure, remove, compensate and fine-tune every layer](docs/images/08_steps.en.svg)

1. **Measure** how much each channel is needed.
2. **Remove** the least needed ones.
3. **Compensate:** recompute the remaining output parameters so they take over the work of the removed channels.
4. **Fine-tune:** briefly train the layer, including its router and shared expert, to give nearly the same output as the original.

The next layer is measured with the **already pruned** layers before it, so it can correct some of their error.

<details>
<summary>Why is this so fast?</summary>

We do not train the whole model again. Each layer needs one measurement, one calculation and 64 short training steps.

</details>

## 7. How good is the result?

**Perplexity** is a common metric for language models. It says how unsure the model is about the next word. Lower is better, so a small increase means a small loss of quality.

![Perplexity increase by area](docs/images/09_results.en.svg)

The score on 1,710 questions from the MMLU knowledge test dropped by **2.1 %** relative to the original model.

- **Multilingual text suffers the most**, at +6.7 %.
- **Removing less hurts less.** At 10 %, everything except multilingual text stays within about 1 %.
- **It does not run faster yet.** The model takes less memory, but fast inference still needs specialised code for experts of different widths.
- **Tested on one model only**, Qwen3.5-35B-A3B.

## 8. Run it

You need [uv](https://docs.astral.sh/uv/) and a [Modal](https://modal.com) account, where the GPU runs.

```sh
# 1. Download the model and prepare the data (once, no GPU)
uv run modal run modal_app.py::prefetch_assets

# 2. Check that everything works
uv run modal run modal_app.py::smoke_test

# 3. Prune the model
uv run modal run modal_app.py::prune_model
```

To remove a different share, for example 10 %:

```sh
uv run modal run modal_app.py::prune_model --ratio 0.1
```

The smaller model and a quality report are saved to `/cache/runs/` on the `shear-cache` Modal volume. Load the model with `shear.packing.load_packed`.
