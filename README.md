# llm_tests

Benchmark of small, quantized LLMs running locally on Apple Silicon via [MLX](https://github.com/ml-explore/mlx-lm). Each model is asked to produce 1000 German words; the output is scored on how many are real German words and how varied they are.

## What it measures

The task is deliberately hostile to small models: ask for a German word at a given index, 1000 times, with no context. A model fails in one of two ways, and the scoring catches both:

- **Junk**: emits non-German tokens (`german`, `index`, `endoftext`, English words).
- **Collapse**: emits the same valid word over and over (`sonne` 200 times).

Validation uses the LibreOffice `de_DE_frami` Hunspell dictionary via [spylls](https://github.com/zverok/spylls), which handles German compounds and inflection. Case matters: German nouns must be capitalized to validate.

### Metrics

| Column | Meaning |
| --- | --- |
| `Score` | distinct valid words (case-insensitive) / total generations. The headline number, punishes junk and repetition simultaneously. |
| `Valid%` | fraction recognized by Hunspell |
| `Uniq%` | fraction distinct (case-insensitive) |
| `AvgLen` | mean word length |
| `<=3ch%` | fraction of very short words, a junk proxy |
| `Top word` | most repeated word and its count |

## Setup

Requires Apple Silicon and Python 3.13+.

```sh
uv sync
```

The Hunspell dictionary is vendored in `dicts/`. If it fails to load, validation is skipped and ranking falls back to uniqueness.

## Usage

```sh
uv run main.py                # generate for all models, then compare
uv run main.py eval           # compare existing words files only, no generation
uv run main.py --workers 2    # limit concurrency
```

Each model runs in its own `spawn` process (required for Metal/MLX) and writes `<model-name>german_words.txt` incrementally. Models that already have a complete file are skipped, so an interrupted run resumes cheaply.

## Configuration

All in `main.py`:

- `MODELS` -- MLX repo ids to test
- `NUM_WORDS` -- generations per model (default 1000)
- `PROMPT` -- the prompt template, `{}` is the index

## Results

1000 words per model, 4-bit quantization unless noted, `temp=1.0`, `top_p=0.95`, `max_tokens=16`.

### German prompt, no system prompt (current default)

`Wie lautet das deutsche Wort bei index {}? Gib einfach das Wort an, ohne Erklärung oder Satzzeichen.`

| Model | Words | Score | Valid% | Uniq% | AvgLen | <=3ch% | Top word |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.5-0.8B-OptiQ-4bit | 1000 | 48.0% | 64.6% | 82.1% | 7.1 | 12.0% | das (24) |
| gemma-3-1b-it-4bit | 1000 | 43.8% | 75.0% | 64.6% | 7.6 | 4.6% | eintrag (20) |
| llama-3.2-1b-instruct-mlx-quantized | 1000 | 38.9% | 62.2% | 74.3% | 7.6 | 9.3% | index (39) |
| LFM2.5-1.2B-Instruct-MLX-4bit | 1000 | 27.2% | 83.9% | 40.1% | 5.2 | 26.7% | das (133) |
| LFM2.5-350M-MLX-4bit | 1000 | 22.3% | 85.3% | 32.6% | 5.0 | 7.8% | wort (295) |
| Qwen3-0.6B-4bit | 1000 | 21.3% | 39.8% | 65.7% | 7.9 | 8.1% | index (200) |
| Qwen3.5-0.8B-mlx-lm-mxfp4 | 1000 | 21.0% | 41.1% | 57.5% | 5.9 | 15.0% | index (281) |
| MiniCPM5-1B-OptiQ-4bit | 1000 | 19.4% | 50.3% | 61.7% | 4.7 | 37.8% | der (99) |
| granite-4.0-h-350m-4bit | 1000 | 17.2% | 74.0% | 34.8% | 6.4 | 24.3% | deutsch (199) |

### English prompt, no system prompt

| Model | Words | Score | Valid% | Uniq% | AvgLen | <=3ch% | Top word |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| llama-3.2-1b-instruct-mlx-quantized | 1000 | 55.6% | 74.8% | 80.3% | 7.7 | 2.8% | zeit (38) |
| gemma-3-1b-it-4bit | 1000 | 39.4% | 65.1% | 57.0% | 8.9 | 17.2% | end (127) |
| Qwen3.5-0.8B-OptiQ-4bit | 1000 | 27.8% | 34.5% | 89.2% | 6.7 | 12.8% | endoftext (17) |
| Qwen3.5-0.8B-mlx-lm-mxfp4 | 1000 | 16.5% | 30.0% | 74.0% | 6.7 | 15.2% | german (53) |
| granite-4.0-h-350m-4bit | 1000 | 10.8% | 36.9% | 30.2% | 4.4 | 38.5% | german (246) |
| LFM2.5-350M-MLX-4bit | 1000 | 10.8% | 27.7% | 25.6% | 5.5 | 15.0% | german (411) |
| Qwen3-0.6B-4bit | 1000 | 9.8% | 13.9% | 75.4% | 7.4 | 5.4% | index (172) |
| LFM2.5-1.2B-Instruct-MLX-4bit | 1000 | 8.7% | 94.3% | 11.6% | 4.5 | 6.1% | word (355) |

### English prompt, with system prompt

| Model | Words | Score | Valid% | Uniq% | AvgLen | <=3ch% | Top word |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| llama-3.2-1b-instruct-mlx-quantized | 1000 | 40.9% | 56.4% | 80.9% | 7.0 | 7.5% | die (11) |
| Qwen3.5-0.8B-OptiQ-4bit | 1000 | 26.8% | 48.0% | 64.6% | 5.5 | 22.2% | german (52) |
| gemma-3-1b-it-4bit | 1000 | 25.5% | 81.8% | 39.8% | 7.5 | 1.4% | sonne (200) |
| Qwen3.5-0.8B-mlx-lm-mxfp4 | 1000 | 19.1% | 38.8% | 60.5% | 5.5 | 24.5% | german (91) |
| granite-4.0-h-350m-4bit | 1000 | 16.2% | 29.9% | 49.7% | 4.2 | 37.0% | whats (35) |
| Qwen3-0.6B-4bit | 1000 | 10.0% | 24.3% | 50.2% | 6.1 | 6.3% | german (211) |
| LFM2.5-1.2B-Instruct-MLX-4bit | 1000 | 8.0% | 74.4% | 16.0% | 4.5 | 19.4% | nicht (324) |
| LFM2.5-350M-MLX-4bit | 1000 | 0.3% | 17.5% | 0.5% | 6.2 | 0.0% | german (824) |

### Takeaways

- No model breaks 56%. Every one of them is far from usable for this task.
- **Prompt language dominates model choice.** Qwen3.5-0.8B-OptiQ goes 27.8% -> 48.0% just by asking in German; llama-3.2-1b goes the other way, 55.6% -> 38.9%. The spread from prompt wording is larger than the spread between most models.
- **Adding a system prompt made every model worse.** llama-3.2-1b dropped 55.6% -> 40.9%, gemma-3-1b 39.4% -> 25.5%, LFM2.5-350M collapsed to 0.3% (824 of 1000 outputs were the literal token `german`).
- **`Valid%` alone is misleading.** LFM2.5-1.2B hits 94.3% valid but scores 8.7% because it emits `word` 355 times. High validity plus mode collapse is the common small-model failure.
- Sub-1B models mostly echo the prompt back. `german`, `index`, `word`, `deutsch` as top words means the model never understood the task.
