import argparse
import concurrent.futures as cf
import gc
import multiprocessing as mp
import re
import time
from collections import Counter
from functools import lru_cache

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

# LibreOffice German Hunspell dictionary (handles compounds + inflection).
DICT_PATH = "dicts/de_DE_frami"

MODELS = [
    "mlx-community/Qwen3-0.6B-4bit",
    "mlx-community/Qwen3.5-0.8B-OptiQ-4bit",
    "mlx-community/gemma-3-1b-it-4bit",
    # "mlx-community/gemma-3-270m-4bit",
    # "mlx-community/LFM2.5-350M-8bit",
    "LiquidAI/LFM2.5-350M-MLX-4bit",
    # "usermma/Supra-50M-Reasoning-mlx-4Bit",
    # "Aryagm/HRM-Text-1B-MLX-4bit",
    "LiquidAI/LFM2.5-1.2B-Instruct-MLX-4bit",
    # "prism-ml/Bonsai-8B-mlx-1bit",
    "schaye/llama-3.2-1b-instruct-mlx-quantized",
    "RepublicOfKorokke/Qwen3.5-0.8B-mlx-lm-mxfp4",
    # "cosmicgob/Qwen3-0.6B-mlx-2Bit",
    # "matrixportalx/NanoAgent-135M-Q4_K_M-GGUF",
    "mlx-community/granite-4.0-h-350m-4bit",
    "mlx-community/MiniCPM5-1B-OptiQ-4bit",
]

NUM_WORDS = 1000

PROMPT = "Wie lautet das deutsche Wort bei index {}? Gib einfach das Wort an, ohne Erklärung oder Satzzeichen."


def short_name(model: str) -> str:
    """Repo-id without the org prefix, e.g. 'gemma-3-1b-it-4bit'."""
    return model.split("/")[-1]


def output_file(model: str) -> str:
    return short_name(model) + "german_words.txt"


def existing_word_count(model: str) -> int:
    """How many non-empty words are already saved for this model (0 if none)."""
    try:
        with open(output_file(model), encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    except FileNotFoundError:
        return 0


def extract_word(text: str) -> str:
    """Pull a single plausible German word out of whatever the model emitted."""
    # Drop reasoning blocks some models wrap their thinking in.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(
        r"<\|begin_of_(thought|solution)\|>.*?<\|end_of_\1\|>",
        "",
        text,
        flags=re.DOTALL,
    )

    # Candidate tokens: letters only, including German umlauts/ß.
    candidates = re.findall(r"[A-Za-zÄÖÜäöüß]+", text)

    # First candidate that looks like a real word (filters stray "a", "I", etc.).
    for word in candidates:
        if len(word) >= 3:
            return word
    return ""


@lru_cache(maxsize=1)
def _german_dict():
    """Load the Hunspell dictionary once; None if it isn't available."""
    try:
        from spylls.hunspell import Dictionary

        return Dictionary.from_files(DICT_PATH)
    except Exception as e:
        print(f"German dictionary unavailable ({e}); skipping word validation.")
        return None


@lru_cache(maxsize=None)
def is_german_word(word: str) -> bool:
    """True if Hunspell recognizes the word (case matters: nouns are capitalized)."""
    d = _german_dict()
    return bool(d.lookup(word)) if d is not None else False


def generate_words(model_id: str):
    """Generate NUM_WORDS for one model. Runs in its own process (isolated)."""
    tag = short_name(model_id)
    out_path = output_file(model_id)
    t0 = time.perf_counter()
    print(f"[{tag}] loading ...", flush=True)
    model, tokenizer = load(model_id)

    # Higher temperature -> more variety between generations.
    sampler = make_sampler(temp=1.0, top_p=0.95)
    with open(out_path, "w", encoding="utf-8") as f:
        count = 0
        attempts = 0
        while count < NUM_WORDS:
            prompt = PROMPT.format(str(count))
            if (
                hasattr(tokenizer, "apply_chat_template")
                and tokenizer.chat_template is not None
            ):
                messages = [
                    {"role": "user", "content": prompt},
                ]
                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )

            attempts += 1
            response = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=16,
                sampler=sampler,
                verbose=False,
            )
            word = extract_word(response)
            if not word:
                continue

            count += 1
            f.write(word + "\n")
            f.flush()  # write to disk as each word is generated
            # Periodic progress only -- per-word logs interleave under concurrency.
            if count % 100 == 0 or count == NUM_WORDS:
                print(f"[{tag}] {count}/{NUM_WORDS}", flush=True)

    # Free the model (matters when several share GPU memory).
    del model, tokenizer
    gc.collect()
    mx.clear_cache()

    elapsed = time.perf_counter() - t0
    print(f"[{tag}] done: {count} words, {attempts} gens, {elapsed:.0f}s", flush=True)
    return {"model": model_id, "count": count, "attempts": attempts, "elapsed": elapsed}


def compute_stats(model_id: str):
    """Return quality stats for a model's words file, or None if missing/empty."""
    path = output_file(model_id)
    try:
        with open(path, encoding="utf-8") as f:
            words = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        return None

    total = len(words)
    if total == 0:
        return None

    lower = [w.lower() for w in words]
    unique = set(lower)
    short = sum(1 for w in words if len(w) <= 3)
    top_word, top_count = Counter(lower).most_common(1)[0]

    # Validate original case -- German nouns must be capitalized to be valid.
    has_dict = _german_dict() is not None
    valid = sum(1 for w in words if is_german_word(w)) if has_dict else None
    # Combined score: distinct valid words (case-insensitive) over attempts.
    # Rewards being BOTH real German AND varied; punishes junk and repetition.
    unique_valid = (
        len({w.lower() for w in words if is_german_word(w)}) if has_dict else None
    )

    return {
        "name": short_name(model_id),
        "total": total,
        "unique": len(unique),
        "unique_pct": len(unique) / total,
        "dup": total - len(unique),
        "avg_len": sum(len(w) for w in words) / total,
        "short_pct": short / total,
        "valid": valid,
        "valid_pct": (valid / total) if valid is not None else None,
        "unique_valid": unique_valid,
        "score": (unique_valid / total) if unique_valid is not None else None,
        "top": f"{top_word} ({top_count})",
    }


def print_comparison(model_ids):
    rows = [s for m in model_ids if (s := compute_stats(m))]
    if not rows:
        print("No words files found to compare. Run generation first.")
        return

    name_w = max(len("Model"), *(len(r["name"]) for r in rows))
    header = (
        f"{'Model':<{name_w}}  {'Words':>6}  {'Score':>6}  {'Valid%':>7}  "
        f"{'Uniq%':>6}  {'AvgLen':>6}  {'<=3ch%':>6}  Top word"
    )
    print(f"\n{'=' * len(header)}\nMODEL COMPARISON\n{'=' * len(header)}")
    print(header)
    print("-" * len(header))
    # Rank by combined score (distinct valid words / attempts); fall back to
    # uniqueness when the dictionary isn't available.
    for r in sorted(
        rows, key=lambda r: (r["score"] or 0, r["unique_pct"]), reverse=True
    ):
        score_cell = f"{r['score']:>6.1%}" if r["score"] is not None else f"{'n/a':>6}"
        valid_cell = (
            f"{r['valid_pct']:>7.1%}" if r["valid_pct"] is not None else f"{'n/a':>7}"
        )
        print(
            f"{r['name']:<{name_w}}  {r['total']:>6}  {score_cell}  {valid_cell}  "
            f"{r['unique_pct']:>6.1%}  {r['avg_len']:>6.1f}  "
            f"{r['short_pct']:>6.1%}  {r['top']}"
        )

    # Models requested but never generated.
    missing = [short_name(m) for m in model_ids if compute_stats(m) is None]
    if missing:
        print(f"\n(no data: {', '.join(missing)})")


def main():
    parser = argparse.ArgumentParser(description="Generate or evaluate German words.")
    parser.add_argument(
        "command",
        nargs="?",
        default="generate",
        choices=["generate", "eval"],
        help="generate words for all models then compare (default), "
        "or eval existing words files only",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=len(MODELS),
        help="how many models to run concurrently, each in its own isolated "
        f"process (default: {len(MODELS)} = all at once)",
    )
    args = parser.parse_args()

    if args.command == "generate":
        # Skip models that already have a full words file.
        todo = []
        for model_id in MODELS:
            if existing_word_count(model_id) >= NUM_WORDS:
                print(f"[{short_name(model_id)}] skip: already has {NUM_WORDS} words")
            else:
                todo.append(model_id)

        if todo:
            workers = max(1, min(args.workers, len(todo)))
            print(f"Generating with {len(todo)} models, {workers} concurrent ...")
            # spawn: each process is fully isolated; required for Metal/MLX on macOS.
            ctx = mp.get_context("spawn")
            with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                futures = {ex.submit(generate_words, m): m for m in todo}
                for fut in cf.as_completed(futures):
                    model_id = futures[fut]
                    try:
                        fut.result()
                    except Exception as e:
                        print(f"[{short_name(model_id)}] FAILED: {e}", flush=True)

    print_comparison(MODELS)


if __name__ == "__main__":
    main()
