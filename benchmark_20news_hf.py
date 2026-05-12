import statistics
import time

import torch
from sklearn.datasets import fetch_20newsgroups
from sklearn.metrics import classification_report
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "google/gemma-4-E4B-it"
NUM_SAMPLES = None

CATEGORIES = [
    "atheism", "computer graphics", "windows", "pc hardware", "mac hardware",
    "windows x", "for sale", "autos", "motorcycles", "baseball", "hockey",
    "cryptography", "electronics", "medicine", "space", "christian religion",
    "gun politics", "mideast politics", "misc politics", "misc religion",
]

SYSTEM = "You are a text classifier. Reply with only the category name, nothing else."


def make_prompt(text: str) -> str:
    cats = ", ".join(CATEGORIES)
    return f"Classify into one of: {cats}\n\nText: {text[:400]}\n\nCategory:"


def run_one(text: str, model, tokenizer, device) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": make_prompt(text)},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(input_ids, max_new_tokens=16, do_sample=False)
    total = time.perf_counter() - t0

    new_ids = output_ids[0][input_ids.shape[-1]:]
    response = tokenizer.decode(new_ids, skip_special_tokens=True)
    n_tokens = len(new_ids)

    return {"total": total, "tokens": n_tokens, "pred": response.strip().lower()}


def main():
    print("Loading model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device)
    model.eval()

    print("Loading 20 Newsgroups dataset...")
    data = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes"))
    mask = [i for i, t in enumerate(data.data) if len(t.strip()) > 50][:NUM_SAMPLES]
    texts = [data.data[i] for i in mask]
    true_labels = [CATEGORIES[data.target[i]] for i in mask]

    print(f"Running {len(texts)} samples (sequential, no batching)...")

    results = []
    t_wall_start = time.perf_counter()
    for text in tqdm(texts, desc="Classifying"):
        results.append(run_one(text, model, tokenizer, device))
    wall = time.perf_counter() - t_wall_start

    latencies = sorted(r["total"] for r in results)
    total_tokens = sum(r["tokens"] for r in results)

    def p(lst, pct): return lst[int(len(lst) * pct / 100)]

    print(f"\n{'─'*46}")
    print(f" Samples      : {len(results)}")
    print(f" Wall time    : {wall:.2f} s")
    print(f" Total tokens : {total_tokens}")
    print(f"{'─'*46}")
    print(f" Latency (s)   mean={statistics.mean(latencies):.3f}  "
          f"p50={p(latencies,50):.3f}  p99={p(latencies,99):.3f}")
    print(f" Throughput   : {total_tokens / wall:.1f} tok/s")
    print(f"{'─'*46}\n")

    pred_labels = [r["pred"] for r in results]
    print(classification_report(true_labels, pred_labels, labels=CATEGORIES, zero_division=0))


main()
