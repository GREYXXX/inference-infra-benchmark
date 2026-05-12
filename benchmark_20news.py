import asyncio
import statistics
import time

from openai import AsyncOpenAI
from sklearn.datasets import fetch_20newsgroups
from sklearn.metrics import classification_report
from tqdm.asyncio import tqdm

MODEL = "google/gemma-4-E4B-it"
CLIENT = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="x")
CONCURRENCY = 16
NUM_SAMPLES = None

CATEGORIES = [
    "atheism", "computer graphics", "windows", "pc hardware", "mac hardware",
    "windows x", "for sale", "autos", "motorcycles", "baseball", "hockey",
    "cryptography", "electronics", "medicine", "space", "christian religion",
    "gun politics", "mideast politics", "misc politics", "misc religion",
]

SYSTEM = (
    "You are a text classifier. Reply with only the category name, nothing else."
)

def make_prompt(text: str) -> str:
    cats = ", ".join(CATEGORIES)
    return f"Classify into one of: {cats}\n\nText: {text[:400]}\n\nCategory:"


async def run_one(text: str, sem: asyncio.Semaphore) -> dict:
    async with sem:
        t0 = time.perf_counter()
        ttft = None
        n_tokens = 0

        stream = await CLIENT.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": make_prompt(text)},
            ],
            max_tokens=16,
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
        )

        response = ""
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                if ttft is None:
                    ttft = time.perf_counter() - t0
                response += content
                n_tokens += 1

            if chunk.usage:
                n_tokens = chunk.usage.completion_tokens

        total = time.perf_counter() - t0
        tpot = (total - ttft) / max(n_tokens - 1, 1) if ttft and n_tokens > 1 else None

        return {"ttft": ttft, "tpot": tpot, "total": total, "tokens": n_tokens, "pred": response.strip().lower()}


async def main():
    print("Loading 20 Newsgroups dataset...")
    data = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes"))
    mask = [i for i, t in enumerate(data.data) if len(t.strip()) > 50][:NUM_SAMPLES or None]
    texts = [data.data[i] for i in mask]
    true_labels = [CATEGORIES[data.target[i]] for i in mask]
    print(f"Running {len(texts)} requests (concurrency={CONCURRENCY})...")

    sem = asyncio.Semaphore(CONCURRENCY)
    t_wall_start = time.perf_counter()
    results = await tqdm.gather(*[run_one(t, sem) for t in texts], desc="Classifying")
    wall = time.perf_counter() - t_wall_start

    ttfts  = sorted(r["ttft"]  for r in results if r["ttft"]  is not None)
    tpots  = sorted(r["tpot"]  for r in results if r["tpot"]  is not None)
    total_tokens = sum(r["tokens"] for r in results)

    def p(lst, pct): return lst[int(len(lst) * pct / 100)]

    print(f"\n{'─'*46}")
    print(f" Samples      : {len(results)}")
    print(f" Concurrency  : {CONCURRENCY}")
    print(f" Wall time    : {wall:.2f} s")
    print(f" Total tokens : {total_tokens}")
    print(f"{'─'*46}")
    print(f" TTFT (s)     mean={statistics.mean(ttfts):.3f}  "
          f"p50={p(ttfts,50):.3f}  p99={p(ttfts,99):.3f}")
    print(f" TPOT (ms/tok) mean={statistics.mean(tpots)*1000:.1f}  "
          f"p50={p(tpots,50)*1000:.1f}  p99={p(tpots,99)*1000:.1f}")
    print(f" Throughput   : {total_tokens / wall:.1f} tok/s")
    print(f"{'─'*46}\n")

    pred_labels = [r["pred"] for r in results]
    print(classification_report(true_labels, pred_labels, labels=CATEGORIES, zero_division=0))


asyncio.run(main())
