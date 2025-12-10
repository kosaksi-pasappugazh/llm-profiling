"""
cpu_llm_profiler.py

CPU-only LLM profiling (short & practical).

Requirements:
pip3 install torch transformers pandas matplotlib psutil

Usage:
python3 cpu_llm_profiler.py
"""

import time
import re
import threading
from statistics import mean, stdev
from collections import defaultdict, Counter

import psutil
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.profiler import profile, record_function, ProfilerActivity

import pandas as pd
import matplotlib.pyplot as plt

# ------------------------
# Config (edit as needed)
# ------------------------
MODEL_NAME = "deepseek-ai/deepseek-coder-1.3b-base"   # example <= 8B; change to any <8B HF model you have
DEVICE = "cpu"
WARMUP_RUNS = 5           # warmup (not profiled)
TOTAL_RUNS = 30           # measured wall-clock runs
PROFILER_RUNS = 30         # number of runs to collect operator-level breakdowns (must be <= TOTAL_RUNS)
BATCH_SIZE = 1
SEQ_LEN = 64              # target token length for each input
SAMPLE_RATE_HARDWARE = 20 # how many samples/sec to poll CPU/memory while running
OUTPUT_PREFIX = "profile_out"
# ------------------------

assert PROFILER_RUNS <= TOTAL_RUNS

# simple mapping regex -> semantic bucket
OP_BUCKETS = {
    r"embedding": "embedding",
    r"aten::embedding": "embedding",
    r"linear": "mlp",           # aten::linear often indicates linear layers (MLP)
    r"aten::linear": "mlp",
    r"bmm|bmm_out|bmm_": "matmul",   # batched matmul (attention often shows as bmm)
    r"matmul|mm": "matmul",
    r"softmax": "softmax",     # attention softmax
    r"layer_norm|layernorm|layernorm|layer_norm": "layernorm",
    r"gelu|silu|gelu_": "activation",
    r"log_softmax|softmax": "softmax",
    r"aten::conv": "conv",
    r"aten*": "matmul",
    # fallback category for other chatter
    r".*": "other"
}

# We will map 'matmul' + 'softmax' -> attention, 'mlp' -> MLP; others as labeled.
def map_op_to_bucket(opname):
    for pattern, bucket in OP_BUCKETS.items():
        if re.search(pattern, opname, re.IGNORECASE):
            return bucket
    return "other"

# a tiny helper to sample cpu/mem metrics in a separate thread while an action runs
class ResourceSampler(threading.Thread):
    def __init__(self, pid=None, interval=1.0 / SAMPLE_RATE_HARDWARE):
        super().__init__()
        self.interval = interval
        self.pid = pid or psutil.Process().pid
        self._stop = threading.Event()
        self.samples = []
        self.daemon = True

    def run(self):
        proc = psutil.Process(self.pid)
        while not self._stop.is_set():
            try:
                cpu = proc.cpu_percent(interval=None)  # non-blocking
                mem = proc.memory_info().rss
                self.samples.append((time.time(), cpu, mem))
            except Exception:
                pass
            time.sleep(self.interval)

    def stop(self):
        self._stop.set()

    def get_stats(self):
        if not self.samples:
            return {"avg_cpu_percent": 0.0, "peak_rss": 0}
        cpus = [s[1] for s in self.samples]
        mems = [s[2] for s in self.samples]
        return {"avg_cpu_percent": mean(cpus), "peak_rss": max(mems)}

# ------------------------
# Setup model & tokenizer
# ------------------------
print("Loading tokenizer and model (this may take a while)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.to(DEVICE)
model.eval()

# build a dummy prompt that yields roughly SEQ_LEN tokens
prompt = "The quick brown fox"
tokens = tokenizer(prompt, return_tensors="pt")
# if token count small, repeat text until desired length
while tokens.input_ids.shape[1] < SEQ_LEN:
    prompt += " " + prompt
    tokens = tokenizer(prompt, return_tensors="pt")
# now trim to SEQ_LEN tokens
input_ids = tokens.input_ids[:, :SEQ_LEN]
# build text input by decoding those tokens (safe)
text_input = tokenizer.decode(input_ids[0], skip_special_tokens=True)

print(f"Using model {MODEL_NAME} | device={DEVICE} | seq_len={SEQ_LEN} | batch={BATCH_SIZE}")
print(f"Warmup runs: {WARMUP_RUNS}, measured runs: {TOTAL_RUNS} (profiler runs={PROFILER_RUNS})")

# utility: run a single forward and sampling op with optional profiling
def single_run(inputs, do_profile=False, profile_tag="run"):
    # inputs: dict tensors on CPU
    # returns: dict of times (in ms), and if profiled returns op breakdown (dict op->ms)
    times = {}
    # tokenization time already accounted outside when appropriate
    # MODEL forward
    if do_profile:
        # profile CPU ops for this single forward
        with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
            with record_function(f"{profile_tag}_inference"):
                t0 = time.perf_counter()
                with torch.no_grad():
                    outputs = model(**inputs)
                _ = outputs  # keep reference
                t_model = (time.perf_counter() - t0) * 1000.0
        # collect op-level times
        op_map = defaultdict(float)
        for item in prof.key_averages():
            opname = item.key
            cpu_time_ms = item.self_cpu_time_total / 1000.0  # profiler reports µs
            bucket = map_op_to_bucket(opname)
            op_map[bucket] += cpu_time_ms
        return {"model_ms": t_model}, dict(op_map)
    else:
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model(**inputs)
        t_model = (time.perf_counter() - t0) * 1000.0
        # sampling: take last token logits and run a simple top-k sampling procedure
        t0s = time.perf_counter()
        logits = outputs.logits  # shape [B, seq_len, vocab]
        last_logits = logits[:, -1, :]  # last token
        topk = 50
        vals, idx = torch.topk(last_logits, k=topk, dim=-1)
        probs = torch.nn.functional.softmax(vals, dim=-1)
        choice = torch.multinomial(probs, num_samples=1)
        t_sampling = (time.perf_counter() - t0s) * 1000.0
        return {"model_ms": t_model, "sampling_ms": t_sampling}, None

# ------------------------
# Warmup
# ------------------------
print("Warming up...")
for i in range(WARMUP_RUNS):
    _inputs = tokenizer(text_input, return_tensors="pt")
    _inputs = {k: v.to(DEVICE) for k, v in _inputs.items()}
    with torch.no_grad():
        _ = model(**_inputs)

# ------------------------
# Measured runs
# ------------------------
wall_times = []  # dicts per run
profiler_bucket_times = []  # list of bucket dicts (from profiler runs)
profiler_counts = 0

sampler = ResourceSampler()
sampler.start()

for run_i in range(TOTAL_RUNS):
    # tokenization timing
    t0 = time.perf_counter()
    inputs = tokenizer(text_input, return_tensors="pt")
    token_ms = (time.perf_counter() - t0) * 1000.0

    # move to device (CPU)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    # decide whether to profile op-level this run
    do_prof = (profiler_counts < PROFILER_RUNS)
    profile_tag = f"run{run_i}"
    res, op_map = single_run(inputs, do_profile=do_prof, profile_tag=profile_tag)

    # collect metrics
    data = {
        "run": run_i,
        "tokenize_ms": token_ms,
        "model_ms": res.get("model_ms", None),
        "sampling_ms": res.get("sampling_ms", 0.0),
    }
    wall_times.append(data)
    if do_prof and op_map:
        profiler_bucket_times.append(op_map)
        profiler_counts += 1

    # brief delay to avoid overheating loops; keep short
    time.sleep(0.02)

sampler.stop()
hw_stats = sampler.get_stats()

# ------------------------
# Aggregate results
# ------------------------
df = pd.DataFrame(wall_times)
# compute totals and ms/token (ms per sequence divided by number of tokens generated in sequence)
tokens_per_sequence = SEQ_LEN
df["total_seq_ms"] = df["tokenize_ms"] + df["model_ms"] + df["sampling_ms"]
df["ms_per_token"] = df["total_seq_ms"] / tokens_per_sequence

# summary stats
summary = {
    "runs": len(df),
    "tokenize_ms_mean": df["tokenize_ms"].mean(),
    "tokenize_ms_std": df["tokenize_ms"].std(ddof=0),
    "model_ms_mean": df["model_ms"].mean(),
    "model_ms_std": df["model_ms"].std(ddof=0),
    "sampling_ms_mean": df["sampling_ms"].mean(),
    "sampling_ms_std": df["sampling_ms"].std(ddof=0),
    "total_seq_ms_mean": df["total_seq_ms"].mean(),
    "total_seq_ms_std": df["total_seq_ms"].std(ddof=0),
    "ms_per_token_mean": df["ms_per_token"].mean(),
    "ms_per_token_std": df["ms_per_token"].std(ddof=0),
    "avg_cpu_percent": hw_stats["avg_cpu_percent"],
    "peak_rss_bytes": hw_stats["peak_rss"],
}

# Process profiler buckets
# sum up bucket times across profiler runs, compute percentage of model time
bucket_totals = defaultdict(list)
for bmap in profiler_bucket_times:
    total_ms = sum(bmap.values()) or 1.0
    # Convert mapping to percentage shares
    share_map = {k: (v / total_ms) * 100.0 for k, v in bmap.items()}
    for k, v in share_map.items():
        bucket_totals[k].append(v)

bucket_summary = {}
for k, vals in bucket_totals.items():
    bucket_summary[k] = {"mean_pct": mean(vals), "std_pct": (stdev(vals) if len(vals) > 1 else 0.0), "n": len(vals)}

# Prepare output table (stage % using profiler)
stage_rows = []
for k, v in bucket_summary.items():
    stage_rows.append({"stage": k, "mean_pct": v["mean_pct"], "std_pct": v["std_pct"], "n": v["n"]})
stage_df = pd.DataFrame(stage_rows).sort_values(by="mean_pct", ascending=False)

# ------------------------
# Save CSV & plot stacked bar
# ------------------------
df.to_csv(f"{OUTPUT_PREFIX}_per_run.csv", index=False)
stage_df.to_csv(f"{OUTPUT_PREFIX}_stage_pct.csv", index=False)

# stacked bar plot (use stage mean pct)
if not stage_df.empty:
    # For visual clarity, pick top stages and lump rest
    stage_df_sorted = stage_df.sort_values("mean_pct", ascending=False)
    top_k = 6
    top = stage_df_sorted.head(top_k).copy()
    others = stage_df_sorted.iloc[top_k:].copy()
    others_sum = others["mean_pct"].sum()
    if others_sum > 0:
        top = top.append({"stage": "other", "mean_pct": others_sum, "std_pct": 0.0, "n": len(others)}, ignore_index=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(top["stage"], top["mean_pct"])
    ax.set_xlabel("Percent of profiled CPU time (%)")
    ax.set_title("Stage % (avg across profiler runs)")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_PREFIX}_stage_percent.png")
    plt.close()

# ------------------------
# Print concise results
# ------------------------
print("\n=== Summary ===")
for k, v in summary.items():
    if "bytes" in k or "rss" in k:
        print(f"{k}: {v} bytes")
    else:
        print(f"{k}: {v}")

print("\n=== Stage breakdown (from profiler runs) ===")
if not stage_df.empty:
    print(stage_df.to_string(index=False))
else:
    print("No profiler data collected (set PROFILER_RUNS>0).")

print(f"\nPer-run CSV: {OUTPUT_PREFIX}_per_run.csv")
print(f"Stage CSV: {OUTPUT_PREFIX}_stage_pct.csv")
print(f"Stacked bar PNG: {OUTPUT_PREFIX}_stage_percent.png")
