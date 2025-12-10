import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.profiler import profile, record_function, ProfilerActivity

# ---------------------------------------------------------------------
# 1) Device setup
# ---------------------------------------------------------------------

assert torch.backends.mps.is_available(), "MPS not available on this machine"
device = torch.device("mps") # or "cpu" or "cuda"

# ---------------------------------------------------------------------
# 2) Load model + tokenizer
# ---------------------------------------------------------------------

model_name = "deepseek-ai/deepseek-coder-1.3b-base"  # any <8B model works

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
model.to(device)
model.eval()

# ---------------------------------------------------------------------
# 3) Tokenization timing
# ---------------------------------------------------------------------

text = "Profile me on MPS."
t0 = time.perf_counter()
inputs = tokenizer(text, return_tensors="pt")
t_token = (time.perf_counter() - t0) * 1000
print(f"tokenization = {t_token:.3f} ms")

# move to MPS (after timing)
inputs = {k: v.to(device) for k, v in inputs.items()}

# ---------------------------------------------------------------------
# 4) Warmup (important for stable MPS numbers)
# ---------------------------------------------------------------------

for _ in range(5):
    with torch.no_grad():
        _ = model(**inputs)
torch.mps.synchronize()   # ensure warmup completes

# ---------------------------------------------------------------------
# 5) MPS-friendly profiler
#
# IMPORTANT:
# - torch.profiler CAN record CPU ops normally on MPS.
# - MPS ops appear as Apple signposts (view in Xcode Instruments).
# - Use record_function("...") for readable signposts.
# ---------------------------------------------------------------------

with profile(
    activities=[ProfilerActivity.CPU],
    record_shapes=True,
    on_trace_ready=torch.profiler.tensorboard_trace_handler("./mps_trace"),
) as prof:

    with record_function("MPS_inference_block"):
        with torch.no_grad():
            out = model(**inputs)
        torch.mps.synchronize()   # force device to finish so timing is real

# ---------------------------------------------------------------------
# 6) CPU operator table (what torch.profiler *can* show on MPS)
# ---------------------------------------------------------------------

print(
    prof.key_averages().table(
        sort_by="self_cpu_time_total",
        row_limit=30
    )
)

print("\nTrace written to ./mps_trace — open in TensorBoard for CPU ops.")
print("For GPU kernels, open Xcode Instruments → Profile → 'Points of Interest'.")