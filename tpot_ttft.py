import re
import matplotlib.pyplot as plt

files = {
    # "1 GPU": "results.txt",
    # "2 GPU": "results 2gpus 1309.txt",
    # "2 GPU (New)": "results_max2gpu.txt",
    # "4 GPU (8 Swap Size)": "results_4gpu_last.txt",
    # "4 GPU (Forcing NVlinks)": "results_max4gpu.txt",
    # "4 GPU (40 Swap Size)": "results_max4gpu_retake.txt",
    # "4 GPU (Original)": "results_repeat_4gpus 1309.txt",
    "1 GPU": "results_gpu.txt",
    "2 GPU": "results_2gpu.txt",
    "4 GPU ": "results_4gpu.txt",
}

def parse_file(filename):
    ttft_vals = []
    tpot_vals = []
    with open(filename, "r") as f:
        for line in f:
            m = re.search(r"TTFT:\s*([\d\.eE+-]+)\s*TPOT:\s*([\d\.eE+-]+)", line)
            if m:
                ttft = float(m.group(1))
                tpot = float(m.group(2))
                ttft_vals.append(ttft)
                tpot_vals.append(tpot)
    return ttft_vals, tpot_vals

ttft_data = {}
tpot_data = {}
for label, fname in files.items():
    ttft, tpot = parse_file(fname)
    ttft_data[label] = sorted(ttft)
    tpot_data[label] = sorted(tpot)

plt.figure(figsize=(8,6))
for label, vals in ttft_data.items():
    plt.plot(range(1, len(vals)+1), vals, label=label)
plt.xlabel("Prompt index (sorted)")
plt.ylabel("TTFT (s)")
plt.title("Sorted TTFTs across GPU configs")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,6))
for label, vals in tpot_data.items():
    plt.plot(range(1, len(vals)+1), vals, label=label)
plt.xlabel("Prompt index (sorted)")
plt.ylabel("TPOT (s)")
plt.title("Sorted TPOTs across GPU configs")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
