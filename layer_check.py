import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from nnsight import LanguageModel
import os
from tqdm import tqdm  # Added tqdm import

# --- 1. Load Data ---
# Ensure add.txt exists, or create a dummy one for testing if not found
if not os.path.exists('add.txt'):
    with open('add.txt', 'w') as f:
        f.write("10 + 5 * 4 =\n8 / 2 + 3 =\n7 * (4 - 2) =\n")
    print("Created a sample 'add.txt' because none was found.")

with open('add.txt', 'r') as f:
    lines =[line.strip() for line in f if line.strip()]

N = len(lines)
print(f"Loaded {N} lines from add.txt")

prefix = "Calculate the following math problem step by step: "
prompts =[f"{prefix}{line}" for line in lines]

# --- Helper Function for Math ---
def calculate_layer_drift(saved_states):
    drifts = [0.0] # Layer 0 has no prev layer
    for i in range(1, len(saved_states)):
        # .cpu().float() prevents multi-GPU device_map mismatch errors
        prev_state = saved_states[i-1].cpu().float()
        curr_state = saved_states[i].cpu().float()
        
        sim = F.cosine_similarity(prev_state, curr_state, dim=-1)
        drift = 1.0 - sim.squeeze().item()
        drifts.append(drift)
    return drifts

# --- 2. Load Models ---
print("Loading models (this might take a minute)...")
model_small = LanguageModel('Qwen/Qwen3.5-9B', device_map='auto', dispatch=True, trust_remote_code=True)
model_large = LanguageModel('Qwen/Qwen3.5-27B', device_map='auto', dispatch=True, trust_remote_code=True)

# --- 3. Trace 9B Model ---
all_drifts_9b =[]
# Added tqdm here
for prompt in tqdm(prompts, desc="Tracing Qwen3.5-9B"):
    hidden_states =[]
    with model_small.trace(prompt):
        for layer in model_small.model.layers:
            hs = layer.output[0].select(-2, -1).save()
            hidden_states.append(hs)
            
    # Trace executes. Calculate drift immediately to free VRAM for the next loop.
    drift = calculate_layer_drift(hidden_states)
    all_drifts_9b.append(drift)

# --- 4. Trace 27B Model ---
all_drifts_27b =[]
# Added tqdm here
for prompt in tqdm(prompts, desc="Tracing Qwen3.5-27B"):
    hidden_states =[]
    with model_large.trace(prompt):
        for layer in model_large.model.layers:
            hs = layer.output[0].select(-2, -1).save()
            hidden_states.append(hs)
            
    drift = calculate_layer_drift(hidden_states)
    all_drifts_27b.append(drift)

# --- 5. Data Prep for Plotting ---
print("Processing data and generating plots...")
num_layers_9b = len(all_drifts_9b[0])
num_layers_27b = len(all_drifts_27b[0])

x_9b = np.linspace(0, 1, num_layers_9b)
x_27b = np.linspace(0, 1, num_layers_27b)

# Calculate averages
avg_9b = np.mean(all_drifts_9b, axis=0)
avg_27b = np.mean(all_drifts_27b, axis=0)

# Calculate 1/N opacity (with a safety floor so it doesn't become totally invisible if N=1000)
alpha_val = max(0.02, 1.0 / N)

# ==========================================
# PLOT 1: DISTRIBUTION GRAPH (1/N Opacity)
# ==========================================
plt.figure(figsize=(12, 7))

for i in range(N):
    # Only label the first line to prevent legend clutter
    label_9b = f'Qwen3.5-9B (Samples)' if i == 0 else ""
    label_27b = f'Qwen3.5-27B (Samples)' if i == 0 else ""
    
    plt.plot(x_9b, all_drifts_9b[i], color='blue', alpha=alpha_val, label=label_9b)
    plt.plot(x_27b, all_drifts_27b[i], color='red', alpha=alpha_val, label=label_27b)

# Overlay the average faintly on top of the distribution
plt.plot(x_9b, avg_9b, color='black', linestyle='--', linewidth=2, label='9B Average')
plt.plot(x_27b, avg_27b, color='darkred', linestyle='--', linewidth=2, label='27B Average')

plt.title(f"State Drift Distribution Across {N} Samples", fontsize=14)
plt.xlabel("Normalized Model Depth (0.0 = Input, 1.0 = Final Output)", fontsize=12)
plt.ylabel("State Drift (1 - Cosine Sim)", fontsize=12)
plt.grid(True, which="both", ls="-", alpha=0.3)
plt.legend(loc="upper right")

plt.savefig('plot_drift_dist.png', dpi=300, bbox_inches='tight')
print("Saved distribution plot: plot_drift_dist.png")


# ==========================================
# PLOT 2: AVERAGE GRAPH (Clean Line)
# ==========================================
plt.figure(figsize=(12, 7))

plt.plot(x_9b, avg_9b, label=f'Qwen3.5-9B ({num_layers_9b} layers)', 
         color='blue', marker='o', markersize=4, linewidth=2)
plt.plot(x_27b, avg_27b, label=f'Qwen3.5-27B ({num_layers_27b} layers)', 
         color='red', marker='s', markersize=4, linewidth=2)

plt.title(f"Average State Drift Across {N} Samples", fontsize=14)
plt.xlabel("Normalized Model Depth (0.0 = Input, 1.0 = Final Output)", fontsize=12)
plt.ylabel("Average State Drift", fontsize=12)
plt.grid(True, which="both", ls="-", alpha=0.3)
plt.legend(loc="upper right")

plt.savefig('plot_drift_avg.png', dpi=300, bbox_inches='tight')
print("Saved average plot: plot_drift_avg.png")
