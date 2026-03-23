import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from nnsight import LanguageModel
from datasets import load_dataset
from tqdm import tqdm

# --- CONFIG ---
BATCH_SIZE = 4 
MODEL_9B_PATH = 'Qwen/Qwen3.5-9B'
MODEL_27B_PATH = 'Qwen/Qwen3.5-27B'

# --- 1. Load Data ---
print("Loading GSM8K from Hugging Face...")
dataset = load_dataset("openai/gsm8k", "main", split="test")
prompts = [f"Calculate: {item['question']}" for item in dataset.select(range(1000))]
print(f"Total prompts loaded: {len(prompts)}")

# --- 2. Load Models ---
print("Loading models...")
model_small = LanguageModel(MODEL_9B_PATH, device_map='auto', dispatch=True, trust_remote_code=True)
model_large = LanguageModel(MODEL_27B_PATH, device_map='auto', dispatch=True, trust_remote_code=True)

# --- 3. Optimized Trace Function ---
def get_all_drifts_batched(model, prompts, batch_size):
    all_drifts_list = []
    
    with torch.no_grad():
        for i in tqdm(range(0, len(prompts), batch_size), desc="Tracing"):
            batch = prompts[i:i+batch_size]
            
            layer_states = []
            with model.trace(batch) as tracer:
                for layer in model.model.layers:
                    # Save the hidden state of the last token
                    layer_states.append(layer.output[0].select(-2, -1).save())
            
            # Move all saved tensors to CPU and convert to float
            # After trace, ls is a torch.Tensor
            states = [ls.cpu().float() for ls in layer_states]
            
            batch_drifts = []
            for l in range(1, len(states)):
                # Math: 1 - Cosine Similarity
                sim = F.cosine_similarity(states[l-1], states[l], dim=-1)
                drift = (1.0 - sim).detach().numpy() # Result is shape (batch_size,)
                batch_drifts.append(drift)
                
            # Convert list to array: (Layers-1, Batch_size) -> Transpose to (Batch_size, Layers-1)
            current_batch_array = np.array(batch_drifts).T
            all_drifts_list.append(current_batch_array)
        
    # Stack all batches into one giant (N, Layers-1) array
    full_array = np.vstack(all_drifts_list)
    print(f"Final Shape: {full_array.shape} (Samples, Layers)")
    return full_array

# --- 4. Execute ---
print("\n--- Processing Qwen3.5-9B ---")
drifts_9b = get_all_drifts_batched(model_small, prompts, BATCH_SIZE)

print("\n--- Processing Qwen3.5-27B ---")
drifts_27b = get_all_drifts_batched(model_large, prompts, BATCH_SIZE)

# --- 5. Final Plotting ---
print("\nGenerating graphs...")

# Verify shapes before plotting
print(f"9B Shape: {drifts_9b.shape}")
print(f"27B Shape: {drifts_27b.shape}")

avg_9b = np.mean(drifts_9b, axis=0)
avg_27b = np.mean(drifts_27b, axis=0)

# Normalized Depth Axis (0 to 1)
# Using .shape[0] for samples and .shape[1] for layers
x_9b = np.linspace(0, 1, drifts_9b.shape[1])
x_27b = np.linspace(0, 1, drifts_27b.shape[1])

# Plot 1: Distribution (All 1000 lines)
plt.figure(figsize=(12, 7))
alpha_val = max(0.005, 1.0 / len(prompts)) # Lower alpha for 1000 lines

for i in range(drifts_9b.shape[0]):
    plt.plot(x_9b, drifts_9b[i], color='blue', alpha=alpha_val)

for i in range(drifts_27b.shape[0]):
    plt.plot(x_27b, drifts_27b[i], color='red', alpha=alpha_val)

plt.plot(x_9b, avg_9b, color='black', linestyle='--', linewidth=2, label='9B Average')
plt.plot(x_27b, avg_27b, color='darkred', linestyle='--', linewidth=2, label='27B Average')

plt.title(f"State Drift Distribution (N={len(prompts)})", fontsize=14)
plt.xlabel("Normalized Model Depth (0.0=Input, 1.0=Output)", fontsize=12)
plt.ylabel("State Drift (1 - Cosine Similarity)", fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend()
plt.savefig('plot_drift_dist.png', dpi=300)
print("Saved plot_drift_dist.png")

# Plot 2: Averages Only
plt.figure(figsize=(12, 7))
plt.plot(x_9b, avg_9b, label='Qwen3.5-9B Average', color='blue', marker='o', markersize=3)
plt.plot(x_27b, avg_27b, label='Qwen3.5-27B Average', color='red', marker='s', markersize=3)

plt.title("Average State Drift Comparison (GSM8K)", fontsize=14)
plt.xlabel("Normalized Model Depth", fontsize=12)
plt.ylabel("Average State Drift", fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend()
plt.savefig('plot_drift_avg.png', dpi=300)
print("Saved plot_drift_avg.png")

print("\nProcess complete.")
