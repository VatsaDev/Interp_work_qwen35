import torch
import matplotlib.pyplot as plt
import numpy as np
from nnsight import LanguageModel

# Load models simply and directly
model_small = LanguageModel('Qwen/Qwen3.5-9B', device_map='auto', dispatch=True, trust_remote_code=True)
model_large = LanguageModel('Qwen/Qwen3.5-27B', device_map='auto', dispatch=True, trust_remote_code=True)

prompt = "The Eiffel Tower is in the city of"
target_token_str = " Paris"

# Get the token ID for " Paris"
target_id = model_small.tokenizer.encode(target_token_str)[-1]

# --- Trace 0.8B Model ---
probs_08b =[]
with model_small.trace(prompt):
    for layer in model_small.model.layers:
        # Get hidden state, select last token safely
        hidden_state = layer.output[0].select(-2, -1)
        
        # Apply lens: norm -> unembed -> softmax
        logits = model_small.lm_head(model_small.model.norm(hidden_state))
        probs = torch.softmax(logits, dim=-1)
        
        # Save prob
        probs_08b.append(probs.squeeze()[target_id].save())
        
    # Final layer output prob
    final_logits = model_small.output.logits.select(-2, -1)
    probs_08b.append(torch.softmax(final_logits, dim=-1).squeeze()[target_id].save())

# --- Trace 2B Model ---
probs_2b =[]
with model_large.trace(prompt):
    for layer in model_large.model.layers:
        hidden_state = layer.output[0].select(-2, -1)
        
        logits = model_large.lm_head(model_large.model.norm(hidden_state))
        probs = torch.softmax(logits, dim=-1)
        
        probs_2b.append(probs.squeeze()[target_id].save())
        
    final_logits = model_large.output.logits.select(-2, -1)
    probs_2b.append(torch.softmax(final_logits, dim=-1).squeeze()[target_id].save())

# Extract saved values
probs_08b =[p.item() for p in probs_08b]
probs_2b =[p.item() for p in probs_2b]

# --- Plotting ---
plt.figure(figsize=(10, 6))

# Normalize depth from 0.0 to 1.0
x_08b = np.linspace(0, 1, len(probs_08b))
x_2b = np.linspace(0, 1, len(probs_2b))

plt.plot(x_08b, probs_08b, label=f'Qwen3.5-9B ({len(probs_08b)-1} layers)', marker='o')
plt.plot(x_2b, probs_2b, label=f'Qwen3.5-27B ({len(probs_2b)-1} layers)', marker='s')

plt.title(f"Logit Lens: Probability of '{target_token_str}'")
plt.xlabel("Normalized Model Depth (0.0 to 1.0)")
plt.ylabel("Probability")
plt.legend()
plt.grid(True)

plt.savefig('plot_bigger.png')
print("Saved plot_bigger.png")
