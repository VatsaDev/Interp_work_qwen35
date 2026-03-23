# Testing mech interp tools

## libs

libs being tested:

 - NNsight: raw activations and hidden state inspection library
 - SAE Lens: SAE creation and usage lib
 - Transformer Lens: general all mech interp lib, originally made by neel nanda

whatever supports qwen 3.5 works, NNsight works

NNsight -> raw view/edit activations, maybe useful for measuring prompt paths, activation values, important layers, etc

## methods

Methods we are looking at

 - raw hidden states
     - just the raw activations

 - SAEs
     - you basically make an autoencoder with a huge hidden state, many many times larger than hidden state, effectively decompressing the hidden state vector such that every single number in the auto encoder vector corresponds to one concept only, compared to a jumble in the actual model.
     - 

 - Logit lens
     - 

Hopes for methods:

- raw hidden activations -> small signals/trends between models, correlations between layers maybe?
