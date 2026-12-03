# HypotheSAEs on MedHallu

## Overview

This experiment applies the HypotheSAEs framework to MedHallu to investigate whether sparse autoencoder features associated with medical hallucinations can be interpreted as meaningful natural-language hypotheses and whether those hypotheses generalize to unseen data.

## Experiment Notebook

[medhallu_experiment.ipynb](https://github.com/ashamatthews/HypotheSAEs/blob/medhallu-experiment/notebooks/medhallu_experiment.ipynb)

The notebook contains the complete experimental pipeline, including:

- Dataset preparation and leakage-aware splitting
- Text embeddings and baseline classification
- Sparse autoencoder training and hyperparameter comparison
- Feature selection using Lasso and separation scores
- Natural-language hypothesis generation
- Interpretation fidelity evaluation
- Held-out hypothesis evaluation and statistical significance testing

## Reproducing the Experiment

The notebook was developed and executed in Google Colab.

1. Open the notebook in Google Colab.
2. Enable a GPU runtime.
3. Configure `OPENAI_API_KEY` in Colab Secrets.
4. Run the notebook sequentially.
5. Authorize Google Drive access when prompted.

Intermediate artifacts, model checkpoints, annotations, and evaluation results are saved to Google Drive.

The executed notebook includes experimental outputs for review without requiring retraining or additional API calls.

## Models and Dataset

- Dataset: MedHallu
- Embedding model: `nomic-ai/modernbert-embed-base`
- Hypothesis generation: GPT-5.2
- Concept annotation: GPT-5-mini
- Random seed: 42

## Attribution

This experiment extends the original [HypotheSAEs repository](https://github.com/rmovva/HypotheSAEs). The original implementation is retained, with the MedHallu experimental pipeline implemented in a separate notebook.
