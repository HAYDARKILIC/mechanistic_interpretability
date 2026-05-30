# Mechanistic Interpretability

A six-week, research-grade course on reverse-engineering the algorithms learned by neural networks — implemented from first principles in pure NumPy and PyTorch.

---

## Overview

Mechanistic interpretability seeks to recover the human-understandable computations encoded in a trained network's weights, rather than treating the model as an opaque function approximator. This repository develops the discipline systematically, from the foundational claim that features correspond to directions in activation space through to the causal methods used to validate circuit-level hypotheses in contemporary language models.

The course is organised as a sequence of self-contained Jupyter notebooks. Each notebook pairs formal derivations with from-scratch implementations, situates the techniques within the primary literature, and — crucially — verifies every result empirically. Wherever feasible, methods are evaluated against synthetic systems with known ground truth, so that claims about feature recovery, circuit behaviour, and causal attribution can be checked numerically rather than asserted. Core tooling that is elsewhere provided by libraries (forward hooks, activation patching, sparse autoencoders, the query–key/output–value decomposition) is rebuilt by hand before any higher-level abstraction is introduced.

## Curriculum

| Week | Notebook | Topics |
| :---: | :--- | :--- |
| 1 | `01_foundations_features_circuits.ipynb` | The features–circuits–universality framework; the **linear representation hypothesis** and its testable corollaries (linear decodability and directional composability); a minimal forward-hook and activation-patching system; the distinction between the neuron basis and the feature basis. |
| 2 | `02_superposition_toy_models.ipynb` | **Superposition** reproduced from the *Toy Models of Superposition* framework; the sparsity-induced phase transition between orthogonal and superposed representations; feature geometry (antipodal pairs and regular polytopes); quantification of interference, feature dimensionality, and the origins of polysemanticity. |
| 3 | `03_sparse_autoencoders.ipynb` | **Sparse autoencoders** formulated as overcomplete dictionary learning; the reconstruction–sparsity objective and the TopK variant; recovery of ground-truth features measured by mean maximum cosine similarity; decoder normalisation, dead-latent resampling, and the L0–reconstruction Pareto frontier. |
| 4 | `04_transformer_circuits_induction_heads.ipynb` | The **residual-stream** view of the transformer; the **QK** (attention pattern) and **OV** (value transport) circuits; a two-layer attention-only model trained from scratch; the emergence, detection, and verification of the **induction head** underlying in-context learning. |
| 5 | `05_causal_interventions_patching.ipynb` | Clean and corrupted runs and the logit-difference metric; **activation patching** for localisation; **attribution patching** as a first-order gradient approximation; **path patching** for edge-level isolation; and **causal scrubbing** as a discipline for testing complete circuit hypotheses. |
| 6 | `06_capstone_interpreting_steering_real_lm.ipynb` | A capstone applying the full toolkit to a pretrained transformer (GPT-2 small, with a local fallback model): the **logit lens**, training a sparse autoencoder on real activations, interpreting the resulting latents, and **activation steering**; concluding with the limitations and open problems of the field. |

## Repository structure

```
mechanistic_interpretability/
├── notebooks/
│   ├── 01_foundations_features_circuits.ipynb
│   ├── 02_superposition_toy_models.ipynb
│   ├── 03_sparse_autoencoders.ipynb
│   ├── 04_transformer_circuits_induction_heads.ipynb
│   ├── 05_causal_interventions_patching.ipynb
│   └── 06_capstone_interpreting_steering_real_lm.ipynb
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone <repository-url>
cd mechanistic_interpretability
pip install -r requirements.txt
jupyter lab
```

The notebooks are intended to be read in sequence, as each week relies on primitives constructed in the preceding ones. All notebooks are committed in fully executed form, with figures and numerical outputs preserved.

> **Note on Week 6.** The capstone attempts to load GPT-2 small via the `transformers` library. If the library is unavailable, the notebook transparently substitutes a small, locally trained transformer of the same architectural form so that every cell remains executable without network access. The methodology is identical in either case; to obtain results on the genuine pretrained model, install `transformers` and re-execute the notebook.

## Requirements

The implementations depend only on a standard scientific Python stack — NumPy, PyTorch, and Matplotlib — together with Jupyter. The `transformers` library is optional and enables the pretrained-model path in the capstone. Exact versions are pinned in `requirements.txt`.

## References

The course draws on the following foundational works:

- Olah, Cammarata, Schubert, et al. *Zoom In: An Introduction to Circuits.* Distill, 2020.
- Elhage, Nanda, Olsson, et al. *A Mathematical Framework for Transformer Circuits.* Anthropic, 2021.
- Olsson, Elhage, Nanda, et al. *In-context Learning and Induction Heads.* Anthropic, 2022.
- Elhage, Hume, Olsson, et al. *Toy Models of Superposition.* Anthropic, 2022.
- Bricken, Templeton, Batson, et al. *Towards Monosemanticity: Decomposing Language Models with Dictionary Learning.* Anthropic, 2023.
- Cunningham, Ewart, Riggs, et al. *Sparse Autoencoders Find Highly Interpretable Features in Language Models.* 2023.
- Gao, la Tour, Tillman, et al. *Scaling and Evaluating Sparse Autoencoders.* OpenAI, 2024.

## License

Released under the MIT License. See `LICENSE` for details.
