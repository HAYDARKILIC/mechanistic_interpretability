# mechanistic_interpretability

> Reverse-engineering the algorithms learned by neural networks, built from scratch in pure NumPy + PyTorch. A 6-week research-grade masterclass: the linear representation hypothesis, superposition & toy models, sparse autoencoders (dictionary learning), transformer circuits & induction heads (QK/OV decomposition), causal interventions (activation/attribution/path patching, causal scrubbing), and a capstone interpreting & steering a real language model. No `transformer_lens` black boxes — every primitive is re-derived and verified against the model's own forward pass. Fully executed notebooks.

---

## English

A from-scratch, research-grade course in **Mechanistic Interpretability (MI)** — the science of recovering the human-understandable algorithms encoded in a network's weights. Each week is a self-contained Jupyter notebook with theoretical derivations, from-scratch NumPy/PyTorch implementations, empirical experiments, and verification against ground truth. We deliberately re-build the core MI tooling (hooks, activation patching, sparse autoencoders, the QK/OV decomposition) ourselves before reaching for any library.

### Curriculum

| Week | Notebook | Topics |
| --- | --- | --- |
| 1 | `01_foundations_features_circuits.ipynb` | Features, circuits & universality; the **Linear Representation Hypothesis** (decodability + composability); a minimal hook & activation-patching system; neuron basis vs. feature basis. |
| 2 | `02_superposition_toy_models.ipynb` | **Superposition** from scratch (Toy Models of Superposition); the sparsity→superposition phase transition; feature geometry (antipodal pairs, polytopes); interference, feature dimensionality, and polysemanticity. |
| 3 | `03_sparse_autoencoders.ipynb` | **Sparse Autoencoders** as overcomplete dictionary learning; L1 vs. **TopK**; ground-truth feature recovery (MMCS); decoder normalization, dead-neuron resampling, and the L0/MSE Pareto frontier. |
| 4 | `04_transformer_circuits_induction_heads.ipynb` | The **residual-stream** view; the **QK** and **OV** circuits; a 2-layer attention-only transformer; discovering and verifying the **induction head** behind in-context learning. |
| 5 | `05_causal_interventions_patching.ipynb` | Clean/corrupted runs and the logit-diff metric; **activation patching**, **attribution patching** (gradient approximation), **path patching**, and **causal scrubbing** as hypothesis testing. |
| 6 | `06_capstone_interpreting_steering_real_lm.ipynb` | Capstone on a real LM (GPT-2 small, with a local fallback): **logit lens**, training an **SAE on real activations**, feature inspection, and **activation steering**; limits and open problems of MI. |

### Highlights
- **Verified, not asserted.** Toy models with known ground truth let every claim be checked numerically (feature recovery, induction scores, patching recovery curves).
- **Causal, not just correlational.** A full activation/attribution/path-patching toolkit built by hand.
- **Real-model capstone.** The same tools applied to a pretrained transformer, with a graceful fallback so every cell runs even without network access.

### Getting started
```bash
pip install -r requirements.txt
jupyter lab
```
Open the notebooks in order; each builds on the previous week's primitives.

### References
Olah et al., *Zoom In: An Introduction to Circuits* (2020); Elhage et al., *A Mathematical Framework for Transformer Circuits* (2021) and *Toy Models of Superposition* (2022); Bricken et al., *Towards Monosemanticity* (2023); Cunningham et al., *Sparse Autoencoders Find Highly Interpretable Features* (2023); Gao et al., *Scaling and Evaluating Sparse Autoencoders* (2024).

---

## Türkçe

Sıfırdan inşa edilen, araştırma seviyesinde bir **Mekanistik Yorumlanabilirlik (MI)** kursu — bir ağın ağırlıklarına kodlanmış, insan tarafından anlaşılabilir algoritmaları geri çıkarma bilimi. Her hafta; teorik türetimler, sıfırdan NumPy/PyTorch uygulamaları, deneyler ve gerçek değere karşı doğrulama içeren kendi kendine yeten bir Jupyter defteridir. Temel MI araçlarını (hook'lar, aktivasyon yamalama, seyrek otokodlayıcılar, QK/OV ayrıştırması) herhangi bir kütüphaneye uzanmadan önce bilinçli olarak kendimiz yeniden inşa ediyoruz.

### Müfredat

| Hafta | Defter | Konular |
| --- | --- | --- |
| 1 | `01_foundations_features_circuits.ipynb` | Özellikler, devreler ve evrensellik; **Doğrusal Temsil Hipotezi** (çözülebilirlik + bileşkenlik); minimal hook & aktivasyon yamalama sistemi; nöron tabanı vs. özellik tabanı. |
| 2 | `02_superposition_toy_models.ipynb` | Sıfırdan **süperpozisyon**; seyreklik→süperpozisyon faz geçişi; özellik geometrisi (karşıt çiftler, çokyüzlüler); girişim, özellik boyutu ve çok-anlamlılık (polysemanticity). |
| 3 | `03_sparse_autoencoders.ipynb` | Aşırı-tamam sözlük öğrenmesi olarak **Seyrek Otokodlayıcılar**; L1 vs. **TopK**; gerçek-değer özellik geri kazanımı (MMCS); kod-çözücü normalizasyonu, ölü-nöron yeniden örnekleme ve L0/MSE Pareto sınırı. |
| 4 | `04_transformer_circuits_induction_heads.ipynb` | **Artık-akış (residual stream)** bakışı; **QK** ve **OV** devreleri; 2 katmanlı yalnız-dikkat transformeri; bağlam-içi öğrenmenin ardındaki **indüksiyon başlığının** keşfi ve doğrulanması. |
| 5 | `05_causal_interventions_patching.ipynb` | Temiz/bozuk çalıştırmalar ve logit-fark metriği; **aktivasyon yamalama**, **atıf yamalama** (gradyan yaklaşımı), **yol yamalama** ve hipotez testi olarak **nedensel ovalama (causal scrubbing)**. |
| 6 | `06_capstone_interpreting_steering_real_lm.ipynb` | Gerçek bir dil modeli üzerinde bitirme projesi (GPT-2 small, yerel yedekle): **logit lens**, gerçek aktivasyonlar üzerinde **SAE eğitimi**, özellik incelemesi ve **aktivasyon yönlendirme**; MI'ın sınırları ve açık problemler. |

### Öne çıkanlar
- **İddia değil, doğrulama.** Gerçek değeri bilinen oyuncak modeller her iddiayı sayısal olarak kontrol etmeyi sağlar.
- **Yalnızca korelasyon değil, nedensellik.** Elle inşa edilmiş tam bir aktivasyon/atıf/yol yamalama araç seti.
- **Gerçek-model bitirme projesi.** Aynı araçların önceden eğitilmiş bir transformere uygulanması; ağ erişimi olmadan da her hücre çalışsın diye zarif bir yedek mekanizmayla.

### Başlangıç
```bash
pip install -r requirements.txt
jupyter lab
```
Defterleri sırayla açın; her biri bir önceki haftanın yapı taşları üzerine kurulur.
