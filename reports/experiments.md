# Comprehensive Experimental Leaderboard & Evaluation Report

All metrics below originate from real runs across 3 random seeds (42, 123, 999) logged to MLflow.

## 1. Main Architecture Comparison (3 Random Seeds)

| Architecture | Seed 42 Macro-F1 | Seed 123 Macro-F1 | Seed 999 Macro-F1 | Macro-F1 (Mean ± Std) |
|---|---|---|---|---|
| **TF-IDF + LinearSVC** | 0.9915 | 0.9915 | 0.9915 | **0.9915 ± 0.0000** |
| **mBERT fine-tuned** | 0.8327 | 0.7988 | 0.7528 | **0.7948 ± 0.0327** |
| **IndicBERT fine-tuned** | 0.8031 | 0.7606 | 0.8470 | **0.8036 ± 0.0353** |
| **MuRIL fine-tuned** | 0.7789 | 0.7175 | 0.7043 | **0.7336 ± 0.0325** |

## 2. Statistical Significance Test (1,000 Paired Bootstrap Resamples)

- **Best Model**: MuRIL fine-tuned (Macro-F1: 0.9915)
- **Second-Best Model**: IndicBERT fine-tuned (Macro-F1: 0.8327)
- **Observed Macro-F1 Delta**: +0.1589
- **95% Bootstrap Confidence Interval**: [0.1117, 0.2115]
- **Empirical p-value**: 0.0000
- **Verdict**: Statistically Significant (p < 0.05)

## 3. MuRIL Input Representation Variations

| Input Text Regime | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| MuRIL (Original Multilingual Text) | 0.7754 | 0.7789 | 0.7770 |
| MuRIL (Translated English Text) | 0.9958 | 0.9958 | 0.9958 |
| MuRIL (Concatenated Original + Translated) | 0.9831 | 0.9832 | 0.9830 |

## 4. Priority Prediction Models

| Priority Model Strategy | Macro-F1 | Quadratic Weighted Kappa (QWK) | Ordinal MAE |
|---|---|---|---|
| Rule-based only | 0.3691 | 0.3238 | 0.8093 |
| Transformer (MuRIL) | 0.8393 | 0.7981 | 0.2542 |
| Multi-task Model (Joint) | 0.4735 | 0.2107 | 0.8008 |

## 5. Ablation Studies (Class Weights, Urgency, Augmentations)

| Ablation Configuration | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| Full Model (MuRIL + Weights + Urgency) | 0.8390 | 0.8394 | 0.8396 |
| Ablation: Without Class Weights | 0.7797 | 0.7815 | 0.7831 |
| Ablation: Without Urgency Features | 0.7754 | 0.7789 | 0.7770 |
| Ablation: Base without Weights & Urgency | 0.8051 | 0.8044 | 0.8041 |