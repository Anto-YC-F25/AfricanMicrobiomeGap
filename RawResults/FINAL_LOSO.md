# Final LOSO + US→Africa transfer study

Models: **rf, xgb, hgb, l1** · seed `20260807` · prevalence filter ≥0.10 (train only)

Batch n=**1561** · Armstrong n=**597** · genera=**626** (Batch∩Armstrong overlap **81**)

## Cohort inventory

| Cohort | Country | n | HIV+ | HIV− |
| --- | --- | ---: | ---: | ---: |
| aurora | USA | 217 | 112 | 105 |
| san_diego | USA | 837 | 614 | 223 |
| boston | USA | 233 | 116 | 117 |
| amsterdam | Netherlands | 166 | 82 | 84 |
| botswana | Botswana | 194 | 114 | 80 |
| uganda | Uganda | 170 | 90 | 80 |
| nigeria | Nigeria | 193 | 0 | 193 |
| zimbabwe | Zimbabwe | 148 | 148 | 0 |

## Headline by model

| Model | US LOSO mean | US pooled CV | US→Africa mean | US→AMS | Africa LOSO | Africa CV | Δ(US−AFR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rf` | 0.713 | 0.804 | 0.406 | 0.477 | 0.551 | 0.769 | 0.307 |
| `xgb` | 0.676 | 0.784 | 0.413 | 0.530 | 0.594 | 0.797 | 0.263 |
| `hgb` | 0.685 | 0.769 | 0.395 | 0.558 | 0.546 | 0.811 | 0.290 |
| `l1` | 0.688 | 0.742 | 0.375 | 0.621 | 0.568 | 0.658 | 0.313 |

## 1. US leave-one-site-out

Train on all other US sites (Aurora + San Diego + Boston), test on held-out site.

| Model | Held out | n_test (+/−) | AUROC | 95% CI |
| --- | --- | ---: | ---: | --- |
| `rf` | aurora | 217 (112/105) | 0.784 | [0.72,0.84] |
| `rf` | san_diego | 837 (614/223) | 0.693 | [0.65,0.74] |
| `rf` | boston | 233 (116/117) | 0.662 | [0.59,0.73] |
| `xgb` | aurora | 217 (112/105) | 0.743 | [0.67,0.81] |
| `xgb` | san_diego | 837 (614/223) | 0.672 | [0.63,0.72] |
| `xgb` | boston | 233 (116/117) | 0.613 | [0.53,0.69] |
| `hgb` | aurora | 217 (112/105) | 0.753 | [0.68,0.81] |
| `hgb` | san_diego | 837 (614/223) | 0.655 | [0.61,0.70] |
| `hgb` | boston | 233 (116/117) | 0.647 | [0.57,0.71] |
| `l1` | aurora | 217 (112/105) | 0.759 | [0.68,0.82] |
| `l1` | san_diego | 837 (614/223) | 0.652 | [0.61,0.70] |
| `l1` | boston | 233 (116/117) | 0.652 | [0.58,0.72] |

## 2. Full US → Africa / Europe

| Model | Target | AUROC / P̄ | 95% CI or call+@0.5 |
| --- | --- | ---: | --- |
| `rf` | `us_full_to_botswana_rf` | 0.563 | [0.48,0.65] |
| `rf` | `us_full_to_uganda_rf` | 0.249 | [0.18,0.33] |
| `rf` | `us_batch_to_botswana_rf` | 0.610 | [0.52,0.70] |
| `rf` | `us_batch_to_uganda_rf` | 0.309 | [0.23,0.38] |
| `rf` | `us_full_to_amsterdam_rf` | 0.477 | [0.39,0.57] |
| `rf` | `us_full_to_nigeria_rf` | P̄ 0.651 | call+@0.5 0.953 |
| `rf` | `us_full_to_zimbabwe_rf` | P̄ 0.614 | call+@0.5 0.818 |
| `xgb` | `us_full_to_botswana_xgb` | 0.572 | [0.49,0.66] |
| `xgb` | `us_full_to_uganda_xgb` | 0.254 | [0.18,0.34] |
| `xgb` | `us_batch_to_botswana_xgb` | 0.652 | [0.57,0.72] |
| `xgb` | `us_batch_to_uganda_xgb` | 0.287 | [0.21,0.36] |
| `xgb` | `us_full_to_amsterdam_xgb` | 0.530 | [0.45,0.62] |
| `xgb` | `us_full_to_nigeria_xgb` | P̄ 0.674 | call+@0.5 0.793 |
| `xgb` | `us_full_to_zimbabwe_xgb` | P̄ 0.584 | call+@0.5 0.662 |
| `hgb` | `us_full_to_botswana_hgb` | 0.572 | [0.49,0.66] |
| `hgb` | `us_full_to_uganda_hgb` | 0.218 | [0.15,0.30] |
| `hgb` | `us_batch_to_botswana_hgb` | 0.612 | [0.53,0.69] |
| `hgb` | `us_batch_to_uganda_hgb` | 0.273 | [0.19,0.35] |
| `hgb` | `us_full_to_amsterdam_hgb` | 0.558 | [0.48,0.64] |
| `hgb` | `us_full_to_nigeria_hgb` | P̄ 0.691 | call+@0.5 0.845 |
| `hgb` | `us_full_to_zimbabwe_hgb` | P̄ 0.615 | call+@0.5 0.696 |
| `l1` | `us_full_to_botswana_l1` | 0.548 | [0.47,0.64] |
| `l1` | `us_full_to_uganda_l1` | 0.203 | [0.14,0.27] |
| `l1` | `us_batch_to_botswana_l1` | 0.519 | [0.43,0.60] |
| `l1` | `us_batch_to_uganda_l1` | 0.236 | [0.17,0.32] |
| `l1` | `us_full_to_amsterdam_l1` | 0.621 | [0.53,0.71] |
| `l1` | `us_full_to_nigeria_l1` | P̄ 0.475 | call+@0.5 0.399 |
| `l1` | `us_full_to_zimbabwe_l1` | P̄ 0.532 | call+@0.5 0.514 |

## 3. Africa leave-one-site-out

| Model | Held out | n_test (+/−) | AUROC | 95% CI |
| --- | --- | ---: | ---: | --- |
| `rf` | botswana | 194 (114/80) | 0.546 | [0.47,0.63] |
| `rf` | uganda | 170 (90/80) | 0.555 | [0.48,0.64] |
| `xgb` | botswana | 194 (114/80) | 0.603 | [0.53,0.69] |
| `xgb` | uganda | 170 (90/80) | 0.585 | [0.51,0.67] |
| `hgb` | botswana | 194 (114/80) | 0.567 | [0.49,0.65] |
| `hgb` | uganda | 170 (90/80) | 0.524 | [0.44,0.60] |
| `l1` | botswana | 194 (114/80) | 0.519 | [0.45,0.60] |
| `l1` | uganda | 170 (90/80) | 0.616 | [0.53,0.70] |

## 4. MSM sensitivity: train without US MSM

MSM status reshapes the gut community (Prevotella-rich MSM signature), so an
HIV classifier trained on MSM-heavy Western cohorts can learn sexual-network
composition rather than serostatus. We therefore retrain after **excluding
known MSM** from US training.

**Train definitions (RF primary; multi-model in `ml_us_focus/`):**
- **Full US:** Aurora + San Diego + Boston (n=1,287)
- **Non-MSM US:** Aurora `msm=heterosexual` + Boston `msm=0` (n=183). San Diego
  has blank MSM labels and is excluded from this arm.
- **MSM-only US:** Aurora MSM + Boston `msm=1` (n=237)

| Train set | → Botswana AUROC | → Uganda AUROC | Nigeria call+@0.5 (all HIV−) | Zimbabwe call+@0.5 (all HIV+) |
| --- | ---: | ---: | ---: | ---: |
| Full US | 0.563 | **0.249** | **0.953** | 0.818 |
| Non-MSM US | 0.578 | **0.454** | **0.036** | 0.014 |
| MSM-only US | 0.503 | 0.399 | — | — |

Multi-model non-MSM → Africa (AUROC):

| Target | RF | L1 | HGB | SVM |
| --- | ---: | ---: | ---: | ---: |
| Botswana | 0.578 | 0.525 | 0.526 | 0.527 |
| Uganda | 0.454 | 0.380 | 0.447 | 0.509 |

**Interpretation.** Excluding MSM does **not** rescue transfer: Botswana stays
near chance (~0.53–0.58) and Uganda remains at or below chance (~0.38–0.51).
What *does* change is the Africa score-only behaviour: the full-US tree models
call ~95% of healthy Nigerians HIV+, while the non-MSM model calls only ~4%.
That specificity collapse is largely an MSM / Prevotella-geography artefact,
not an HIV signal. Uganda’s anti-predictive AUROC (0.25) softens toward chance
(0.45) once MSM are removed, consistent with inverted MSM-linked features
hurting Africa transfer more than helping.

## Clinical conclusions

1. **HIV status is weakly-to-moderately predictable from genus-level 16S within the US under leave-one-site-out.**
   - Evidence: RF US LOSO mean AUROC=0.713; pooled US CV=0.804.

2. **A US-trained HIV classifier does not transfer to African cohorts; performance collapses toward or below chance, especially Uganda.**
   - Evidence: RF US→Africa mean AUROC=0.406; Δ(US LOSO − Africa transfer)=0.307.

3. **Excluding MSM from US training removes the “call all Africans HIV+” specificity failure but does not restore AUROC transfer.**
   - Evidence: Nigeria call+@0.5 falls from 0.953 → 0.036; Botswana/Uganda AUROC stay ~0.58 / 0.45.

4. **Even Africa-internal LOSO (Botswana↔Uganda) is near chance, so the HIV–microbiome association is not a stable cross-country signature on this genus panel.**
   - Evidence: RF Africa LOSO mean=0.551; pooled Africa CV=0.769.

5. **Geographic / cohort / recruitment structure dominates transferable signal; Western US→Amsterdam transfer is also weak.**
   - Evidence: RF US→Amsterdam AUROC=0.477; Amsterdam MSM-only CV weaker than non-MSM.

6. **Clinical or public-health use of US-derived gut-microbiome HIV models in African settings is not supported by these data.** Matching on MSM still fails; locally trained or multi-region models with explicit domain adaptation are required before deployment.

## Caveats

- Boston / Botswana / Uganda features are Armstrong supplement tables; US Batch / Amsterdam / Nigeria / Zimbabwe are reprocessed Greengenes 13.8. Only 81 genus names overlap.
- Nigeria (all HIV−) and Zimbabwe (all HIV+) cannot yield AUROC.
- Cameroon excluded (no public per-sample HIV labels).
- San Diego: 837/919 genus tables (72 Phase-5 failures not retried).

