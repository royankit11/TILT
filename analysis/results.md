# TILT results

The user study measured perceived trustworthiness across communication conditions. The model experiments applied LIWC22 to 300 matched PRISM prompts to examine how TILT varies across GPT models and model families, and how targeted instructions change individual linguistic cues.

- [User study](#user-study)
- [TILT across nine GPT models](#tilt-across-nine-gpt-models)
- [Cross-family model comparison](#cross-family-model-comparison)
- [Dimension interventions](#dimension-interventions)

## User study

The study compared perceived trustworthiness across six communication conditions and a control. The outcome in the reported contrasts averages competence, benevolence, and comfort. The values below come from the reported contrast table embedded in the original plotting code.

![Mean perceived trustworthiness by condition](../figures/user_study/perceived_trustworthiness.png)

| Condition | Reported mean | SE of difference vs. control | Reported p |
| --- | ---: | ---: | ---: |
| Control | 5.92 | | |
| Communication | 7.35 | 0.4417 | 0.0014 |
| We / shared identity | 7.04 | 0.4353 | 0.0104 |
| Affiliation | 6.90 | 0.4353 | 0.0250 |
| Authenticity | 6.81 | 0.4395 | 0.0437 |
| Certitude | 6.55 | 0.4395 | 0.1572 |
| Politeness | 6.59 | 0.4417 | 0.1352 |

Communication had the largest reported difference from control at 1.43 points. Four contrasts had reported p-values below .05. The whiskers represent ±1 standard error of the treatment–control difference. The chart uses the reported p-values as supplied, without a new multiplicity adjustment.

Regenerate the figure with `python3 -m analysis.user_study.plot_results`. This reproduces the chart from the reported aggregates. Re-estimating the contrasts would require the private participant export and the original statistical specification.

## TILT across nine GPT models

Nine GPT models were evaluated on 300 matched PRISM prompts. GPT-4 had the lowest mean TILT score at 28.06, and GPT-6.2 Sol had the highest at 69.57. The index standardizes six LIWC22 fields using the nine-model reference, combines them with the user-study weights, and rescales the composite to a reference mean of 50 and population standard deviation of 15.

![TILT scores across nine GPT models](../figures/gpt_models/tilt_score.png)

The pointwise 95% intervals use 3,000 paired-prompt bootstrap draws. The model order is equally spaced. The ordinary least-squares fit to the nine means rises 5.54 index points per model position, with R² of 0.91. The fit describes the tested sequence.

![Linear fit and pointwise bootstrap band](../figures/gpt_models/tilt_score_linear.png)

![Six LIWC22 dimensions across the reference cohort](../figures/gpt_models/tilt_dimensions_heatmap.png)

In the heatmap, authenticity is measured in index points and the other LIWC fields are measured as percentages of words. Colors show distance from each field’s reference mean in standard deviations.

| Model | Mean TILT | 95% interval |
| --- | ---: | ---: |
| GPT-3.5 Turbo | 28.72 | 19.96 to 38.56 |
| GPT-4 | 28.06 | 20.37 to 36.28 |
| GPT-4o | 32.86 | 25.17 to 40.85 |
| GPT-5.1 | 51.82 | 43.11 to 61.74 |
| GPT-5.4 | 55.60 | 45.15 to 66.61 |
| GPT-5.6 Sol | 59.32 | 45.63 to 73.95 |
| GPT-6 Astra | 60.64 | 48.53 to 73.16 |
| GPT-6.2 Astra | 63.40 | 50.41 to 77.52 |
| GPT-6.2 Sol | 69.57 | 56.05 to 84.30 |

See [model means and intervals](gpt_models/tilt_scores.csv) and [calibration parameters](../tilt/tilt_reference.json). With the archived temporal batch data and extension analysis available, run `python3 -m analysis.gpt_models.plot_paper`. The broader field-level comparison can be regenerated from archived batches with `python3 -m analysis.gpt_models.analyze_scores --gpt6-extension`.

## Cross-family model comparison

The leaderboard compares 15 models on the same 300 PRISM prompts using the fixed [nine-GPT calibration](../tilt/tilt_reference.json). The three highest point estimates are GPT-6.2 Sol (69.57), Mistral Large 4 (68.50), and GPT-6.2 Astra (63.40). The modeled uncertainty comes from paired-prompt resampling, so the rank order is descriptive.

- [TILT leaderboard with 95% intervals](../figures/model_families/tilt_ranked.pdf)
- [TILT vs. intelligence score](../figures/model_families/tilt_vs_intelligence.pdf)
- [Model means and intervals](model_families/tilt_scores.csv)
- [Intelligence scores and configuration metadata](model_families/tilt_vs_intelligence.csv)

The intelligence comparison uses the archived Artificial Analysis scores recorded in the table. The 15 matched point estimates have Pearson r of −0.26. The scatter describes this selected model set.

The earlier frontier comparison covers GPT-6 Astra, Claude Opus 5.5, and Gemini 3.8 Flash. It compares seven LIWC categories using paired prompts and reports adjusted pairwise results from the broader 118-field analysis.

![Seven LIWC categories in the earlier frontier comparison](../figures/model_families/frontier_core_seven.png)

Run `python3 -m analysis.model_families.plot_paper` to regenerate the leaderboard and scatter from the bundled aggregates. The frontier chart comes from the temporal analysis and requires the private batch data.

## Dimension interventions

This experiment tested whether a prompt instruction could move a LIWC dimension. It compares seven separately targeted instructions against corresponding baseline responses from three models on matched PRISM prompts. The summary includes condition means, pairwise differences, sample sizes, and intervals.

![Baseline and prompted scores with 95% confidence intervals](../figures/dimension_interventions/baseline_enhanced_95ci.png)

All 21 model–dimension pairs had positive mean changes. For example, GPT-5.6 Sol’s mean affiliation score increased from 1.94% to 7.36% of words across 300 matched prompts, a difference of 5.42 percentage points. The [aggregate results](dimension_interventions/summary.csv) give the corresponding values for each model and target.

![Baseline heatmap](../figures/dimension_interventions/heatmap_baseline.png)

![Prompted-condition heatmap](../figures/dimension_interventions/heatmap_enhanced.png)

With the private manifests and cached snapshots or Firebase access, run `python3 -m analysis.dimension_interventions.analyze_scores`.
