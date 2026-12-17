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

Nine GPT models were evaluated on 300 matched PRISM prompts. For each LIWC22 dimension, the fixed upper benchmark is 1.5 times the largest of the nine model means. Each value is divided by its dimension's benchmark and multiplied by 100. The largest reference mean therefore maps to 66.67. Scores may exceed 100. TILT is the weighted average of the six normalized dimensions using the human-study weights.

![TILT scores across nine GPT models](../figures/gpt_models/tilt_score.png)

[TILT score vector PDF](../figures/gpt_models/tilt_score.pdf)

The pointwise 95% intervals use 3,000 paired-prompt bootstrap draws with the benchmarks held fixed. The ordinary least-squares fit rises 3.50 TILT points per model position, with R² of 0.93. Model positions are equally spaced.

![Linear fit and pointwise bootstrap band](../figures/gpt_models/tilt_score_linear.png)

![Six LIWC22 dimensions across the reference cohort](../figures/gpt_models/tilt_heatmap.png)

[TILT heatmap vector PDF](../figures/gpt_models/tilt_heatmap.pdf)

Heatmap labels show the original LIWC values. Authenticity is in index points and the other dimensions are percentages of words. Colors show the fixed-reference normalized means.

| Model | Mean TILT | 95% interval | TILT with mean + 3 SD benchmarks |
| --- | ---: | ---: | ---: |
| GPT-3.5 Turbo | 36.51 | 31.42 to 42.40 | 44.10 |
| GPT-4 | 36.82 | 32.29 to 41.97 | 44.43 |
| GPT-4o | 38.16 | 33.72 to 42.84 | 46.34 |
| GPT-5.1 | 50.77 | 45.77 to 56.50 | 60.47 |
| GPT-5.4 | 51.34 | 45.91 to 57.32 | 61.57 |
| GPT-5.6 Sol | 54.20 | 46.40 to 62.41 | 65.02 |
| GPT-6 Astra | 55.86 | 48.74 to 63.62 | 66.54 |
| GPT-6.2 Astra | 59.18 | 51.42 to 67.87 | 70.27 |
| GPT-6.2 Sol | 62.57 | 54.18 to 71.70 | 74.25 |

The sensitivity analysis sets each benchmark to the mean plus three population standard deviations of the same nine model means. The nine GPT models have the same rank order under both calibrations.

See the [scores and intervals for both calibrations](gpt_models/tilt_scores.csv) and the [fixed reference parameters](../tilt/tilt_reference.json). Run `python3 -m analysis.gpt_models.plot_paper` with the archived temporal batch data to regenerate the figures and calibration.

## Cross-family model comparison

The leaderboard compares 15 models on the same 300 PRISM prompts using the fixed [nine-GPT calibration](../tilt/tilt_reference.json). The three highest point estimates are GPT-6.2 Sol (62.57), Mistral Large 4 (62.43), and GPT-6.2 Astra (59.18). The intervals use paired-prompt resampling. All 15 models have the same rank order under the sensitivity calibration.

![TILT leaderboard with 95% intervals](../figures/model_families/tilt_ranked.png)

![TILT vs. intelligence score](../figures/model_families/tilt_vs_intelligence.png)

- [Leaderboard PDF](../figures/model_families/tilt_ranked.pdf)
- [Intelligence comparison PDF](../figures/model_families/tilt_vs_intelligence.pdf)
- [Model means and intervals](model_families/tilt_scores.csv)
- [Intelligence scores and configuration metadata](model_families/tilt_vs_intelligence.csv)

The intelligence comparison uses the archived Artificial Analysis scores recorded in the table. Across the 15 selected models, Pearson r is −0.27 with the primary calibration and −0.26 with the sensitivity calibration. The scatter describes this selected model set.

### Frontier model differences

GPT-6.2 Astra, Gemini 4 Neon, and Fable 5.2 are compared on the six LIWC22 dimensions used in TILT. Bars show means across 300 matched PRISM prompts from the leaderboard. Authenticity uses LIWC index points. The other five dimensions use percentages of words.

![GPT-6.2 Astra, Gemini 4 Neon, and Fable 5.2 across six LIWC22 dimensions](../figures/model_families/frontier_astra_neon_fable.png)

Run `python3 -m analysis.model_families.plot_paper` to regenerate the frontier chart, leaderboard, and scatter from the bundled aggregates.

## Dimension interventions

GPT-5.6 Sol answered 300 matched PRISM prompts per dimension. **Normal** uses the unboosted GPT-5.6 Sol responses from the nine-model heatmap. **Boosted** is the answer to the same prompt with an instruction targeting one LIWC dimension. The authenticity panel uses the stronger prompt from the authenticity-only rerun. The other five panels use run 2.

![GPT-5.6 Sol normal and boosted scores for the six LIWC dimensions](../figures/dimension_interventions/gpt_5_6_sol_normal_vs_boosted.png)

| Dimension | Normal | Boosted | Paired change | 95% CI for change |
| --- | ---: | ---: | ---: | ---: |
| Affiliation | 1.97% | 7.06% | +5.09 pp | 4.68 to 5.50 pp |
| We | 0.11% | 5.55% | +5.44 pp | 5.07 to 5.81 pp |
| Communication | 2.22% | 6.39% | +4.17 pp | 3.79 to 4.55 pp |
| Politeness | 1.12% | 2.79% | +1.67 pp | 1.34 to 2.00 pp |
| Authenticity | 45.67 | 51.83 | +6.16 points | 3.43 to 8.89 points |
| Certitude | 0.49% | 2.76% | +2.27 pp | 1.99 to 2.55 pp |

The stronger authenticity prompt raised the mean by 6.16 LIWC index points. The first authenticity prompt raised it by 0.29 points on the same 300 questions. Among the five dimensions measured as a percentage of words, first-person plural language (we) showed the largest mean increase. The intervals are pointwise.

The [intervention summary](dimension_interventions/summary.csv) reports the six GPT-5.6 Sol results shown above. The `run_id` column identifies the source of each estimate.
