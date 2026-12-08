# TILT

TILT measures linguistic cues associated with perceived trustworthiness in large language model responses. It combines six LIWC22 measures using weights from a user study and places model scores on a common scale calibrated against nine GPT models.

The [results report](analysis/results.md) presents the user study, the comparison across GPT generations, a cross-family leaderboard, and an experiment testing whether targeted instructions change specific linguistic cues. The model experiments use 300 matched PRISM prompts.

## What’s in this repository

| Directory | Contents |
| --- | --- |
| [`model_calling/`](model_calling/) | Sample PRISM prompts, collect responses with direct API calls or provider batches, and run the GPT and targeted-instruction experiments. |
| [`tilt/`](tilt/) | Run LIWC22 on model responses and compute TILT using the [fixed calibration](tilt/tilt_reference.json). |
| [`analysis/`](analysis/) | Summarize scores, compare models and conditions, and regenerate charts. Includes the results report and aggregate tables. |
| [`figures/`](figures/) | Selected figures organized by experiment. |
| [`tests/`](tests/) | Offline tests for batch handling, LIWC scoring, and statistical analysis. |

## Running the code

From the repository root, install the dependencies and run the tests.

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover
```

The user-study and leaderboard plots can be regenerated from the included aggregates with `python3 -m analysis.user_study.plot_results` and `python3 -m analysis.model_families.plot_paper`.

New data collection requires API credentials for the selected provider. Scoring new responses requires a licensed LIWC22 installation. Set `LIWC_CLI` if the executable is outside the default macOS location. Set `TILT_PRIVATE_ROOT` to keep local research inputs and generated outputs outside the checkout. It defaults to `~/.local/share/tilt`, with the prompt sample expected at `inputs/prism_queries_300.json` under that directory. Full reruns require the original batch data and LIWC outputs. This repository shares aggregate results and figures.
