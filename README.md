# TILT

TILT measures linguistic cues associated with perceived trustworthiness in model responses. It combines six LIWC22 dimensions with user-study weights and compares model scores against a fixed nine-model reference.

[**Results, methods, and figures**](analysis/results.md)

## Setup

Use Python 3.10 or later. From the repository root, install the dependencies and run the offline tests.

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover
```

For data collection, export credentials for the selected provider. See [.env.example](.env.example) for common settings. Scoring requires a licensed local LIWC22 installation. Set `LIWC_CLI` if its executable is outside the default macOS location. The Firebase workflows use Application Default Credentials or a private credential file specified by `GOOGLE_APPLICATION_CREDENTIALS`.

## Model workflows

Run the modules from the repository root. Pass `--help` to see supported models and options.

| Module | Purpose |
| --- | --- |
| `model_calling.leaderboard_direct` | `plan` or `collect` individual API responses. The `score` action runs LIWC on collected or downloaded replies. |
| `model_calling.leaderboard_batches` | `submit` a provider batch or `download` a completed batch using its saved ID. Downloaded replies use the same format as direct replies. |
| `model_calling.gpt_batches` | Prepare, submit, or collect batches for the historical GPT comparison. |
| `model_calling.dimension_batches` | Run the targeted-dimension intervention batches. |
| `analysis.model_families.summarize_tilt` | Compute leaderboard TILT scores from saved LIWC scores. |

`model_calling/batch_api.py` provides shared submission functions used by the batch commands. The TILT formula and calibration are in [tilt/index.py](tilt/index.py) and [tilt/tilt_reference.json](tilt/tilt_reference.json).

## Private research data

Set `TILT_PRIVATE_ROOT` to an absolute path outside the checkout. The default is `~/.local/share/tilt`. The workflow reads prompts from `inputs/prism_queries_300.json` under that path and stores requests, raw responses, and LIWC caches under `batches/` there. Analysis commands write generated files under `outputs/` in the same private directory. To replay archived runs, use the private archive inventory to restore files under their original relative paths, mapping the original `analysis/` outputs to `outputs/`.

The repository includes aggregate results, calibration parameters, and selected figures. Participant-level survey records, provider batch files, and credentials belong in private storage.
