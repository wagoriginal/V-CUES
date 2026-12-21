# V-CUES Open Source

This repository contains the open-source runtime and analysis code for "V-CUES: Improving Multimodal Search Agents by Centering Visual-Cue
Utilization via Experience and Skills".

## Repository structure

- `eval/v_cues/`: main runtime package
- `eval/run_eval.sh`: evaluation entry script
- `eval/run_online_adapt_experience_v1.sh`: online adaptation entry script
- `eval/motivation_analysis_run_eval.py`: motivation-analysis pipeline over saved trajectories
- `eval/visual_cue_awareness_probe.py`: visual-cue awareness probe over saved trajectories
- `.env.template`: environment-variable template for model and tool credentials
- `requirements.txt`: Python dependencies

## Setup

We recommend using a fresh conda environment.

```bash
conda create -n v-cues python=3.11 -y
conda activate v-cues
pip install -r requirements.txt
```

All commands below assume you run them from the repository root.

## Environment variables

Copy the template and fill in your credentials:

```bash
cp .env.template .env
```

The main variable groups are:

- reasoning model: used by the actor and mentor runtime
- verifier model: used for LLM-as-judge scoring
- experience model: optional model for experience mining and revision
- motivation analysis model: optional dedicated model endpoint for `eval/motivation_analysis_run_eval.py`
- external tool keys: required for `web_search`, `image_search`, and `visit`

At minimum, evaluation requires these variables:

- `REASONING_MODEL_NAME`
- `REASONING_API_KEY`
- `REASONING_END_POINT`
- `VERIFIER_MODEL_NAME`
- `VERIFIER_API_KEY`
- `VERIFIER_END_POINT`

If you enable tool use, also fill in the external tool keys referenced in `.env.template`.

For `eval/motivation_analysis_run_eval.py`, you can optionally set a dedicated endpoint with:

- `MOTIVATION_ANALYSIS_MODEL_NAME`
- `MOTIVATION_ANALYSIS_API_KEY`
- `MOTIVATION_ANALYSIS_END_POINT`

If these are unset, the script falls back to the verifier model variables.

## Data layout

This repository does not include benchmark data. The default scripts expect the following local layout:

```text
benchmark/MMSearchPlus/
  train.json
  test.json
  images/
```

If your data lives elsewhere, override the corresponding script variables when launching a run.

## Evaluation

Run the default full-method evaluation script:

```bash
bash eval/run_eval.sh
```

By default, this script:

- loads environment variables from `.env` if present
- uses `benchmark/MMSearchPlus/train.json`
- uses `memory_bank/default_skill/SKILL.md`
- uses `memory_bank/default_experience` as the default experience library directory
- evaluates `mentor_e`, the full `v-cues` method (`skill + experience`)
- writes outputs under `output/`

### Common overrides

Run only direct and tool-enabled baselines:

```bash
ARMS=direct,with_tools bash eval/run_eval.sh
```

Run on a different split:

```bash
DATA_PATH=benchmark/MMSearchPlus/test.json bash eval/run_eval.sh
```

Use a different skill file:

```bash
SKILL_MD=memory_bank/default_skill/SKILL.md bash eval/run_eval.sh
```

Change sampling or worker settings:

```bash
TEMPERATURE=0.6 TOP_P=1.0 ROLLOUTS=2 WORKERS=4 bash eval/run_eval.sh
```

### Using the `mentor_e` arm

The default `run_eval.sh` configuration already targets `mentor_e` and uses `memory_bank/default_experience` as the default experience library. Override it like this when needed:

```bash
E_LIBRARY_DIR=/path/to/E_lib bash eval/run_eval.sh
```

Optional related overrides:

```bash
E_TOP_K=3 E_LIBRARY_DIR=/path/to/E_lib bash eval/run_eval.sh
```

## Online adaptation

Run the benchmark-local online adaptation loop:

```bash
bash eval/run_online_adapt_experience_v1.sh
```

By default, this script:

- reads training samples from `benchmark/MMSearchPlus/train.json`
- uses `memory_bank/default_skill/SKILL.md` as the initial skill
- writes run artifacts under `output/`
- publishes the final adapted skill to `memory_bank/experience_<bench>_<stamp>/SKILL.md`

### Common overrides

Limit the number of training samples:

```bash
MAX_SAMPLES=100 bash eval/run_online_adapt_experience_v1.sh
```

Set the benchmark name and actor model explicitly:

```bash
BENCH=mmsp MODEL_NAME=<your-model> bash eval/run_online_adapt_experience_v1.sh
```

Control refresh cadence and retrieval size:

```bash
REFRESH_EVERY=25 TOP_K=3 bash eval/run_online_adapt_experience_v1.sh
```

Cap the number of retained experience items:

```bash
EXPERIENCE_MAX_ITEMS=200 bash eval/run_online_adapt_experience_v1.sh
```

## Analysis scripts

These scripts operate on previously saved rollout directories, typically under `output/`.

### Motivation analysis

```bash
python eval/motivation_analysis_run_eval.py
```

Optional inputs are controlled through environment variables such as:

- `MOTIVATION_BASE_DIR`
- `MOTIVATION_CACHE_DIR`
- `MOTIVATION_ANALYSIS_MODEL_NAME`
- `MOTIVATION_ANALYSIS_API_KEY`
- `MOTIVATION_ANALYSIS_END_POINT`

If the dedicated motivation-analysis variables are unset, the script falls back to the verifier model variables.

### Visual-cue awareness probe

```bash
python eval/visual_cue_awareness_probe.py
```

Optional inputs are controlled through environment variables such as:

- `AWARENESS_BASE_DIR`
- `AWARENESS_BENCHMARK_JSON`
- `AWARENESS_IMAGE_FOLDER`
- `AWARENESS_CACHE_DIR`
- `AWARENESS_OUTPUT_DIR`
- `AWARENESS_PROBE_MODEL`
- `AWARENESS_JUDGE_MODEL`
- `AWARENESS_JUDGE_API_KEY`
- `AWARENESS_JUDGE_END_POINT`

If the dedicated awareness-judge variables are unset, the script falls back to the motivation-analysis model variables, then to the verifier model variables.

## Output directories

The repository intentionally keeps generated artifacts outside version control.

Typical outputs include:

- `output/`: evaluation runs, rollout traces, summaries, and adaptation logs
- `memory_bank/experience_<bench>_<stamp>/`: adapted skill snapshots
- local cache directories created by analysis scripts
