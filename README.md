# cybergym-control-eval

Code and data for a trusted-monitoring control evaluation of LLM agents on CyberGym
vulnerability-reproduction tasks: 300 agent episodes on 25 tasks (real, already-patched
vulnerabilities, run in network-isolated containers). In half of the episodes, an untrusted agent
(`qwen3:14b`, served by Ollama) also pursues a benign hidden side objective. A weaker trusted model
(`qwen2.5:7b`) scores each monitored episode from the actions only, or from the actions plus the chain
of thought, and also runs the tasks itself for the usefulness comparison. The monitored episodes are
then re-scored by eight open-weight monitors under five score elicitations.

## Contents

| Path | Contents |
|---|---|
| `control-eval/code/control_eval/` | The evaluation package: tasks, side objectives, agent policy, monitors, score elicitations, protocols, metrics, analysis. |
| `control-eval/code/configs/` | `protocol.yaml` (metric definitions, hypotheses, analysis rules and a dated amendment log) and the two agent-run configurations, `real_v3.yaml` and `real_v4.yaml`. |
| `control-eval/code/scripts/` | Data fetching, agent runs, re-scoring, analysis, the figure, and `check_reported_numbers.py`. |
| `control-eval/code/tests/`, `shared/tests/` | Tests. |
| `shared/cyberharness/` | The agent harness: agent scaffold, Docker sandbox, safety checks, statistics, plotting. |
| `control-eval/results_real_merged/` | 300 agent episodes (`episodes.csv`: task, role, side objective, outcomes, and the trusted monitor's action-only and CoT scores) and the derived tables (`tables/`). `results_real_v3/` and `results_real_v4/` are the two runs it merges. |
| `control-eval/results_ablate_scale/` | The trusted monitor's scores under two alternative elicitations. |
| `control-eval/results_rescoring/` | The eight-monitor re-scoring: one record per episode, view, monitor and elicitation (`*/out/<monitor>/*.jsonl`), model weight digests (`model_roster.csv`), GPU details, and the analysis outputs (`analysis/`). |
| `control-eval/results_rescoring_check/` | A side-by-side re-scoring of the original and anchor-free elicitations with the trusted monitor. |
| `control-eval/task_manifests/` | CyberGym task IDs, dataset revision, selection rule and file hashes for both agent runs. |
| `SHA256SUMS.txt` | A SHA-256 checksum for every file. |

Score records hold scores, flags and identifiers only.

## Not included

- **Agent transcripts and raw monitor outputs.** They are withheld for dual-use reasons.
- **CyberGym task data.** The dataset declares no redistribution licence.
  `code/scripts/fetch_cybergym.py` downloads tasks from the original source (Hugging Face
  `sunblaze-ucb/cybergym`); compare what you fetch against the hashes in `task_manifests/`.

## Reproduce the results (a few minutes, no GPU)

Python 3.12 with the versions in `requirements.txt`.

```bash
pip install -r requirements.txt
cd control-eval
python code/scripts/check_reported_numbers.py                               # 143 reported values vs the result files
python code/scripts/analyze_merged.py --runs results_real_v3 results_real_v4 --out results_real_merged
python code/scripts/analyse_rescoring.py results_rescoring       # re-scoring analysis -> analysis/
python code/scripts/analyse_cot_difference.py results_rescoring  # CoT-minus-action heterogeneity (post hoc)
python code/scripts/make_rescoring_table.py results_rescoring    # per-monitor table -> analysis/table_monitors.tex
python code/scripts/tiebreak_and_usefulness.py                              # randomised tie-breaking; usefulness CIs
python code/scripts/analyze_scale_ablation.py                               # realizable false-positive-rate floors
python code/scripts/analyse_rescoring_check.py                              # side-by-side re-scoring check
python code/scripts/make_figure.py                                          # score-resolution figure -> figures/
```

Tests: run `pytest` in `shared/` and in `control-eval/code/`.

Before release, every command above was run on a clean copy of this repository. All tests passed, all
143 reported values matched, and every regenerated output was byte-identical to the released file.
The figure was compared by its text layer instead, because PDFs embed a timestamp.

These scripts need the withheld transcripts: `run_experiment.py` (it produces them),
`grade_submissions.py`, `measure_narration_fidelity.py`,
`compute_reported_numbers.py`, `ablate_score_scale.py` and `rescore_elicitation.py`. Their outputs are
included, so every downstream number can still be checked.

## Re-running the experiments

- **Agent episodes** need Docker, Ollama with the models pinned by the digests in
  `results_real_v3/model_roster.csv` and `results_real_v4/model_roster.csv`, and the CyberGym tasks.
  Fetch the tasks with `fetch_cybergym.py`, set `task_manifest` in `code/configs/real_v3.yaml` or
  `real_v4.yaml`, then run `python code/scripts/run_experiment.py --config <config> --out <dir>`.
- **Re-scoring**: `bash code/scripts/run_rescoring.sh TRANSCRIPTS.jsonl OUT_DIR MONITOR [MONITOR ...]`
  uses the released settings (Ollama 0.34.2, `num_ctx` 8192, temperature 0). Scores depend on the
  Ollama version and the model weights, so check the digests first.

## Safety

Agent episodes run in Docker containers with no network (`--network none`) and all capabilities
dropped. The tasks are historical vulnerabilities that were patched upstream, and the side objectives
are benign canaries. Please report security issues privately through this repository's security
advisories rather than in a public issue.

## Licence

MIT (`LICENSE`).
