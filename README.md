# Commonsense Validation and Explanation with LoRA

CS4765/6765 NLP project, University of New Brunswick, Fall 2026.
Team: Akinbobola Akin, Faridah Okejimi, Oluwasegun Isaac Adejuwon.

We fine-tune Qwen3-0.6B with LoRA on SemEval-2020 Task 4 (ComVE) and compare it with a random baseline, zero-shot and few-shot prompting, and a fully fine-tuned RoBERTa-base. The report explains the methods. `peft` is not on the course VM, so `src/lora.py` implements LoRA from scratch.

## How to run

On the course NLP VM, from this folder:

```
source nlpfall2026venv/bin/activate
python run_all.py --tag check
```

The run takes about 35 minutes and downloads Qwen3-0.6B (1.5 GB) and RoBERTa-base the first time. Close the browser first, because the VM slows down when memory runs short. The results are saved to `results/results_check.json`, so our reported run stays untouched.

To check that every stage works first, run `python run_all.py --quick` (about 8 minutes, scores not meaningful).

## Expected results

Accuracy (%) on 400 test questions per subtask, from `results/results.json`:

| Method | Subtask A | Subtask B |
|---|---|---|
| Random baseline | 53.3 | 30.8 |
| Zero-shot prompting | 46.8 | 39.8 |
| Few-shot prompting | 49.8 | 54.3 |
| **LoRA (400 training examples)** | **86.8** | **79.5** |
| RoBERTa-base (2,000 training examples) | 87.8 | 76.8 |

Every random choice uses a fixed seed, so a rerun gives the same Qwen3 scores. `results/` also holds an earlier, smaller run and the console logs.

## Structure

```
run_all.py          runs every method on both subtasks and prints the results table
src/config.py       all sample sizes and training settings
src/lora.py         LoRA written from scratch
src/scoring.py      letter scoring, shared by evaluation and training
src/                data loading, prompts, training loops, baselines
data/               official ComVE files, unchanged (CC BY-SA 4.0)
results/            outputs and logs
```

Outside the VM, install the same versions with `pip install -r requirements.txt` in a Python 3.12 environment. Run `python run_all.py --help` for other options, such as the dev split or a subset of methods.
