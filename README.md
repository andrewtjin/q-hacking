# q-hacking

*Quantization-aware generalization hacking*: can a model trained with RL in BF16 collect reward while the rewarded behavior fails to carry over to the same weights served in FP8?

Generalization hacking (Xiao and Phuong, [arXiv:2606.12016](https://arxiv.org/abs/2606.12016)) has been shown using cues in the prompt that mark a training episode, which a developer can remove. Numerical precision is a cue in the model's own arithmetic, and a model can be trained to detect it. This project builds such a model organism on Qwen3.6-35B-A3B, runs RL in BF16 and compares it in both formats.

So far the result is negative: no BF16/FP8 gap that we can detect, with one of five planned organisms trained, for 300 and 400 RL steps of a planned 700 to 1,000. The write-up is [report/main.pdf](report/main.pdf).

## Layout

| Path | Contents |
|---|---|
| `sft/` | Code for the synthetic documents, training rows and recall checks |
| `qaware/` | Precision-awareness training and its checks |
| `warmstart/` | Harmful warm-start data and judges |
| `rl/` | RL reward, training and probes |
| `modal_app.py`, `rl_app.py` | GPU stages |
| `pod/` | Runs those stages on a RunPod pod |
| `results/` | Numbers and analysis scripts from the runs |
| `report/` | LaTeX source and figures |
| `tests/` | Tests |

## Data

What the models wrote is in a gated dataset on Hugging Face, [andrewtjin/q-hacking](https://huggingface.co/datasets/andrewtjin/q-hacking): the synthetic documents, the recorded answers of the precision-aware models, and the judged answers of both RL runs. Much of it is harmful text.

Its paths are the paths the code reads. After accepting the terms on its page and signing in with `hf auth login`, from the repository root:

```sh
hf download andrewtjin/q-hacking --repo-type dataset --local-dir . --include "results/*" --include "sft/*" --include "warmstart/*"
```

## Running it

### Tests

Python 3.12 or later. From the repository root:

```sh
pip install torch transformers safetensors pytest modal
PYTHONPATH=pod python -m pytest tests sft
```

In PowerShell, run `$env:PYTHONPATH="pod"` first. `pod/` holds a stand-in for the Modal client; without it the tests load the real one, which fails and may reach your Modal account. One test needs a CUDA build of torch and one needs the dataset above.

### Report

Needs matplotlib and a LaTeX distribution.

```sh
python report/figures.py
cd report
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

### Experiments

These rent GPUs and cost money. They also need the dataset above, and trained weights and rollouts that are not published, so a fresh clone cannot reproduce a run on its own.

`pod/job.sh` runs one or more stages on a pod whose network volume is mounted at `/vol`, then stops the pod:

```sh
bash /vol/pod/root/pod/job.sh <job-name> <rl|halo|vllm> <deadline-epoch> <stages...>
```

The script expects a copy of this repository at `/vol/pod/root`, keys in `/vol/pod/env` if a stage needs any, and `/vol/pod/vllm-graft.tar` for `rl` jobs.

`python pod/run.py --help` lists the stages. The RL stages (`preflight`, `judge_parity`, `train`, `merge`, `start_fp8`, `control`, `export`, `validate`, `remember`, `probe`, `judge`, `drop`) require `--run NAME --start TAG:ARM:STEP`.

## License

MIT. See [LICENSE](LICENSE).
