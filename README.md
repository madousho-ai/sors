# SORS

**State-conditioned Option Ranking System**

[![License: MIT](https://img.shields.io/badge/license-MIT-0a0a0a.svg?style=for-the-badge&labelColor=000000)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

Given a state, a set of questions and options defined by the caller, SORS returns a probability distribution over those options and nothing else.

**Model:** [🤗 SakuraYuyuko/Sors-2B](https://huggingface.co/SakuraYuyuko/Sors-2B)

![SORS architecture](docs/sors-architecture.svg)

SORS scores every option on its own. For each question it builds one branch per option: the shared prefix (state, then question) followed by
`Option: <|D1|> <option text>` and `Answer:`. The prefix is encoded once and reused by every branch, so a menu costs one pass over the state
plus a short suffix per option. The fully fine-tuned Qwen3.5 backbone reads each branch causally, and a scalar head on its final hidden state at
`Answer:` gives that option's score. A softmax over the question's own options turns the scores into probabilities. The caller chooses the option
names and how many there are, up to 255 per menu; a new set of options needs no retraining.

Because no branch sees another option, reordering the menu only reorders the scores, and an option's score does not depend on what else is on
the menu. The scalar head reads the normalised final hidden state and trains with the backbone from the first step on the softmax over each
question's menu. Ambiguous questions train toward a probability distribution instead of a single answer, half the questions hide option
descriptions, and half the menus add a "none of these" option.

## Benchmarks

Sors-2B is trained only on our own synthetic dataset, synth-intents-v6.2 (to be open-sourced once it is cleaned up): 71,684 questions in 34
domains, English and Chinese, each seen once (1,056 steps at batch 72; see [DATASETS.md](DATASETS.md)). It is synth-intents-v6 (56,990 questions
chosen family by family from the 516,464 of synth-intents-v5.25) plus 8,000 intent menus of 30 or more options (synth-intents-v6.1, trained but
never released on its own) and 6,694 program-written yes/no questions on single checkable facts in e-mails, ops records and orders. None of the
evaluation sets below take part in training. We wrote the synthetic data from scratch and it contains no content from existing datasets. We
compared the training material (45,305 distinct texts) against every evaluation set below: no text is identical after normalisation; a run of 8
consecutive words (at least three of them words) is shared by no MASSIVE or public JevBench item, 3 of Banking77's 3,080 items and 4 of BoolQ's
3,270, all of them everyday phrases or lists such as "I don't want to be charged for" or a list of public holidays.

| Benchmark | Questions | [Sors-2B](https://huggingface.co/SakuraYuyuko/Sors-2B) v6.2 | previous v6 (2026-11-18) |
|---|---:|---:|---:|
| Banking77 | 3,080 | 69.6 | 67.5 |
| Banking77 + descriptions | 3,080 | 81.3 | 79.0 |
| MASSIVE | 2,974 | 73.0 | 71.9 |
| MASSIVE + descriptions | 2,974 | 82.3 | 81.9 |
| BoolQ | 3,270 | 84.3 | 84.9 |
| CLINC150 in-scope, out-of-scope row removed | 1,000 | 74.3 | 56.8 |
| CLINC150 out-of-scope detection, AUROC | 2,000 | 0.913 | 0.803 |
| PhishNChips: sender and link domains differ (accuracy) | 2,000 | 91.9 | 74.4 |
| PhishNChips: free webmail sender (accuracy) | 2,000 | 97.8 | 62.3 |
| Public JevBench easy | 48 | 100.0 | 100.0 |
| Public JevBench original | 72 | 90.3 | 97.2 |
| Public JevBench hard | 111 | 77.5 | 71.2 |
| Public JevBench overall | 231 | 86.1 | 85.3 |
| Decision Index 0.3, public index | 140,620 | 29.00 | 27.68 |

Numbers are accuracy (%), except the AUROC and the Decision Index public index.

- **Banking77 and MASSIVE are answered against the full intent menu.** Every Banking77 question shows all 77 intents and every MASSIVE question shows all 60;
  no retriever or other model narrows them to a top-K shortlist first. "+ descriptions" adds a one-line description after each intent name.
- CLINC150 is measured on 1,000 out-of-scope and 1,000 in-scope test items. How often the out-of-scope row wins depends on a bias no training example anchors, which moves by several points between seeds, so the table reports in-scope accuracy with that row removed and the AUROC of P(out of scope). On the full test set with the row present, in-scope accuracy is 67.6 and out-of-scope 82.7 (v6: 55.2 and 31.8).
- The PhishNChips rows are single facts from the Decision Index's 2,000 PhishNChips e-mails, with the truth computed from the `from` and `link_url` fields; false-positive rates fell from 38.2 to 3.0 and from 6.4 to 1.6. The combined "is this phishing?" question improves less (accuracy 55.3 to 61.3): ask for the individual facts and combine them yourself.
- Calibration stayed where it was: expected calibration error is 0.074 on MASSIVE (v6: 0.078) and 0.044 on BoolQ (0.043).
- Public JevBench is JevBench's public question set, scored with the official JevBench CLI and its `typesafe` adapter. Its tiers have only 48 / 72 / 111 questions, so differences of a few points there are noise; "overall" is accuracy over all 231 questions (199 correct).
- The Decision Index public index is our own run of the public Decision Index kit (edition 0.3, HTTP engine), not a leaderboard submission; requests longer than the server's context count as wrong, as the kit prescribes.
- Seeds and known regressions: three seeds of this recipe were trained and compared per question with two seeds of v6; these weights are seed 1. The fact questions hold on every seed (false-positive rate at most 5.3%, AUC at least 0.939). MMLU-Pro is the only benchmark lower than v6 beyond seed noise (34.6 against 35.9, averaged over seeds); When2Call MCQ, Habermas Machine and HoVer were lower in this seed's single Decision Index run (skill 0.519 to 0.425, 0.155 to 0.096, 0.137 to 0.096) but are within seed noise across seeds. CLINC150 moves a lot between seeds and seed 1 is the best of the three (in-scope with the row removed 74.3 against 64.6 and 67.3, AUROC 0.913 against 0.800 and 0.784). On our Chinese Telegram spam held-out set seed 1 scores 86.7 against 88.0 for v6; seeds 0 and 2 score 89.2 and 88.8.
- On the [JevBench leaderboard](https://benchmarkheaven.com/jev-models), the weights of 2026-10-29 rank 165 of 261 overall, with intelligence 31.4 and calibration 76.5. The current weights have not been measured there yet.
- These are the weights released on 2026-12-04, Hugging Face revision `v6.2-261204`, with the vision encoder packed in. Earlier weights remain available as Hugging Face revisions `v6-2026-11-18` (synth-intents-v6), `v78-2026-10-29` (synth-intents-v5.17) and `v5.3-2026-10-08` (synth-intents-v5.3).

## Deployment

### Run directly

You need Python 3.13, [uv](https://docs.astral.sh/uv/) and a CUDA GPU.

```bash
uv sync
PYTHONPATH=src .venv/bin/python scripts/serve.py \
  --init SakuraYuyuko/Sors-2B --max-tokens 16384 --warmup --port 8000
```

When `--init` names a Hugging Face repository, the first start downloads the model into the standard HF cache (`~/.cache/huggingface`)
and later starts load it from there. Private repositories use the machine's `hf auth login` or `HF_TOKEN`. Add `--local-files-only`
to read only from the cache when offline; `--revision` selects a branch, tag or commit. `--init` also accepts a local model directory.
With `SORS_API_KEY` or `--api-key` set, requests need `Authorization: Bearer <key>`. `--demo` adds a playground page at `/demo/playground/`.

### Request

```bash
curl -s http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Sors-2B",
    "state": "I need to cancel my subscription before it renews.",
    "questions": {
      "intent": {
        "type": "choice",
        "instructions": "What does the customer want?",
        "criteria": {
          "Cancel a subscription": null,
          "Reset a password": null,
          "Track a shipment": null
        }
      },
      "urgent": {
        "type": "noul",
        "instructions": "Does the customer need this done right away?"
      }
    }
  }'
```

`model` must match the served name. It defaults to the last part of the HF repository name or the model directory name, `Sors-2B` here,
and `--model-name` overrides it. One request can carry several questions that share the same `state`.

Response (probabilities are illustrative):

```json
{
  "model": "Sors-2B",
  "answers": {
    "intent": {
      "type": "choice",
      "choice": "Cancel a subscription",
      "probabilities": {"Cancel a subscription": 0.99, "Reset a password": 0.005, "Track a shipment": 0.005},
      "confidence": 0.985
    },
    "urgent": {"type": "noul", "noul": 0.71}
  },
  "usage": {"input_tokens": 118, "output_tokens": 2}
}
```

There are three question types. `choice` picks one of the caller's options (2–255, each with an optional description); `noul` is a yes/no question
and returns the probability of "yes"; `score` is an ordered scale.
`state`, `instructions` and option descriptions can each be a string or JSON, and `state` can also carry images.

### Images

Sors-2B reads images in `state`. The model directory carries the frozen vision encoder of Qwen3.5-2B-Base and its image
preprocessor, so `serve.py` accepts images with no extra flag. Requests follow TypeSafe System One's
[images](https://docs.typesafe.ai/images) format: list each image under a top-level `assets` key, keyed by a reference
string, and write that string where the image belongs in `state`.

```bash
curl -s http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Sors-2B",
    "state": {"screenshot": "img-1", "note": "The user wants to check out."},
    "assets": {"img-1": {"type": "image", "format": "png", "data_base64": "<base64 PNG>"}},
    "questions": {
      "next": {
        "type": "choice",
        "instructions": "Which button should be clicked next?",
        "criteria": {"Add to cart": null, "Checkout": null, "Sign in": null}
      }
    }
  }'
```

- Images are read only in `state`; a reference in `instructions` or `criteria` is rejected.
- PNG or JPEG, each side 280–1568 pixels, up to 16 MiB per image; the server downsizes each image to at most
  `--max-image-pixels` (default 1024×1024, one token per 32×32 pixels).
- The vision encoder is the base model's, packed as-is; synth-intents-v6.2 is text only, so accuracy on image questions has
  not been measured yet. `--no-vision` on `scripts/export-model.py` exports a text-only model directory.

### Docker

The same model directory can be mounted into a container; see [docker/README.md](docker/README.md) for building and running it.

## Tests

```bash
uv sync
SORS_DATASETS_DIR=../decidophobia-dataset HF_HUB_OFFLINE=1 .venv/bin/pytest
```

Runs in parallel on every core by default (pytest-xdist); add `-n0` to run serially while debugging one test.
`tests/*_gpu.py` are skipped unless you pass `--gpu`, which needs CUDA.

## License

Code is [MIT](LICENSE). Model weights follow Qwen's Apache-2.0. The API shape follows TypeSafe's
[System One](https://typesafe.ai/blog/introducing-system-one-models-and-jev); this project is not affiliated with TypeSafe AI.
