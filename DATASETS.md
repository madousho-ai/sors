# External dataset assets

SORS training, serving, dataset adapters and sampling live in this repository. Authored
datasets, validation schemas and authoring tools live in the separate
`decidophobia-dataset` repository. Its root directly contains
`synth-intents-v2.5/`, `synth-intents-v3/`, `synth-intents-v5.25/`, `synth-intents-v5.27/`, `synth-intents-v6/`,
`synth-intents-v6.1/`, `synth-intents-v6.2/`,
`synth-simple-eval/`, `label-descriptions/` and `public-decisions/`.

## Select a checkout

From the training repository:

```bash
PYTHONPATH=src .venv/bin/python scripts/train.py \
  --datasets-dir ../decidophobia-dataset --dataset synth-v5.25
```

`synth-intents-v5.1` became `synth-intents-v5.2` when targeted hard questions were
added to every domain, `synth-intents-v5.2` became `synth-intents-v5.3` when the
`contrast` goal (confusable-intent menus and minimal-edit counterfactuals) was added, and
`synth-intents-v5.3` became `synth-intents-v5.4` when 1,299 JevBench-style hard items
(rule documents, state tracking, lead qualification and score items, 100 of them with
two-level soft answers) and five new domains were added, and `synth-intents-v5.4`
became `synth-intents-v5.5` when every counterfactual material recorded the material
it was edited from (`contrast_of`), so training puts the original and the edited item
into the same batch: drawing an edited item also draws the same question on its source
material, and the pair counts as two questions of the batch (`split.synth_v5_contrast_items`,
and `synth_v5_contrast_draws` per round with `--passes`), and `synth-intents-v5.5`
became `synth-intents-v5.6` when every question gained ability categories
(`categories/<domain>.json`: fact_lookup, fact_compose, negation_update, intent,
computation_easy, computation_hard, plus long_context for materials of 1,000+ chars) and
1,188 `factread` materials were added: 297 long materials, each in four versions (the
original, two edits of different text facts that change the answer, one edit that keeps
it), none of which touches a digit, with 144 held-out groups kept out of training.
`--exclude-categories computation_easy,computation_hard` drops the items that need
arithmetic or date reasoning (`split.synth_v5_excluded_categories`; run dir `-xc...`).
`synth-intents-v5.6` became `synth-intents-v5.7` when 1,152 `scoresem` materials were
added: 192 score questions whose levels are described in words only (no counting), each
with a hard pair crossing to the adjacent level by one text edit, a hard anchor and three
soft materials between two adjacent levels; 48 held-out questions are kept out of training.
`synth-intents-v5.7` became `synth-intents-v5.8` when 5,758 `curric` materials were
added: 2,879 graded computation pairs (date deadlines and amount thresholds in five levels,
from symbolic relations to cross-month dates and discount-plus-surcharge amounts), each an
item plus a one-number flip with the opposite answer.
`synth-intents-v5.8` became `synth-intents-v5.9` when every curric binding gained `cot`, the
program-written working for that item; it is a training-only language-model target.
`synth-intents-v5.9` became `synth-intents-v5.10` when the curric working was rewritten in the
solver's own voice: what the question asks, the rule and each number quoted from the material,
the arithmetic step by step, and the matching option ("So I choose yes").
`synth-intents-v5.10` became `synth-intents-v5.11` when the phrasing of every step of that
working started to vary per item, so no fixed sentence opens or closes all of them.
`synth-intents-v5.11` became `synth-intents-v5.12` when 24,060 judge items were added
(judge_math, judge_code, judge_text and ordinal; data README section 19): bindings 94,453 ->
118,513, score items 3,023 -> 12,643. Runs before 2026-10-21 (up to v75) used v5.11, data
repository at b06ff62.
`synth-intents-v5.12` became `synth-intents-v5.13` when sampling was grouped by source x
question type and the hard sources were raised to about 7,200 items each (curric choice
items, ordinal, and nine hand-written sources: data README section 20): bindings 118,513 ->
169,419, score items 12,643 -> 37,710.
`synth-intents-v5.13` became `synth-intents-v5.14` when breadth score items were raised to
7,400 (data README section 21): bindings 169,419 -> 173,811, score items 37,710 -> 42,102.
`synth-intents-v5.14` became `synth-intents-v5.15` when complex, ambiguous, edge_case and
long_context got 2,000 more items each and the flip pairs 4,000 (data README section 22):
bindings 173,811 -> 185,811, score items 42,102 -> 45,968.
`synth-intents-v5.15` became `synth-intents-v5.16` when the tool_router and shell_ops domains
were added, 3,600 items each (data README section 23): bindings 185,811 -> 193,011, domains 24 -> 26.
Runs before 2026-10-22 used v5.12 or older.
`synth-intents-v5.17` preserves all 193,011 v5.16 bindings and appends 177,628
independently accepted r17 bindings from 389 shards (370,639 total; data repository
824e773). Bindings that failed review, adjudication or the long-context audit are
excluded and listed with their reasons in `round17-build.json`, together with the
immutable accepted-ledger digest and per-shard peer provenance. The first v5.17
release (2026-10-24, data repository cfedf40) had 82,110 additions, 275,121 total.
The v5.16 directory is retained for reproducibility.
`synth-intents-v5.18` keeps all 370,639 v5.17 bindings and appends 2,717 json-scope
bindings over 1,393 materials in all 26 domains (373,356 total; data README section 24,
data repository 01a2868). They add the eighth goal `json-scope` and the ability category
`json_scope`: the material is a JSON object and the question names a path (`.a.b[2]`, a
union of paths, or everything except one), answered from the content at that path only.
`--exclude-categories json_scope` drops them. The v5.17 directory is retained.
`synth-intents-v5.19` keeps every v5.18 binding unchanged and adds translations into Chinese,
Japanese, Korean, Spanish and German (`i18n/<domain>.json`, data README section 25, data repository
40ab82f): 66,984 translated texts of 58,226 materials (Chinese 20% of each domain's materials, the
other four 5% each) and their questions. A translation is one more variant of its material; when it
is drawn, the question, options and fallback option are shown in the same language. 126,901 bindings
gain a translated variant. The v5.18 directory is retained.
`synth-intents-v5.20` (data README section 26) applies `relabel/<domain>.json` at load time: of the
distribution labels whose top weight was below 0.8, the yes/no tier rewrites and fully symmetric cases are
dropped, and the rest get a single answer, chosen as what the record establishes without the missing fact.
Missing-evidence bindings also gain the 'insufficient information' option, which is their answer whenever a
draw adds it (`--fallback-rate`). 369,749 bindings remain; stochastic and multi-option judgment labels keep
their distributions. The v5.19 directory is retained.
`synth-intents-v5.21` (data README section 27) adds 30,010 json-scope items built from reviewed materials
placed into JSON record shells, with questions scoped to one place (paths in eight syntaxes, unions, except
scopes, entries picked by a field value, JSON strings, emptied targets with an 'insufficient information'
option, presence checks, reverse lookups, long records). 399,759 bindings; the v5.20 directory is retained.
`synth-intents-v5.22` (data README section 28) adds 20,006 json-scope items aimed at the remaining json-eval
gaps: stored booleans, enums, counts and codes next to near-miss keys, empty-looking real values against
really missing fields, values and materials inside arrays of arrays named by (often negative) indices, and
exact-sentence path lookup. 419,765 bindings; the v5.21 directory is retained.
`synth-intents-v5.23` (data README section 29) adds 6,342 one-place edits of breadth, complex and edge_case
materials: 4,702 flips change an answer, 1,640 controls (`contrast_kind: control`) keep every answer. Each is
batched with its source. Edits now make up 8 / 8 / 4 % of those goals. 435,416 bindings; v5.22 is retained.
`synth-intents-v5.24` (data README section 30) adds 45,000 bindings of material written in Chinese, with
Chinese questions and options: six Chinese-only domains of 3,600 each and 900 in each existing domain. 480,416
bindings over 32 domains; v5.23 is retained.
`synth-intents-v5.25` (data README section 31) adds 30,048 English bindings on v82's weak families: date and
state reasoning (`rq`), long policies (`lp`), minimal-edit pairs (`cf`), semantic scoring (`ss`) and code judging
(`jd`), plus the Chinese Telegram anti-spam domain `tg_spam` (6,000, usernames and links written as `[redact]`).
516,464 bindings over 33 domains; v5.24 is retained.
`synth-intents-v6` (data README `synth-intents-v6/README.md`) stores no materials: `selection.json` lists
56,990 bindings of v5.25 chosen per data family, with the sha256 of every v5.25 file. `--dataset synth-v6`
reads v5.25 through the same loader and keeps the listed bindings; it fails when a v5.25 file changed or a
listed binding is missing, and it cannot be combined with `synth-v5` / `synth-v5.25`. The selection leaves out
213 `jsonvalue` materials over 16,384 tokens and the `tg-spam-heldout` materials, and holds out about 300
bindings per family class for per-class evaluation. Rebuild or check it with
`scripts/build-synth-v6.py --datasets-dir ../decidophobia-dataset [--check]`. The v6 model was trained one
pass from `Qwen/Qwen3.5-2B-Base`: `--dataset synth-v6 --passes breadth=1 --lr-lora 5e-6`, the other settings
as v83 (batch 72, scorer readout); 845 steps.
`synth-intents-v6.1` is v6 plus 8,000 choice bindings with 30 or more options, taken by a spec `extra` rule
from material groups no class took (64,990 bindings of v5.25; `--dataset synth-v6.1`, 963 steps).
`synth-intents-v6.2` (data README `synth-intents-v6.2/README.md`) is v6.1 plus every binding of the
`fact_check` domain of `synth-intents-v5.27`: 6,694 program-written yes/no questions on single checkable facts
in e-mails, ops records and orders. An `extra` rule that names a `domain` takes that whole domain; v5.27 is
v5.25 plus that domain, and its schema keeps e-mail addresses and links verbatim there. `--dataset synth-v6.2`,
71,684 bindings, 1,056 steps with the v6 settings. The selection names, built with `--name synth-intents-v6.1` or
`--name synth-intents-v6.2`, cannot be combined with each other or with `synth-v5`.
`--dataset synth-v5.1` through `synth-v5.24` are rejected with a pointer to the new name; `synth-v5`
remains an alias of the current data. Complete states saved on older data fail the
resume fingerprint check against v5.25. A `--mix` written for v5.2 must add a
`contrast=` share, and one written for v5.17 or older a `json-scope=` share, since every goal
in the data keeps a positive share. Without `--mix` the eight goals get equal shares, so the
2,717 json-scope bindings take one eighth of the draws. The Sors-2B weights
of 2026-10-08 (Hugging Face revision `v5.3-2026-10-08`) were trained on v5.3; reproduce them with the
data repository at f613f66 (before the hard items). The Sors-2B weights of 2026-10-29 are run v78:
synth-v5.17 at data repository 824e773, 9,034 steps at batch 72 (1.05 weighted rounds), other
settings as v76.
The v5.4 model of 2026-10-10 (2,600 steps) used the data repository at e01bf36; the v5.5
runs of 2026-10-11/12 (v55, v56c, v56s, v57) used eca83c1.

Two options act on these pairs. `--contrast-balance` makes drawing the original item bring its
edited item too, so both appear equally often (without it the original appears once more per
edit, and since their answers are opposite, cross-entropy leans toward the original's answer;
`split.synth_v5_contrast_balance` records it). `--contrast-weight w` adds a pairwise
log-odds term: with answers A (original) and B (edited), each row's d = log p(B) - log p(A)
is averaged over the rows that answer B and over those that answer A, and the loss is
w · softplus(m - (mean_B d - mean_A d)) with m = `--contrast-margin` (default 2). Features
the two materials share cancel in the difference, so the gradient comes from the edited
fact. Pairs with the same answer, soft labels or a missing option row are skipped. A batch
keeps each pair and its consistency copies adjacent and, with `--accumulate-gradients`,
in one `--micro-tokens` group (required). TensorBoard logs `train/contrast_margin`.
`--contrast-pairs n` (with `--passes`) builds every batch the same way: exactly n
original/edited pairs, and the remaining slots split among goals in proportion to their
single draws per round (largest remainder, at least one each; recorded as
`split.synth_v5_quota`). Each goal and the pairs keep their own shuffled queue, so the
pair term is present in every step at the same size instead of 0-9 pairs per batch.

The order is an explicit `--datasets-dir` / API argument, then
`SORS_DATASETS_DIR`, then the legacy `DECIDOPHOBIA_DATASETS_DIR`, then a sibling
`decidophobia-dataset` checkout. The separate data repository retains its current name.
Training and invariance evaluation expose the flag; resume also accepts it.
Loaders accept `datasets_dir=` and retain their existing explicit asset-directory
or file arguments. An unavailable requested asset produces a configuration error.

The `data/` directory holds downloaded third-party inputs and caches.
`--data-dir` still selects the Banking77 cache. `--public-manifest` continues to
select a manifest with locally prepared official decision data. These locations
are independent of `--datasets-dir`; see the data repository's
`public-decisions/README.md` for preparation instructions.

The v3 and v5 loaders execute Python validators from the asset checkout. Use a
trusted checkout and pin its revision for reproducible runs.
The v5 loader uses this code checkout's JevBench cache for overlap checks, even
when either repository has a custom directory name. `JEVBENCH_DIR` explicitly
overrides that cache location.

## Public decision training

The public adapters also support `quality` (QuALITY v1.0.1 HTML-stripped),
`reclor`, and `logiqa2` (English MRC). Use their official train partitions and
preserve source licenses: QuALITY is CC BY 4.0, ReClor is restricted to
non-commercial research, and LogiQA 2.0 is CC BY-NC-SA 4.0. ReClor reads the
`answers` field with a zero-based label; QuALITY uses the validated one-based
`gold_label`. QuALITY retains both author sets for each article. LogiQA IDs
include the source row index because the official numeric IDs repeat.
The three adapters count and exclude complete questions with duplicate option
text; LogiQA additionally excludes every row in a conflicting-label group.

`--dataset-weights` sets relative question counts across training sources,
before consistency pairing. Give a positive weight for every selected dataset:

```bash
PYTHONPATH=src .venv/bin/python scripts/train.py \
  --datasets-dir ../decidophobia-dataset \
  --dataset synth-v5.25+sharc+toolace \
  --dataset-weights synth-v5.25=27,sharc=6,toolace=3 \
  --batch-size 36 --consistency 1
```

This draws 27 synth questions, six ShARC questions and three ToolACE questions,
then creates 72 prompts. Fractions use deterministic largest-remainder
allocation. Legacy `synth` shares its dataset quota between its two samplers.
Omitting the flag preserves the existing equal-sampler allocation and random
sequence. `--mix` and `--passes` continue to control only the synth goals.

A public manifest source may specify `include_ids` as a JSON file of adapter-local
string IDs, plus `include_ids_sha256`. This selects complete questions while
preserving every option and the original label; unknown or repeated IDs are
rejected. The loader records selection hashes and exclusion counts alongside
the raw source hashes. `max_menu_tokens` in `sors.data.public_decisions` computes
the maximum complete context-first prompt length over all menu permutations;
its text-length callback must use the run tokenizer with
`add_special_tokens=False, split_special_tokens=True`. Length screening can then
write an allowlist before training, preserving complete evidence within the
configured token budget.

## Evaluation panel

`scripts/eval-panel.py` scores any `/v1/systemone` endpoint on one fixed panel, so checkpoints, code
revisions and stock models are compared on the same items. Each set is exported once into
`data/panel/<set>.jsonl` (a request plus the gold of each of its questions) with `manifest.json`
recording counts and sha256. Paths come from the command line; the code names no held-out directory.

| Set | Source | Items |
|---|---|---:|
| `sors` | the data repository's held-out decision set, v2 | 2,000 |
| `json` | `json-eval/json-eval-v1.jsonl` | 630 |
| `zh` | `zh-eval/zh-eval-v1.jsonl` | 600 |
| `tg_spam` | `tg-spam-heldout/tg-spam-heldout-v1.jsonl` (drawn from v5.25, which still trains on it) | 600 |
| `jevbench_easy` / `_original` / `_hard` | the JevBench public tiers in `data/jevbench/` | 48 / 72 / 111 |
| `simple` | `synth-simple-eval/synth-simple-eval.jsonl` | 80 |
| `massive` / `boolq` | hash-ordered 1,000 of MASSIVE test and BoolQ validation, full menus | 1,000 each |
| `dindex` (optional) | rows of the rebuilt Decision Index public suite, `--suite dindex=<rows>` | as given |

Scoring is JevBench v1.5 section 3: chance-corrected accuracy for choice, noul wrong when
0.2 < P(yes) < 0.8, one minus the normalized distance of the expected level for score; `top1` is
reported for every type. A request that errors counts all its questions wrong.

```bash
PYTHONPATH=src .venv/bin/python scripts/eval-panel.py run --panel data/panel \
  --base-url http://127.0.0.1:8000 --model <served name> --out runs/panel/<name>.jsonl
PYTHONPATH=src .venv/bin/python scripts/eval-panel.py report runs/panel/a.jsonl runs/panel/b.jsonl
```

A `tg_spam` score counts only for checkpoints trained on data without those materials: v5.24 and
earlier, or a later version that removes them.

## Reproduce and resume

Training records the resolved asset path, both repositories' revisions and their
dirty status in `sampling_provenance`. Complete training-state checkpoints also
record these versions. Exported checkouts and runtimes without Git record unknown
version fields; content fingerprint verification remains available. Complete states
store a content fingerprint covering sampling code, the resolver, resume checks,
the v5 schema and every v5 JSON file. Logical filenames keep this fingerprint
stable when the same files move between directories. File contents remain checked.

```bash
PYTHONPATH=src .venv/bin/python scripts/resume.py \
  --run runs/example --datasets-dir ../decidophobia-dataset
```

Resume chooses an explicit flag first, then the environment, then the saved
asset path, then the sibling checkout. A checkpoint whose sampling code or data
changed is refused. A narrowly pinned migration record in
`src/sors/training/dataset_split_compat.json` allows pre-split fingerprints
that matched the source snapshot at migration time. This exception requires the
exact audited post-split fingerprint; subsequent code or data edits invalidate it.

For an old weights-only checkpoint, retain `--allow-optimizer-reset` and verify
both versions with `--expected-code-commit CODE_REV --expected-data-commit DATA_REV`.
The migration record also recognizes original full commit IDs (or unambiguous
prefixes of at least seven characters) with identical pre-split sampling inputs.
Older or independently modified sampling versions still require their matching
code and data. The migration performs CPU checkpoint/sampling validation; actual
GPU continuation belongs on the original training host with matching dependencies.

## Tests

Asset-backed integration tests use the same root setting:

```bash
SORS_DATASETS_DIR=../decidophobia-dataset \
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest tests/test_train_cli.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest tests/test_dataset_paths.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest tests/test_external_resume.py
```

Schema and authoring-tool tests are maintained in the dataset repository.
Loader and sampler tests remain here; their small temporary fixtures reuse the
schema from the selected asset checkout. Benchmark integration tests additionally
need the appropriate existing third-party caches.
