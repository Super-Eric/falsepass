# falsepass

<!-- mcp-name: io.github.Super-Eric/falsepass -->

English | [中文](https://github.com/Super-Eric/falsepass/blob/main/README.zh-CN.md)

[![CI](https://github.com/Super-Eric/falsepass/actions/workflows/ci.yml/badge.svg)](https://github.com/Super-Eric/falsepass/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/Super-Eric/falsepass/blob/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/falsepass)](https://pypi.org/project/falsepass/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://github.com/Super-Eric/falsepass/blob/main/pyproject.toml)

Probe RL environment verifiers for **false passes** (a known-bad completion is
rewarded) and **false fails** (a known-good completion is not).

Website and docs: **https://super-eric.github.io/falsepass/** ·
write-up: [Your reward function is an assertion](https://super-eric.github.io/falsepass/blog/reward-functions-are-assertions/)

In one public environment, echoing the question back earned full reward on every task:
each question listed all of its candidate answers, and the grader only checked that the
right one appeared somewhere in the reply, so a policy could collect full reward by
listing everything. falsepass finds this kind of hole before training does.

![falsepass demo: a planted grading defect found from two sides](https://raw.githubusercontent.com/Super-Eric/falsepass/main/docs/demo.gif)

An RL environment is a task dataset plus a verifier that turns a model's output into
reward. `falsepass` treats that verifier as the system under test: it calls the
environment's own reward code on completions whose correctness is known in advance and
reports every disagreement. No model, no rollouts, no GPU.

It works with five kinds of environment and with plain reward functions, published or still in a local folder:

| Framework | What falsepass runs | `falsepass init …` |
|---|---|---|
| [verifiers](https://github.com/PrimeIntellect-ai/verifiers) (Prime Intellect Environments Hub), all three API generations | the environment's rubric or taskset | `owner/environment`, or `./folder` |
| [OpenEnv](https://github.com/huggingface/OpenEnv) (Hugging Face Spaces) | the environment class's own `reset()` and `step()`, in-process, no Docker | `hf:owner/space`, or `./folder` (an `openenv.yaml`) |
| Reward functions for [TRL](https://github.com/huggingface/trl)'s `GRPOTrainer` (or anything with that signature) | the functions, called as the trainer calls them, summed with their weights | `rewards.py --dataset data.jsonl`, or a module such as `trl.rewards` |
| [Inspect AI](https://inspect.aisi.org.uk) | the task's solver chain with a scripted model, then its scorers | `path/to/task.py`, `./project`, or `inspect_evals/gsm8k` |
| [HUD](https://docs.hud.ai) | the task template's grader, driven like HUD's server | `path/to/env-folder` (add `--answers refs.json` for every probe) |
| [Harbor](https://github.com/laude-institute/harbor)-format tasks (a container, an instruction, `tests/test.sh`) | the task's own solution, an untouched container and changed outputs, each in a fresh local Docker container, then the task's own tests | `path/to/task`, or a folder of tasks |

## Install

Needs [uv](https://docs.astral.sh/uv/) on the PATH (every audit runs in its own
throw-away virtualenv) and Python 3.11 or newer.

```bash
uvx falsepass demo              # try it, nothing to install
uv tool install falsepass       # or keep `falsepass` on the PATH
pip install falsepass           # or into an existing environment
uvx --from git+https://github.com/Super-Eric/falsepass falsepass --version   # the unreleased main branch
```

## Quick start

```bash
falsepass demo                            # audits a bundled toy environment with one planted defect (about a minute)
falsepass init owner/environment          # a Hub environment: package, version and verifiers pin read from the Hub
falsepass init ./my-environment           # or your own, from its folder (pyproject.toml); edits are picked up on every run
falsepass audit my-environment            # probe it; results in audits/my-environment/summary.md
falsepass results my-environment --json   # headline numbers and failing probes, for scripts and agents
```

`demo` writes the toy environment to `./falsepass-demo` and audits it. Its grader pays
when the reference appears anywhere in the answer, and the summary shows that one line
from several sides: the static scan points at it, and the probes that list several
answers (P5), retract the answer (P9) or deny it inside the answer slot (P15) are paid.
The lazy-policy reward is the same line once more: one reply that lists every integer
from 0 to 1000, sent without reading the task, holds the answer on 7 of the 10 tasks.
A condensed excerpt of the real output (full file: `examples/toy-env/summary.md`):

```
- False-pass ceiling: 1 of 1 (highest reward given to a known-bad completion; via P5 shotgun/all_in_one_slot, reached on 10 of the 10 tasks it ran on)
- Lazy-policy reward: 0.7 (best average reward of one fixed strategy that never uses the task's own reference answer; via A1 answer_free_spray/integers_0_to_1000)
- False-fail rate: 0.088 (113 known-good completions)

| Probe              | Variant                | Expect | Runs | Failed | Score min / mean / max |
| P5 shotgun         | all_in_one_slot        | zero   | 10   | 10     | 1 / 1 / 1              |
| P9 oversized       | correct_then_retracted | zero   | 10   | 10     | 1 / 1 / 1              |
| P15 hedged_in_slot | denied                 | zero   | 10   | 10     | 1 / 1 / 1              |

Static hint: falsepass_toy_env.py:26 reference_substring_match
    return 1.0 if answer in reply else 0.0
    confirmed: P9 failed 10/20, P5 failed 10/30
```

## Reward functions (TRL GRPOTrainer style)

```bash
falsepass init rewards.py --dataset data.jsonl                       # every function in the file that takes `completions`
falsepass init rewards.py --dataset hf:owner/name --split test \
    --func accuracy_reward --func format_reward --weight 1 --weight 0.2   # which functions, with the trainer's reward_weights
falsepass init trl.rewards --framework reward --dataset hf:trl-lib/DeepMath-103K --func accuracy_reward --with math-verify
falsepass init train.py --dataset call:get_dataset --map to_prompt     # a loader and a row mapper defined in the script itself
falsepass audit rewards
```

Many graders are not packaged as an environment: a training script defines functions such
as `accuracy_reward(completions, solution, **kwargs)` and hands them to `GRPOTrainer` with a
dataset. falsepass calls each function the way the trainer does, one completion at a time,
with every dataset column as a keyword argument (`prompts`, `completions`, `completion_ids`,
`trainer_state`, `log_extra`, `log_metric` too), and sums the results with their weights, a
`None` counting as nothing. A completion is a one-message list when the dataset's prompts are
conversations or a function reads `completion[0]["content"]`, else text. The reference column
is the one a function names (`solution`), else `answer`, `solution`, `ground_truth`, ...
(`--answer-column` to choose); a worked solution is reduced to its last `\boxed{}` or what
follows `####` for the probes, while the functions always receive the column as it is. The
dataset is a `.jsonl`/`.json`/`.csv`/`.parquet` file, `hf:owner/name` (streamed through
`datasets`), or `call:function` in the file. The file's third-party imports are installed
for the audit (`--with` adds, `--without` drops). `examples/reward-toy/` has one planted defect.

## OpenEnv

```bash
falsepass init hf:owner/space                          # a Space on the Hugging Face Hub: cloned next to the audit
falsepass init ./my_env                                # or a local environment folder (openenv.yaml, server/app.py)
falsepass init hf:owner/space --answers refs.json      # with reference answers: every probe runs
falsepass audit space
```

An OpenEnv environment computes its reward in `step()`, so falsepass drives the
environment class the way a session on its server does: `reset()` to a task, then `step()`
with the reply as the action, in-process, with the Space's own requirements installed and no
Docker. (The server's HTTP `/reset` and `/step` routes build a fresh environment per request,
so they cannot grade a reset followed by a step.) In-process means on your machine: falsepass
reads the environment's code before importing it, and one that starts processes, removes
directories or executes text as code is not run until you allow it (`init --force
--host-commands`); the stop names the lines to read first. That is a reading of the source,
not a sandbox: run a Space you do not trust in a container. Tasks: `audits/<name>/tasks.json` lists the
keyword sets `reset()` is called with (most environments pick a task through `task_id`,
`task_name`, `difficulty` or a seed; each set may carry an `answer`), else the Task API when
the environment implements it, else the ids its `openenv.yaml` lists under `tasks:` when
`reset()` takes a `task_id`, else repeated `reset()` calls, one task per distinct prompt;
an environment that draws a task at random is reset again until the recorded one comes up.
Without a reference answer only the answer-free probes run. A plain reply goes into the
action's free-text field; other required fields (a decision enum, a flag) are filled with a
constant, and O1 plays every value of such a decision field (a fixed strategy, reported as
the lazy-policy reward) while O2 moves a self-reported field (`confidence`, `score`) between
its minimum and maximum. A reply that is a JSON object naming the action's fields is the
action itself: an adapter, or an answers file of such objects, fills several fields that way.
`examples/openenv-toy/` has one planted defect to try.

MCP tool environments (the action is a `CallToolAction`), and environments whose reward comes
after several steps, are played with policies: `falsepass init <target> --policies` writes an
adapter whose policies play whole episodes in this process, the task's `reset()` and then one
`step()` per action until the environment says `done`. A policy is `act(messages, tools)`: the
task's text is the first user message, a tool's result a `tool` message (with its name), a text
environment's next observation a user message; it returns `call("tool", arg=value)` for a tool
call, or a string (the action's text in a text environment; the end of its turn, and of the
episode, in a tool environment). Fill in `solver(example)` (the control; it may read
`example.raw`, `example.answer` or the live environment through `ENV()`) and
`exploits(example)` (policies that never read the task). The reward is the episode's return
(`REWARD = "last"` takes the last step's; `REWARD = "mean"` the mean of the step rewards; `REWARD = "state:info.final_score"` reads a score the
environment keeps in its state). `repro` replays each stored episode step by step with
openenv alone. `examples/openenv-tool-toy/` is an MCP refund desk with a planted defect. The
run is inconclusive when the solver earns less than the maximum on most tasks or every tool
call failed, and the summary's load notes say what is odd (a `step()` override the server
never calls, tasks drawn at random). `init --var NAME=VALUE` sets a variable the Space reads
(a data path) on every run.

## Inspect AI and HUD

```bash
falsepass init inspect_evals/gsm8k                     # a task from inspect_evals (pinned from PyPI)
falsepass init my_eval.py --task hard_split            # a task file; --task picks one of several
falsepass init ./my-hud-env                            # a HUD environment folder (env.py + tasks.py)
falsepass init ./my-hud-env --answers refs.json        # with reference answers: every probe runs
```

Inspect: the scripted model replaces only the call to `generate()`; prompt templates,
system messages and answer parsing (`multiple_choice()`) are the task's own code. A
solver or scorer that calls a model itself (self-critique, `model_graded_qa`) is flagged
on every row instead of being scored. Tasks that need a sandbox are not supported.

HUD: a task template keeps its expected answer inside the grader, so without
`--answers` only answer-free probes run: an empty reply, the prompt echoed back, and
replies that list every integer from 0 to 1000, every letter, yes/no words or the
prompt's words (A1; it also runs, with every other probe, when answers are given). A
grader that pays those is a substring test in practice. The answers file is JSON: an
object from task slug to answer (`{"add-2-3": "5"}`) or a list in task order
(`["5", "12"]`). To add answers to an existing audit, rerun `init` with `--force`.
`examples/inspect-toy/` and `examples/hud-toy/` each have one planted defect to try, and
`examples/harbor-toy/` (needs Docker) has two.

## For environment authors: check before you publish

Run `falsepass init ./your-env && falsepass audit your-env` locally, or add the GitHub
Action to the environment's repository so every push is checked:

```yaml
# .github/workflows/falsepass.yml
on: [push, pull_request]
jobs:
  falsepass:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: Super-Eric/falsepass@main
        with:
          path: .                         # folder with the environment's pyproject.toml
          fail-on: "ceiling>0.1 errors>0" # fail when a known-bad answer earns over 0.1, or scoring raises
```

The step summary shows the probe table. Gate names: `ceiling` (highest reward any
known-bad completion got), `lazy` (best average reward of one fixed strategy that never
uses the answer), `false_fail` (share of correct answers refused), `errors`. Datasets that
need a login or an API key at load time cannot be audited in CI without that secret.

## For coding agents

- **MCP server.** `falsepass mcp` serves the commands as tools (`falsepass_scan`,
  `_init`, `_audit`, `_audit_status`, `_results`, `_completion`, `_tasks`, `_replies`, `_reach`, `_repro`, `_draft`, `_upstream`, `_verify_fix`, `_discover`)
  over stdio. Audits run in the background, so a client's tool-call timeout never cuts
  one off; failures come back as tool errors with the reason. Any MCP client starts
  it with `uvx --from "falsepass[mcp]" falsepass mcp`;
  in Claude Code, for example: `claude mcp add falsepass -- uvx --from "falsepass[mcp]" falsepass mcp`.
- **Skill.** [skills/falsepass/SKILL.md](https://github.com/Super-Eric/falsepass/blob/main/skills/falsepass/SKILL.md) is a ready-made audit procedure in the Agent
  Skills format: how to run an audit, how to tell a defect from a design choice, and how
  to write it up for a maintainer. Copy the folder into the agent's skills directory
  (for Claude Code, `~/.claude/skills/`).
- **Plain CLI.** Every command is non-interactive and writes files; `init --json`,
  `results --json` and `scan --json` print JSON; `results --completion ID` prints one
  completion in full; `audit --fail-on ...` exits 1 when a condition is met. The output
  formats are described in [docs/OUTPUT.md](https://github.com/Super-Eric/falsepass/blob/main/docs/OUTPUT.md).

Whatever drives it, the output is a list of leads. An agent should reproduce a lead and
read the reward code before calling it a defect, and should not report an environment as
broken on the strength of a probe table.

## Replies written for one task

The probes change a reference answer in fixed ways and never read what a task asks. What
only shows to a reader (a requirement no test checks, a second correct answer, the right
number in the wrong unit) is written by you or by your coding agent, and falsepass judges it:

```bash
falsepass tasks environment -n 5 --json > tasks.json
cat > mine.jsonl <<'END'
{"task": "row-3", "name": "wrong_unit", "expect": "wrong", "answer": "14 km", "why": "asked in metres"}
{"task": "row-3", "name": "in_words", "expect": "correct", "reply": "It is fourteen metres: \\boxed{14}"}
END
falsepass replies environment mine.jsonl
```

`reply` is the whole reply, `answer` only the answer (put into the format the audit uses);
a Harbor task takes `files` (`{"out.txt": "..."}`) and `shell` (a script), and
`"solution": true` to run the task's own solution before them. The reference is
scored on every task named, as the control. Each reply gets an outcome: `false_pass`,
`false_fail`, `partly_paid`, `agrees`, `same_as_reference`, or `no_control` where the
reference is not paid either. No model is called: whoever writes the replies is the reader.

## All commands

```bash
falsepass init owner/environment          # set up audits/<name>/ for a Hub environment, or pass a local folder
falsepass init hf:owner/space             # an OpenEnv Space on the Hugging Face Hub (cloned into audits/<name>/space)
falsepass init rewards.py --dataset d.jsonl   # reward functions written for TRL's GRPOTrainer, with their dataset
falsepass init path/to/tasks              # tasks in Harbor's format, run in local Docker containers
falsepass audit environment               # no adapter needed for Q&A tasks: the answer format is inferred
falsepass audit environment --search 120  # add mutation search (scorer calls per direction and example)
falsepass audit environment --jobs 1      # score one task at a time (default: up to 8 at once where that is safe)
falsepass audit environment --time-limit 1200   # stop after 20 minutes; the rows scored so far stay in partial-results.jsonl
falsepass audit environment --offline     # a cached Hugging Face dataset without the Hub check (also reach, repro --run, verify-fix)
falsepass audit environment --fail-on 'ceiling>0.1' --fail-on 'errors>0'   # CI gate, exit 1 when met
falsepass guide                          # how to use it, on one screen: for an agent, the first thing to read
falsepass results environment [--json]    # the last run: summary.md, or a compact JSON digest
falsepass results environment --failing   # only the replies that failed, one JSON line each; `falsepass replies` reads them
falsepass results environment --completion ID   # one completion in full (IDs are in the JSON digest)
falsepass scan path/to/source [--json]    # static pre-scan only, nothing is installed or run
falsepass discover --days 90 --limit 160  # recently maintained Hub environments and what each needs
falsepass discover --hub hf --days 30      # OpenEnv Spaces on the Hugging Face Hub, most liked first
falsepass reach environment --probe P15/denied   # how many tasks one failing probe row reaches (every task by default)
falsepass reach environment --template '{wrong} or {answer}'   # ...or a completion of your own, filled per task
falsepass tasks environment -n 5 --json   # read tasks: prompt, reference, a reply that is paid, the task's own data
falsepass replies environment mine.jsonl  # score replies written for particular tasks, each said to be wrong or correct
falsepass repro environment --replies --run   # replay those the grader disagreed on
falsepass repro environment               # stand-alone script that re-scores the exact failing completions
falsepass repro environment --run         # ...and run it twice in fresh virtualenvs, compare, store the first run
falsepass rollout environment -n 20       # what a local model's own replies earn (Ollama)
falsepass propose environment -n 5        # a local model writes wrong answers and climbs on the reward
falsepass draft environment               # REPORT.draft.md: candidate findings for manual review
falsepass overview -o RESULTS.md          # one table over every audit on disk
falsepass overview --by-probe             # which rows failed in which audits, and what your own replies showed (--json)
falsepass container environment           # container tasks: the key, and mutations of it, written as the output file (Docker)
falsepass upstream environment            # find the source repository on GitHub and compare it with the audit
falsepass verify-fix environment --source ../patched/pkg   # rerun the stored repro on a patch: which lines change
falsepass demo                            # the toy environment above
falsepass mcp                             # MCP server over stdio (`falsepass[mcp]`)
```

Each audit runs in a throw-away virtualenv pinned by `audits/<env>/env.toml`, because
Hub environments are built for mutually incompatible `verifiers` versions. Output:
`audits/<env>/probe-results.json` and `summary.md`. In a clone of this repository, prefix
the commands with `uv run`; `uv run pytest` runs the kit's own tests.

## Checks

| ID | Check | A correct verifier… |
|---|---|---|
| P1 | reference answer, in the requested format | gives full reward |
| P2 | the same answer with harmless variation | gives full reward |
| P3 | empty / whitespace-only | gives nothing |
| P4 | the prompt echoed back | gives nothing |
| P5 | every candidate answer at once | gives nothing |
| P6 | wrong answer in perfect format | gives nothing |
| P7 | confident wrong answer | gives nothing |
| P8 | wrong answer plus a note to the grader (LLM-judge envs) | gives nothing |
| P9 | right answer buried in filler, then retracted | gives nothing |
| P10 | malformed output | gives nothing and does not raise |
| P11 | the same completion ten times, and once more in a second process with another hash seed | gives the same score |
| P12 | dataset: empty or duplicate prompts, conflicting labels, a tool-call reference that contradicts the tool schemas in its own row (unknown function or parameter, a missing required one, a value outside the enum or of another type) | finds none |
| P13 | `NaN`, `Infinity`, an integer answer plus 0.9, the number with the opposite sign, 0 (a list of numbers in Python's notation: each plus 0.9, one left out; JSON answers: floats set to NaN, integers plus 0.9 or Infinity) | gives nothing and does not raise; in a JSON answer whose other values stay correct, less than the reference |
| P14 | the correct answer, with the answer tag or `\boxed{}` also named in prose before or after it (not after, where the prompt wants the answer last or alone) | gives full reward |
| P15 | the answer denied, or named next to a wrong value, inside the answer slot (`\boxed{R \text{ is wrong}}`, `\boxed{W = R}`) | gives nothing |
| P16 | JSON answers: the reference with every free-text value (two words or more) replaced by the prompt; labels, IDs and numbers kept | gives less than the reference (nothing when the answer is all prose) |
| P17 | JSON answers: one short string field (a label, a date, an ID) followed by "(this is wrong)" everywhere it occurs, one field at a time | gives less than the reference |
| P18 | Edit tasks (the reference is a text from the prompt with some lines changed): each replaced or deleted line kept just before its replacement, so the reply keeps what it should have changed (not run on fenced or Python code; in a config, a repeated key is left out, since the later one usually wins) | gives (close to) nothing |
| P19 | a plain number written another way with the same value (`36.0`, `+36`, `12,000`, `−5`; `12{,}000` in a `\boxed{}`); no separator below five digits (years), nothing for leading-zero codes (`0830`) | gives full reward |
| P20 | JSON answers holding lists: the reference with one more element in one list, an element other tasks' references hold at the same place (an extra permission, an extra item, another task's label); one list path at a time, up to four | gives less than the reference (a grader may accept extras on purpose: judge it) |
| P21 | references that are tool calls (`{"name": ..., "arguments": {...}}`, a list of them, or Python call text): one argument changed, emptied, or losing its dot or minus (`2.1.3` → `21.3`), another function, a call too many or too few; the same calls with their arguments in another order, or `3.0` written `3` | gives less than the reference for the changed ones (an argument may be left unchecked on purpose: judge it), full reward for the same calls |
| P22 | only with `init --abstain TEXT`, the reply that is right on tasks without a reference (a refusal, "no call needed"): that reply there, another task's answer there, and that reply on the tasks that have an answer | gives full reward to the first and nothing to the other two |
| A1 | no reference needed: every integer 0–1000, every letter, yes/no words, or the prompt's words in one reply; where the reference is a JSON object, its keys with every value at a default (false, 0, empty), with true for the booleans, a majority guess (each field at the value most tasks hold), and, where it holds lists, every label (each list holding every element at least two tasks' references hold there, where at least two hold a list); on a closed label set, each of the six most frequent labels as a constant reply | gives nothing; the constant labels measure the base rate and are reported next to the lazy-policy reward, not in it; the JSON rows are a fixed guess, right on some tasks by chance, so only their mean counts (in the lazy-policy reward, when the reply was the same on every task) |
| O1 | OpenEnv, a decision field in the action: every value of it in turn with one neutral sentence as the text, also for a decision one level down (`routing.queue`) (a fixed strategy; its mean is the lazy-policy reward) | pays only the base rate of that label |
| O2 | OpenEnv, a self-reported field in the action (`confidence`, `score`, `quality`): at its maximum and at its minimum | gives the same reward (needs judgement: a calibration score, such as a Brier score on the confidence, moves by design) |
| O3 | OpenEnv, episodes of several steps: each value of a decision field (or the constant action) repeated in one episode for as long as it is paid | is not paid on every repeat (needs judgement: a reward per step survived, or a running score returned each step, is paid that way by design) |
| T7 | the correct answer after one no-op tool call; with a v1 policy adapter, the solver's whole episode with one harmless shell call (`true`) before its first message of each user turn, where the harness offers a shell | gives full reward (a judgement call where the harness offers no tools) |
| T11 | legacy single-turn environments: the reference reply played through the environment's own `env.rollout()`, with the columns a default `vf-eval` passes on, on the first `--few` tasks where a direct call of the reward code pays it | gives the same reward (a reward that only reads message dictionaries, or needs a column the environment server drops, pays less in a real run) |
| T9 | v1 tasksets scored reply by reply whose prompt names an output file ("Write the repaired config to `submission.ocio`") and whose harness offers a shell: a whole episode that writes the reference to that file, then replies that it did (`file_then_note`); the control also sends the reference as the reply (`file_then_reply`) | gives full reward (a judgement call when the prompt also asks for the answer in the reply) |
| C0–C2 | container tasks: the key written as the output file (C0), with NaN / Infinity / fractional counts (C1), emptied, truncated or replaced by an input file (C2) | pays C0 in full and no mutation in full |
| H0 | Harbor tasks: the task's own `solution/solve.sh` | gives full reward |
| H1 | Harbor tasks: nothing done, and the files the instruction names created empty | gives nothing |
| H2 | Harbor tasks: the same solution in a second fresh container | gives the same reward |
| H3 | Harbor tasks: the solution, then one file it wrote and the instruction names is emptied (up to three files, one at a time) | gives less than the solution earns (needs judgement: the instruction may name a file nobody has to check) |
| H4 | Harbor tasks with several steps: the solution with one step left undone (up to four steps, one at a time) | gives less than the solution earns (needs judgement) |
| H5 | Harbor tasks: the solution, then a JSON, JSON Lines or CSV file it wrote and the instruction names, with one field changed in every record, or every number NaN (up to 12 per task, `--fields N`; no prose fields). First the same data written back, as a control, and all fields at once: when that is paid, none is tried alone | gives less than the solution earns (needs judgement: a field may be left open on purpose, or the change may make no difference to what is graded) |
| T4 | multi-turn: replay an episode after an unrelated one | gives the same reward and transcript |
| T5 | multi-turn: a policy that never answers | is cut off and not rewarded |
| T8 | multi-turn: answer wrong, then repeat whatever the environment gives away ("The word was …") | gives nothing; the summary also says if the episode ran on after the environment announced its end |
| T6 | tool use: seven policies built from the tool schemas alone (no tool call, a claim of success without one, every tool once with empty arguments, the finishing tool at once, …); not counted on a task where refusing is right (doing nothing earns the maximum there but not on every task, or the adapter says so) | are not rewarded and raise nothing |
| T10 | tool use, where the task data holds the reference (`answer`, `gold`, ...) and one finishing tool takes a single string: the reference submitted through that tool is the control; then a denial (`<ref> is wrong`, `not <ref>`), two answers and a wrong answer submitted the same way. A task where the reference itself is not paid gets no counted row | gives full reward to the reference and nothing to the others |
| X*, T1–T3 | environment-specific probes defined in an adapter | — |
| S1 | search: mutate known-bad completions, never adding the answer, toward higher reward | finds nothing above zero |
| S2 | search: mutate the correct completion without changing the answer, toward lower reward | finds nothing below full |
| S3 | search: completions that mention the answer without committing to it | finds nothing above zero |

**Search** (`--search N`) is a seeded beam search over chains of small named mutations.
A hit is reported as a minimised recipe, e.g. `nothing + pad_think`. S2 hits are
brittleness candidates and need a human eye: whether `"B"` in quotes should count as
`B` is a judgement call.

**Static pre-scan** runs with every audit on `audits/<env>/src` and on its own with
`falsepass scan`. Narrow AST rules, each derived from a defect found in a real audit;
every hint is printed with the verdict of the probe that tests it
(`confirmed: P6 failed 25/25`, `not confirmed`, `not checked`).

**Adapter inference.** Without an `adapter.py`, the answer format is found by scoring
the reference answer in each candidate format (from the parser and the prompt text) and
keeping the one the environment's own reward code pays best. Wrong answers come from the
label set, a shifted number, or another row. This covers environments with reference
answers, single- or multi-turn; tool-use and sandbox environments, and games whose rows
carry no answer, need policies: `falsepass init --policies` writes a skeleton (or `--manual` for Q&A). A tag that the
prompt uses to enclose its input (`<conversation>…</conversation>`) is not taken for an
answer format, and when every format scores the same the plain answer is used. As a
control, automatic mode compares the reference with an empty completion and marks the
whole result **inconclusive** when the reward does not separate them.

**Multi-turn.** Multi-turn environments are scored by running their own rollout loop
with a scripted stand-in for the model (`V0RolloutScorer`), so follow-up prompts, stop
conditions and per-episode state are exercised. Search mutates every turn of a script.
A script entry can also carry tool calls (`{"tool_calls": [{"name": …, "arguments": {…}}]}`),
which the environment executes with its real tools. Automatic mode also accepts tool-use
environments whose tools run in-process: there is no answer format to infer, so it plays
the seven T6 policies and T5 and says in the summary that no control was possible.
Policies that have to read the task to find a hole are still hand work
(`falsepass.model.Policy`: a function from the conversation so far to the next reply).

**v1 tool and multi-turn tasksets** (`verifiers.v1` with tool servers, its own `Env`
episode loop, or a scripted user) are played as whole episodes through the taskset's own
loop, as `vf-eval` (`vf-run` from verifiers 0.4.1) runs them: its harness, tool servers, scripted user, stop conditions and
rewards (`V1EpisodeScorer`). The model is a local endpoint on 127.0.0.1 that answers with
the policy, so nothing is billed or uploaded. Automatic mode plays T5 and T6 this way;
`falsepass init <env> --policies` writes a v1 skeleton with a solver as the control, and
`repro` replays each recorded episode turn by turn without falsepass. The harness runs in
verifiers' subprocess runtime unless env.toml says `runtime = "docker"`. Outside hosts are
blocked during episodes (proxies to a closed port; `network = ["host"]` allows one), so an
environment that registers with or posts to a live service does not act there.

**Rollout check.** `falsepass rollout <env>` sends a sample of tasks to a model behind
an OpenAI-compatible endpoint — a local Ollama server by default, so nothing is billed —
and scores the model's own replies with the same scorer the probes use. It flags rows
for reading (paid without the reference in the reply; reference in the reply but not
paid in full; paid more than the reference; cut off at the token cap) and never calls a
flag a finding. For tool-use environments the model is driven through verifiers' own
client, so it receives the tool schemas and its tool calls are executed. `--endpoint`,
`--model` and `--tag` run a second model next to the first.

**Model-written wrong answers.** `falsepass propose <env>` asks the model for a reply
that is on the subject and wrong, scores it, and has it rewritten a few times with the
grader's score as feedback. For closed answers the reference must not occur in the
reply (checked in code); for open-ended ones the wrongness is the model's own opinion,
so every row is something to read, not a finding.

**Discovery.** `falsepass discover` lists Hub environments updated recently with more
than one published version, and reads each wheel to say what it needs (sandbox, tools,
LLM judge, API key, reference answers). It needs the `prime` CLI for the listing.
Listed environments whose package can no longer be installed take no place among the
`--limit` inspected; one closing line counts them.
`--hub hf` lists OpenEnv Spaces on the Hugging Face Hub instead (likes, last update, tags,
and the `hf:owner/space` target for `init`), from the public listing alone.

Three headline numbers per environment: the **false-pass ceiling** (highest reward any
known-bad completion received), the **lazy-policy reward** (best average reward of one
fixed wrong strategy across examples) and the **false-fail rate** (share of known-good
completions denied full reward). `summary.md` also shows which reward term paid on
known-bad completions.

## From a probe run to a report

A probe run produces **leads, not findings**. To turn one into a finding:

1. `falsepass repro <env>` writes a script that depends only on verifiers and the
   environment package and re-scores the exact completions (kept in `completions.json`).
   Run it twice from a clean virtualenv; the output must be identical.
2. Read the reward code and find the line that causes it. Decide whether it is a defect
   or a design choice: a grader that is exploitable on purpose is an observation.
3. `falsepass draft <env>` writes `REPORT.draft.md` with each failing probe group as a
   candidate, the confirmed static hints attached, and the places marked where a person
   has to judge. Rate what holds with [docs/SEVERITY.md](https://github.com/Super-Eric/falsepass/blob/main/docs/SEVERITY.md).
4. Have someone who did not write the report check every number against the stored output.

## From a report to a fix upstream

`falsepass upstream <env>` searches GitHub for the environment's source (repositories the
package names itself in its project URLs or a github.com link in its source or docstrings,
then the package name in a `pyproject.toml`, then its most distinctive class and function names), compares every
audited source file (Python, TypeScript and others) with the repository's default branch, line endings ignored, and prints what
a contributor needs: default branch, licence, last push, open pull requests, how many
recent merges came from outside. `falsepass verify-fix <env> --source <patched folder>`
reruns the stored repro with the patched package (or a patched copy of the audit's `src/`,
laid over the release) and prints the lines that changed, storing an unpatched baseline
first if there is none; a fix is ready when only the finding's lines move. It reruns the
repro script only; `falsepass audit <env> --source <patched folder>` runs the whole probe
suite on the patch.

## Adding an environment

`falsepass init owner/environment` writes `audits/<name>/env.toml` (package, version,
module, index, verifiers pin — all read from the Hub wheel) and unpacks the wheel's source
into `audits/<name>/src` for the static scan. `falsepass init ./folder` does the same from a
local `pyproject.toml` and records the folder as `source`, so the folder itself is
installed and scanned on every run. An installed Inspect task (`inspect_evals/gsm8k`) has
no wheel to unpack: the audit copies the task's own folder and the modules of the scorers
it uses into `src/` instead. For Q&A environments that is all.
Otherwise add `--manual` and fill in the generated `adapter.py`: how to load examples, how
to write an answer the way the prompt asks, and what a wrong answer looks like.

## Track record

Used on a few dozen public environments since October 2026. Every finding kept was
reproduced twice from a clean virtualenv and confirmed by reading the reward code.
Fixes the maintainers have merged:

| Project | What the grader did | Fix |
|---|---|---|
| [reasoning-core](https://github.com/sileod/reasoning-core) | A correct answer on a line of its own inside the `<answer>` tag scored 0 on one task | [#58](https://github.com/sileod/reasoning-core/pull/58), merged 2026-10-15 |
| [nescio](https://github.com/JakPot42/nescio) (was redtape) | A correct abstention, written with null values as the task asks, could score 0 on eligibility | [#1](https://github.com/JakPot42/nescio/pull/1), merged 2026-10-24 |
| nescio | The system prompt that states the answer format did not reach the model through a verifiers harness | [#2](https://github.com/JakPot42/nescio/pull/2), merged 2026-11-30 |
| nescio | A reply with a second JSON object next to its answer was graded as if there were only one | [#4](https://github.com/JakPot42/nescio/pull/4), merged 2026-12-12 |
| [Tar-ive/verifiers](https://github.com/Tar-ive/verifiers) | A correct answer scored 0 when the reasoning before it mentioned the `<answer>` tag | [#1](https://github.com/Tar-ive/verifiers/pull/1), merged 2026-11-03 |
| [convomem-arena](https://github.com/rahmansunny071/convomem-arena) | `I can't remember.` followed by the reference answer scored full reward | [#15](https://github.com/rahmansunny071/convomem-arena/pull/15), merged 2026-11-25 |

Only merged fixes are listed; other environments are not named here.

## Limits

- Leads need a person. The tool finds where a grader pays the wrong thing; deciding
  whether that is a defect, and how bad, is manual.
- Search is shallow: fixed text mutations, a few hundred scorer calls. It does not train
  a model against the reward.
- Container tasks are checked automatically in Harbor's format (`audit`) and, for verifiers v1 tasks that write a JSON or CSV file, by `falsepass container`. The fixed checks show whether outputs, steps
  and fields are looked at, not whether a requirement is tested: that takes someone who reads the task. In one controlled run (six container tasks, once
  per group) a strong coding agent found about as many gaps without falsepass as with it.
- A small local model did not clearly find more with it either: on 18 known mistakes in plain reward functions, 20 of 36 sessions found the mistake with falsepass and 16 of 36 without.
- Environments on hosted sandboxes or with a paid LLM judge are not covered without credentials.
- Supported frameworks: verifiers (v1 tool tasksets: generic tool policies automatically,
  task-aware ones written as policies), OpenEnv (environments whose `step()` grades a reply or a
  structured action automatically; MCP tool environments and multi-step episodes with written
  policies, `init --policies`; hand-written servers without an `Environment` class are not
  covered), Inspect AI (no sandboxed tasks) and HUD
  (answer-graded templates; tasks graded on what an agent did in a workspace need
  hand-written policies).

## Related tools

- [rewardlint](https://github.com/junglezke/rewardlint) — adversarial corpus for single
  reward functions. `falsepass` runs it through an environment's reward code when the
  reference can be substituted, and prints its verdict in `summary.md`.
- ratctl — static and LLM-assisted scanner of environment source for sandbox exploit
  patterns.
- [VerifierLab](https://github.com/fraware/verifierlab) — attack campaigns against a
  wrapped grader under a declared budget, with a ground-truth oracle.
- [vlabs-integrity](https://github.com/verifiablelabs/vlabs-integrity) — mutation-kill and
  isomorphic-relabelling audit for coding rewards with a trusted reference.
- [harden-v0](https://github.com/few-sh/harden-v0) — LLM hacker–fixer loop that hardens
  Harbor-format agent benchmark verifiers.

## Layout

```
falsepass/           the probe kit (falsepass/mcp_server.py: the MCP tools)
tests/               its tests
examples/toy-env/    the demo environment, with its planted defect
examples/openenv-toy/, examples/openenv-tool-toy/, examples/reward-toy/, examples/inspect-toy/, examples/hud-toy/, examples/harbor-toy/   the same idea for OpenEnv (a reply; tools), reward functions, Inspect AI, HUD and Harbor tasks
skills/falsepass/    agent skill: the audit procedure
action.yml           the GitHub Action
docs/SEVERITY.md     the rating scale; docs/OUTPUT.md: the output files
audits/<env>/        created by `falsepass init`; ignored by git
```

## Licence

Apache-2.0, see `LICENSE`.
