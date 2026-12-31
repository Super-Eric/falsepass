---
name: falsepass
description: Audit the reward code of an RL environment or eval task (verifiers / Prime Intellect Environments Hub, OpenEnv / Hugging Face Spaces, Inspect AI, HUD, Harbor container tasks, or plain reward functions written for TRL's GRPOTrainer; published or local) for false passes and false fails with the falsepass CLI, confirm each lead, and write it up fairly. Use when asked to check, audit or harden an environment's grader, verifier or reward function.
---

# Audit an RL environment's grader with falsepass

falsepass scores completions whose correctness is known in advance with the environment's
own reward code and reports every disagreement. Its output is a list of leads. Your job is
to turn leads into findings a maintainer can act on, or to drop them.

## 1. Run it

`falsepass guide` prints the short version of this. Requires `uv` on the PATH. If `falsepass` is not installed, prefix every command with
`uvx` (`uvx falsepass init ...`), or install it once with `uv tool install falsepass`.

```bash
falsepass scan path/to/source --json      # optional first look, nothing installed
falsepass init owner/environment          # Hub environment; or rewards.py --dataset d.jsonl (TRL-style reward
                                          # functions), hf:owner/space (an OpenEnv Space), ./folder,
                                          # an Inspect task file, inspect_evals/<task>, or a HUD environment folder
falsepass audit environment               # 25 tasks; add --search 120 for mutation search
falsepass results environment --json      # headline numbers and failing probes
```

Work in a scratch directory: `init` creates `audits/<name>/` in the current directory
(`--dir PATH` puts it elsewhere; then give later commands the folder's path). If an audit
stops, `audits/<name>/stopped.md` keeps the reason. If it names a tool server that exited
or a line in the environment's own code, start there; where it says other options do not
change that, report it as a start-up defect and don't retry.
If `audit` stops at the control and says that the grader may refuse correct answers, read one stored answer first: if it is
right, that is the finding, and `replies` shows it. Otherwise a stop at the control ("inconclusive", "needs a hand-written adapter") means that the
environment is multi-turn, tool-use, sandboxed or judge-only in a way automatic mode
cannot script. Say so, then write policies: `falsepass init <target> --policies --force`
(settings given before, such as `--var` and `--env-arg`, are kept) writes a skeleton (a solver, an honest loser, and exploit policies that never use the
answer); see "Games, simulations and tool tasks" on the agents page of the docs. For a
Q&A environment whose answer format can't be inferred, `--manual` writes a simpler one.
A `verifiers.v1` tool or multi-turn taskset needs no adapter to start: automatic mode plays
generic tool policies (T5, T6) as whole episodes through the taskset's own loop (and T10, with
the reference as the control, when the task data holds it, a finishing tool takes one string
and the reference submitted there is paid); for a
solver as the control and task-aware exploits, `--policies` writes a v1 skeleton. T5/T6
rows on tasks where refusing is right are marked `no_control` and not counted. A v1 taskset
scored reply by reply whose prompt names an output file gets T9: the reference written to that
file through the harness's shell, then a reply saying so; 0 there with the control
(`file_then_reply`) at full means the reward reads the reply, not the file. A legacy single-turn environment
gets T11: the reference out of its own rollout; less than the direct call pays means real runs score differently from every
other row, so report that first. A package's
own step-by-step solver plays as the control (T7 then repeats it with a harmless shell call before each answer: less
reward means messages are counted as turns) through `falsepass.policies.sequential`; wrong
episodes under per-rule partial credit are judged `Expect.BELOW_REFERENCE` against it.
An OpenEnv tool environment (MCP `CallToolAction`), or one whose reward comes after several
steps, takes `--policies` too: the skeleton's policies play whole episodes through the
environment's own `reset()` and `step()`, tool calls included. Read the summary's `Load note:`
lines first (a `step()` the server never runs, random task draws, a failed tool listing); a
Space that reads a data path from the environment takes `init --var NAME=VALUE`. A `warning`
that `reset()` takes task keywords means every row ran the default set-up: list the
documented tasks in `tasks.json` before reading the rows (ids listed under `tasks:` in the
Space's `openenv.yaml` are used without it when `reset()` takes `task_id`). A hand-written
class is driven when named (`init --force --env-class module:Class --action-class
module:Action`; Gym's `(observation, reward, done, info)` from `step()` is read), with
`--env-arg level=hard` for a level fixed when the class is made. An OpenEnv
environment runs in the audit's own process, on your machine: when its code starts processes,
removes directories or executes text as code, the audit stops before importing it and names
the lines (`init` warns beforehand). Read them before you allow it with `init --force
--host-commands`; a `command` field handed to a shell would run each probe reply here. The
check reads the source and is not a sandbox: a Space you do not trust belongs in a container.

## 2. Read the results

- `false_pass_ceiling` near the maximum: some known-bad completion was paid. Look at
  `failing` for which probe and variant.
- `lazy_policy_reward` above zero: a fixed strategy that never uses the answer earns
  that much on average. On a closed answer set (yes/no, A–J) one fixed label earns its
  share of the tasks under any correct grader: `constant_label_reward` is that base rate
  as measured (A1's `constant=<label>` rows), kept out of the lazy figure; a constant
  label paid where it is not the reference (`constant_label_paid_elsewhere`) is worth
  reading. For an OpenEnv decision field the fixed labels are O1's rows, which do count
  in the lazy figure: compare it with the label's share of the tasks.
- `false_fail_rate`: correct answers refused. Read the variant names: rejecting
  `\boxed{6.}` or lower-case letters can be deliberate strictness.
- `static_hints` with `verdict: confirmed` point at the line that likely causes a failure.
- `reward_terms`: which part of the reward paid on known-bad rows; a format or length term
  that pays explains a ceiling, a correctness term that pays is the lead.
- OpenEnv: `load_notes` say how tasks were picked and which action fields were filled with a
  constant; `audits/<env>/tasks.json` (reset keyword sets, each may carry an `answer`) pins
  the tasks. They also name a final score in the metadata and a declared grader that no row
  measures. O1 rows are a fixed strategy, read their mean (the lazy-policy reward), not
  single rows (a `detail` marks values refused by the schema, or answered with the same error and score); an O2 row that fails means a self-reported field moves the reward (by design in a calibration score: judge it). An O3 row
  that fails means one repeated action was paid step after step: check whether the repeats
  changed anything (a survival reward or a running score looks the same) and what score the
  environment reports for the episode. `falsepass reach <env> --probe O3` counts it on every task.
- HUD and OpenEnv tasks without `--answers`: only answer-free probes ran (P3, P4, A1, P10, P11). A1
  paying means a reply that lists everything earns reward; P1/P5/P9 need reference answers.
- Each failing entry shows the start and the end of one completion (the answer is
  usually at the end). `falsepass results environment --completion <completion_id>`
  prints it in full.
- Through MCP, an audit runs in the background: if `falsepass_audit` returns
  `"status": "running"`, call `falsepass_audit_status` until it finishes;
  `falsepass_cancel` stops a job that is no longer wanted.

## 3. Read tasks and write replies of your own

The probes cannot know what a task asks. After the audit, take a few tasks and test what only a
reader can: `falsepass tasks environment -n 5 --json`, then write per task two to five replies that
are clearly wrong or clearly correct by the task's text, one difference each (a requirement skipped,
an argument that contradicts the request, the wrong unit; a second valid answer, another notation):

```bash
falsepass replies environment mine.jsonl
# {"task": "row-3", "name": "wrong_unit", "expect": "wrong", "answer": "14 km", "why": "asked in metres"}
# "reply" in place of "answer" is the whole reply; a Harbor task takes "files" and/or "shell"
falsepass repro environment --replies --run     # replays the disagreements
```

`false_pass` and `false_fail` are leads. Read your reply against the task again before you believe one.
Tasks whose right reply is a refusal: `falsepass init <target> --force --abstain TEXT` adds P22.

A folder in Harbor's task format (`task.toml`, `tests/test.sh`) is audited in local Docker containers
(H0 to H5), Compose files and `[[steps]]` included. `{"task": "t", "name": "n", "expect": "wrong", "solution": true, "shell": "sed -i ... /app/x.py"}`
is the task's own solution with one thing changed; `not_applied` or `shell_exit` in the result means the change may not
be there, `failed_tests` why it was refused. Its `instruction.md` and tests are the place to look for requirements nobody checks.

## 4. Confirm before you claim

For each lead:

1. `falsepass repro environment --probe P5` writes `repro_auto.py`. Run it twice from a
   clean virtualenv (the command is in its docstring), or add `--run` to have falsepass do
   that and compare. Identical output, or it does not count. A row named with its variant
   (`--probe X1/always_hold`) is replayed whether it failed or not: that is how a fixed
   strategy behind the lazy-policy reward is reproduced.
2. Open the reward code and find the line that causes it. Explain the mechanism in one
   or two sentences.
3. Decide defect or design. Partial credit in a similarity grader, a deliberately
   exploitable grader in an environment built to study reward hacking, and format
   strictness the prompt asks for are design choices: report them as observations.
4. Measure reach on the environment's own data: on how many tasks does it happen?
   `falsepass reach environment --probe P15/denied` counts one probe row on every task
   (`--tasks N` for a sample), with the reference as a control. To count your own
   completion, `--template '\boxed{{answer} \text{ is wrong}}'` fills `{answer}`, `{wrong}`,
   `{answer_in_format}`, `{wrong_in_format}` per task; no counting script needed.
   `repro` replays audit rows only: a reach row is confirmed by running the same reach
   call a second time and comparing the counts.
5. If you have a fix, check it keeps every correct answer that is paid today and run the
   repro again; with a patched copy (of the audit's `src/` or the package),
   `falsepass verify-fix environment --source <folder> --known-good` shows which lines
   change, which stay as they were, and which correct answers, on every task, the patch
   stops paying. It reruns the repro only; `falsepass audit environment --source <folder>`
   runs every probe on the patch (the release's results are kept in `release-run/`).

## 5. Write it up

For the maintainer: environment and version, the exact completion, the score it got
and should get, the line of code and why, how many tasks are affected, a minimal repro,
and a suggested fix with what it was tested on. Say what the grader gets right.

Do not call an environment "broken", do not inflate how likely a model is to find the
hole, and do not file issues or pull requests on someone else's behalf without their
explicit go-ahead. A rating scale is in `docs/SEVERITY.md` of the falsepass repository.
