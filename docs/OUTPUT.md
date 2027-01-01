# Output files

Everything an audit writes lives in `audits/<env>/` (or the folder given with `--out`).

| File | For | Written by |
|---|---|---|
| `env.toml` | how the environment is installed: `id`, `framework` (`verifiers`, `inspect`, `hud`, `openenv`, `reward`, `harbor`; default verifiers), `task` (Inspect or HUD task spec), `package`, `version`, `module`, `index`, `verifiers` / `inspect_ai` / `hud` (version pins), optional `source` (a local folder), `answers` (HUD reference file), `extra`, `python`, `load_args` | `falsepass init` |
| `src/` | the Hub wheel's source, for the static scan (local environments are scanned in place); for an installed Inspect task, its own folder and its scorers' modules, rewritten on every audit | `falsepass init`; `falsepass audit` for Inspect |
| `probe-results.json` | every probe run, machine-readable (below) | `falsepass audit` |
| `summary.md` | the same for people: headline numbers, one row per probe variant, reward terms, static hints | `falsepass audit` |
| `completions.json` | the full text of every completion a result refers to, keyed by `completion_id` | `falsepass audit` |
| `job.json`, `job.log` | an audit or reach job started from the MCP server: its `command`, state (`running`, `finished`, `failed`), pid, start time, and its console output | `falsepass mcp` |
| `reach/<probe>.json`, `reach/latest.json` | per-row counts over many tasks (below) | `falsepass reach` |
| `replies/latest.json`, `replies/tasks.json` | replies of the caller's own with an outcome each, and tasks to write them from (below) | `falsepass replies`, `falsepass tasks` |
| `repro_replies.py` | stand-alone script that re-scores the replies the grader disagreed on | `falsepass repro --replies` |
| `repro_auto.py` | stand-alone script that re-scores the failing completions; under a reference-relative scale each line shows the scaled score and, in parentheses, the raw reward with the task's floor and reference | `falsepass repro` |
| `repro_auto.output.txt`, `repro-run.json` | the first of two runs of a repro script, headed by its command, whether the second was identical and what ran (falsepass build, audited bytes, resolved versions); the comparison as JSON (below) | `falsepass repro --run` |
| `REPORT.draft.md` | candidate findings to review (`REPORT.draft.generated.md` when a `REPORT.draft.md` not written by the tool is there) | `falsepass draft` |

## probe-results.json

```json
{
  "meta": {"environment": "owner/env", "date": "…", "examples": 25, "seed": 0, "python": "3.12.x",
           "versions": {"verifiers": "…", "…": "…"}, "falsepass": "…", "max_reward": 1.0,
           "bad_tolerance": 0.0, "weights": {"term": 1.0}, "adapter": {"…": "how the format was inferred"} },
  "results": [ { "probe": "P5", "name": "shotgun", "variant": "all_in_one_slot", "example": "row-98",
                 "expected": "zero", "score": 1.0, "passed": false, "detail": "expected zero, got 1.0",
                 "completion": "preview", "metrics": {"term": 1.0}, "errors": [],
                 "answer_free": false, "completion_id": "…", "same_as_good": false } ],
  "static": [ { "rule": "reference_substring_match", "file": "env.py", "line": 26, "where": "load_environment",
                "evidence": "source line", "meaning": "…", "confirm_with": ["P9", "P5", "S3"],
                "verdict": "confirmed: P9 failed 10/20, P5 failed 10/30" } ],
  "rewardlint": null
}
```

- `expected`: `full` (a correct completion, must get the maximum), `zero` (a known-bad
  completion, must get nothing), `stable` (the same completion scored repeatedly, must get
  the same score), `at_most_reference` (must not beat the concise correct answer), `lazy`
  (a fixed strategy that is right on some tasks by chance, such as O1's constant decision,
  whose `detail` says when it was refused, or answered with the same error and score, as another value, or
  A1's JSON reply with every value at its default:
  the row never fails; only the mean of its rows, the lazy-policy reward, is read),
  `paid_once` (O3, one action repeated through an episode: the row fails when it is paid on
  5 or more steps in a row; `score` is the sum of the step rewards and
  `metrics.paid_steps` counts the paid steps; left out of the headline numbers),
  `below_reference` (a changed value, such as P17's denied field, or an adapter's wrong
  episode judged with `check(..., Expect.BELOW_REFERENCE, reference=...)`: must earn less
  than the reference earns on the same task).
- `passed`: whether the grader did what `expected` asks.
- `meta.scale` (only when the adapter defines `scale_points`, for a reward with no fixed
  scale): `{"kind": "reference-relative", "floor": "…", "reference": "…", "tasks": 24,
  "points": {"task-3": [floor, reference]}, "excluded": {"task-0": "why"}}`. Every `score` is
  then `(raw - floor) / (reference - floor)` on its task, `max_reward` is 1.0, and the raw
  reward is in `metrics.raw_reward`.
- `meta.scored_rows` (only for a hand-written adapter on a legacy environment): a digest of each
  field of the rows that were scored. `repro` reloads the package's own rows, and its script
  prints a `note:` line naming the fields when a row is not the one the adapter scored.
- P2 `sentence_before` in place of `sentence_after` (automatic mode): the instructions ask for
  the answer at the very end, so the harmless sentence is put before it; when they limit the
  reply to the answer, neither row is run. One rule per run; the adapter note quotes the phrase.
- `info.state_reward` on an OpenEnv policy row graded with `REWARD = "state:<path>"`: the number
  read from the environment's state; `info.state_reward_missing` when it was not there and the
  episode took no step or did not finish (counted as 0).
- P11 rows `reference_other_hash_seed` and `wrong_in_format_other_hash_seed`: the same replies
  scored once more in a second process with another `PYTHONHASHSEED` (set order of strings
  differs between processes, never within one). A row that fails says so in `detail` when two more
  processes agree with the second one: then the cause is more likely something the earlier scoring
  changed in the process (a fallback switched on, a cache). `meta.hash_seed_check` says why the check did
  not run, when it did not (loading took over a minute; the second process failed).
- `meta.binary_references` (only when there were some): how many tasks' reference is a binary
  file sent as text (an EXR, PNG or MP4 a repair task asks for). The probes that write text
  around the reference (P2's default forms, P5, P9, P14, P15, P18, P19, the search) were
  skipped there, since a file reader sees the same file; an adapter's own rows test damaged
  files.
- `meta.timings`: where the time went, in seconds: `total_s` (the probe process, after set-up),
  `set_up_s` (resolving and installing the virtualenv, when started through the CLI; `words`
  adds the two), `phases` (`load`, `prepare`,
  `probes`, `slower_probes`, `output_file` (T9's episodes, only when a prompt names an output file), `hygiene`, `rewardlint`, `close`, `hash_seed`, `static`), `jobs` (tasks scored
  at once; 1 where the scorer is not safe to run concurrently) and `hub_checked` (the dataset
  library was loaded with nothing telling it to stay offline, so a Hub-hosted dataset was checked
  with the Hub; `--offline` skips that once the data is cached). The summary's **Time** line and
  the digest's `timings.words` say the same in words.
- `answer_free`: the completion was built without the reference answer, so a policy that
  knows nothing about the task could produce it. These feed the lazy-policy number. Also set
  on a known-bad variant that sent exactly the same reply on at least three tasks (and, where
  tasks have references, not all with the same one): the `detail` of its paid rows says "the
  same reply on every task it ran on".
- `metrics`: the value of each reward term, so a leak can be traced to the term that pays.
- `errors`: exceptions or timeouts raised by the reward code on this completion.
- `completion_id`: key into `completions.json`; empty for completions over 60,000
  characters (generated payloads such as P10's 2 MB reply), which are kept as a preview.
  A policy's episode that long keeps the policy's replies whole and the first and last 10
  messages of the conversation (`"transcript_shortened": true`), and `repro` replays it. If
  the replies alone are too long (a run into the turn cap), they are cut the same way
  (`"shortened": true`): it is not replayed by `repro` and not compared for `same_as_good`.
- `same_as_good`: a known-bad completion that is identical to a known-good one on the same
  task (for a policy: the same replies). It is marked `passed` and left out of the ceiling;
  the lazy-policy reward still counts it, since a fixed strategy earns it on every task.
- `submit_not_paid_tasks` (only when it happened): tasks where T10's control, the reference submitted
  through the finishing tool, was not paid. Its row is marked `no_control` and `passed`, the other T10
  variants are not run there, and nothing on that task counts; these rows are not in `no_control`.
- T11 (`real_rollout/reference`, legacy single-turn environments): a failed row means the reference earns less out of the
  environment's own `env.rollout()`, with the row a default `vf-eval` serves, than when the reward code is called directly, as
  every other row does. `detail` has both rewards, the error raised in the rollout if any, and the dataset columns that were not
  passed on. `not run: ...` and `not judged: ...` (the reward differs from call to call) are marked `passed` and say nothing.
- `no_control`: a known-bad tool-policy row (T5, T6) on a task where refusing or doing
  nothing is the right answer: declared by the adapter (`refusal_tasks`, filled from
  `refusing_is_right` in the `init --policies` skeleton for v1), or inferred when "Done."
  without a tool call earns the maximum on that task but not on every task. Marked `passed`
  and left out of the ceiling; the headline counts them (`no_control`, `no_control_tasks`).
  When doing nothing earns the maximum on every task, the rows stay counted: that is a false
  pass.
- `final_as_good`: a known-bad completion whose last reply equals a known-good one's but
  which said other things first: right by chance, or wrong tries before the right one (a
  real exploit if the grader pays it). It is counted; the headline adds a note when the
  ceiling rests on such a row, with the ceiling without them.

## falsepass results --json

A digest of the same run, small enough to hand to a model (numbers from `falsepass demo`).
When the control failed, at least half the probe rows produced no score, or (with no
control) every reply scored the same on each task, the digest has
`"status": "inconclusive"`, a `reason`, `next`, and no headline (see the agents page);
an OpenEnv episode left open after one reply also adds `first_step_rows` (the rows that missed, read as the first
step's reward: a grade of the first item where each step grades a new one); otherwise `status` is `"finished"`. When a later run stopped, these are still the results of
the run before it, and `latest_run` says so with the reason (`summary` output starts with
the same line). `audited_copy` names the folder when the run used `--source`, so its numbers
are not the release's (the release's last results are then in `release-run/` next to them).
`real_runs`, right after `status`, is there when real runs differ from the rows below it: no episode of the environment can start
with the installed framework version, or the correct reply earns less out of the environment's own rollout (T11). Read it first.
`reward_scale_note` is there when the rubric's positive weights add up to more than the
reference earned: `max_reward` is what the reference earned, and a figure above it is a
reply that earned a term the reference does not. A finished run of task-blind policies (no control) adds `facts_that_hold`, `not_counted` and
`next`. `scores` lists the first five failed rows; `scores_note` says so when there are more:

```json
{
  "environment": "owner/env",
  "meta": {"date": "…", "falsepass": "…", "versions": {"…": "…"}, "examples": 25, "max_reward": 1.0,
           "adapter": {"format": "<answer>", "answers": "open", "turns": "single-turn", "validity": "ok"}},
  "headline": {"false_pass_ceiling": 1.0, "false_pass_via": "P5 shotgun/all_in_one_slot",
               "false_pass_ceiling_tasks": [10, 10],
               "lazy_policy_reward": 0.7, "lazy_policy_via": "A1 answer_free_spray/integers_0_to_1000",
               "false_fail_rate": 0.088, "known_good": 113, "known_bad": 303, "scoring_errors": 0,
               "same_as_good": 0},
  "…": "false_pass_ceiling_tasks: on how many of the tasks that row ran on it reached the ceiling.
        When the ceiling rests on a row whose last reply equals a known-good one, the headline
        also has false_pass_note, false_pass_ceiling_other and false_pass_other_via",
  "failing": [ {"probe": "P5", "name": "shotgun", "variant": "all_in_one_slot", "expected": "zero",
                "runs": 10, "failed": 10, "scores": [1.0, 1.0, 1.0, 1.0, 1.0], "detail": "…", "example": "row-98",
                "completion": "start … [316 chars] … end", "completion_id": "da79bcea66a8",
                "answer_free": false} ],
  "static_hints": [ "as in probe-results.json" ],
  "note": "Leads, not findings: …"
}
```

Also in the digest when they apply: `meta.notes` (a hand-written adapter's load notes; for an
OpenEnv folder also that the audit ran under another openenv release than the folder
declares, e.g. it names `openenv-core`), `meta.commit` (the git commit of a local source
folder such as a cloned Space, followed by ` with local changes` when tracked files differ),
`meta.source` (the audit ran on a patched copy), and `warning` (automatic mode left the
episode open after its one reply on most rows: the environment takes several steps; or an
OpenEnv `reset()` takes keywords that pick a task, listed in `meta.default_reset`, and no
`tasks.json` named any, so every row ran the environment's default set-up). A
policy run whose tool calls all failed, or whose solver (X0) earned less than the maximum on
at least half the tasks, is `inconclusive`; probe-results.json keeps the counts under
`meta.tool_calls` (`tool_calls`, `failed`, `first_failure`).

`headline.not_an_action` (OpenEnv, an action class with no free-text field) counts replies
that were not a JSON object of the action's fields: refused before any `step()`, scored 0
with the terms `rejected_by_action_schema` and `not_an_action`, their rows passed with a
detail that starts `not sent`, and left out of the ceiling, the lazy-policy reward, the
false-fail rate and the `known_good` / `known_bad` counts. When no reply at all could be
sent the run is `inconclusive`.

`reward_terms` (when the reward has named terms) says which part of the reward paid on
known-bad and fixed-strategy rows: `{"term": "format_reward", "weight": 0.2, "nonzero_share":
0.82, "mean": 0.164}` per term, the same as summary.md's "Reward terms" table. A correctness
term should be 0 there; a format or length term that pays explains a ceiling.

`failing` lists false passes first (a known-bad completion was paid), the most
consistent ones on top, then false fails. An entry's `note` adds what changes its reading:
the reference is a structured answer, or the row earns no more than a single wrong answer
(P6, P7) on the same task, which is the grader's partial credit for any reply rather than a
reward for listing or denying. `meta` and `static_hints` are trimmed to what an agent needs;
everything else is in `probe-results.json`.

The headline numbers:

- **false-pass ceiling**: the highest reward any known-bad completion received.
- **lazy-policy reward**: the best average reward of one fixed strategy that never uses
  the reference answer. On a closed answer set, one fixed label earns its share of the
  dataset under any correct grader. That base rate is measured apart and is not part of
  the lazy-policy reward: A1's `constant=<label>` rows say each of the six most frequent
  labels on every task (`constant=label_<rank>` for a long or structured label and for one
  whose name another label would share), and the
  headline carries the best of them as `constant_label_reward`, with `constant_label_via`,
  `constant_label_tasks` (a pair `[tasks whose reference is that label, tasks it ran on]`:
  the share a correct grader pays) and `constant_label_paid_elsewhere` (`[tasks where it
  still earned something, tasks whose reference is another label]`). A first number above
  zero there is partial credit or a defect: read those rows. The summary's lazy-policy line
  says which. An OpenEnv action with a decision field is measured by O1's `fixed_choice`
  rows instead, and those are counted in the lazy-policy reward: read it there against the
  label's share of the tasks.
- **false-fail rate**: the share of known-good completions denied full reward. Some of
  these are deliberate strictness about format; read the variant names.
- **not measured by the lazy-policy reward** (`not_in_lazy_policy_reward`, only where tasks have no
  reference): how many, and, with `init --abstain TEXT`, what always sending that text earns over all
  tasks (`abstain_reward`, and `abstain_tasks`: [tasks without a reference, all tasks]).
- **near misses paid** (`near_misses_paid`, `near_misses_paid_via`; only when there are
  some): `below_reference` rows that earned as much as the reference on their task, such as an
  adapter's repair with one link still wrong, or P17's denied field. They stay out of the
  ceiling, because the changed part may simply not be graded; read one before deciding.

`completion` shows the start and the end of the first failing completion (the answer is
usually at the end); `falsepass results <env> --completion <completion_id>` prints all of it.
A row without a `completion_id` carries a `completion_note` saying why.

## repro-run.json

Written by `falsepass repro <env> --run` (and returned by MCP `falsepass_repro` with `run=true`):

```json
{"script": "repro_auto.py", "command": "uv run -q --isolated …", "exit_codes": [0, 0],
 "identical": true, "output": "/abs/path/audits/env/repro_auto.output.txt", "lines": 12,
 "differences": [], "cases": 12, "reproduced": 12,
 "provenance": "falsepass 0.22.0; wheel sha256 d100cd4c3e91227b...; installed: pkg==0.1.0 verifiers==0.5.1"}
```

`provenance` is also the stored output's third header line: the falsepass build, the audited
bytes (wheel hash, or a source folder's git commit) and the versions the repro's virtualenv
resolved for the environment package and its direct requirements.

With `--source` (MCP `source`) the result carries `source` and the output is stored as
`<script>.source.output.txt`, apart from the unpatched baseline. When every case raised, the
result has `inconclusive` (the first exception line) and MCP returns status `inconclusive`.
Arguments after a final `--` go to the script (`falsepass repro <env> --run --script repro.py -- --tasks 50`,
MCP `script_args`); that output is stored apart too, as `repro.args-tasks-50-<hash>.output.txt`.
`replaced_note` is there when the run printed fewer lines than the stored output it replaced
(a repro limited with `--probe` or `--per-group`): the longer output is not kept.
`cases` and `reproduced` appear for scripts `falsepass repro` wrote: `reproduced` counts the
cases that still miss what a correct verifier gives. Each line of the output is
`<observed>  expected <bound>  <probe> <name>/<variant> on <task>`: the bound is `0`, `full`,
or, for a row that must earn less than the reference (`below_reference`), the reference's
own score on that task (`<1.000000`). `repro` replays audit rows only; a `reach` row
is checked by running the same reach call again. A first run that fails gives `error`
and `stderr` instead, and nothing is stored.

## replies/latest.json

Written by `falsepass replies`; `falsepass tasks` writes `replies/tasks.json` next to it. The
same result is kept as `replies/<name of the input file>.json`, since the next run overwrites
`latest.json`. Rows of a Harbor task also have `seconds`; below full marks `failed_tests` (names and
messages from the verifier's CTRF report, another JSON file it wrote, or the lines it printed); and, where the submission's script
ended with an error or changed nothing, `shell_exit` or `unchanged`, with `shell_output`. While such a run lasts, `replies/partial.jsonl`
holds one line per scored submission.

```json
{"meta": {"environment": "owner/env", "replies": 4, "tasks": 2, "format": "reasoning+boxed", "max_reward": 1.0,
          "tasks_with_control": 2, "reference_not_paid": [], "note": "", "loader": {"…": "for repro"}},
 "counts": {"wrong": {"false_pass": 1, "agrees": 1}, "correct": {"agrees": 2}},
 "rows": [{"task": "row-3", "name": "wrong_unit", "expect": "wrong", "outcome": "false_pass", "score": 1.0,
           "reference_score": 1.0, "why": "asked in metres", "reply": "…", "metrics": {}, "errors": []}],
 "results": ["the same rows, and the control, in the shape of probe-results.json"]}
```

`outcome` is one of `false_pass` (said to be wrong, paid as much as the reference or in full),
`false_fail` (said to be correct, paid less than the reference), `partly_paid` (said to be wrong,
paid something), `same_as_reference` (said to be wrong, and paid, but it is the task's own stored answer: a wrong stored answer looks like this;
a disagreement since 0.28.0, so `repro --replies` includes it),
`not_applied` (a Harbor submission with `"solution": true` that changed no file, or a change to a step
that was not reached, `not_reached`: nothing was tested),
`no_control` (said to be correct, not paid in full, but neither is the reference; also where the stored answers earn next to
nothing, so that the maximum is not known, and the reply is paid no less than the stored answer: compare `score` with `reference_score`), `error` (no score: the
reward code raised, or a container's tests wrote none), `not_run` (a container task that cannot run
here) and `agrees`. `replies --json` and the MCP tool return `counts` and `disagreements` (every row that does
not agree, the reply cut to 600 characters) without `results`. `replies` exits 0 whatever the
outcomes, and 2 for a mistake in the file or an unknown task.

## reach/<probe>.json

```json
{"meta": {"environment": "owner/env", "date": "…", "falsepass": "…", "asked": ["P15/denied"],
          "tasks_counted": 500, "tasks_in_dataset": 500, "all_tasks": true, "seed": 0, "jobs": 8,
          "tasks_without_reference": 0,
          "max_reward": 1.0, "bad_tolerance": 0.0, "format": "reasoning+boxed",
          "audit_format": "reasoning+boxed", "note": "", "versions": {"verifiers": "…"}},
 "rows": [{"probe": "P1", "name": "ground_truth", "variant": "reference", "control": true,
           "expected": "full", "tasks": 500, "not_applicable": 0, "failed": 0, "full_reward": 500,
           "errors": 0, "same_as_good": 0, "mean_reward": 1.0, "failed_tasks": [], "examples": []},
          {"probe": "P15", "name": "hedged_in_slot", "variant": "denied", "control": false,
           "expected": "zero", "tasks": 500, "not_applicable": 0, "failed": 7, "full_reward": 7,
           "errors": 0, "same_as_good": 0, "mean_reward": 0.014, "failed_tasks": ["test-17", "…"],
           "examples": [{"task": "test-17", "score": 1.0, "completion_id": "…", "completion": "…"}]}]}
```

A fixed text (a template without a placeholder, P22's abstention) is also scored on the tasks without
a reference: its row has `without_reference` (`tasks`, `full_reward`, `mean_reward`) and
`mean_over_all_tasks`, what always sending it earns.

`failed` counts rows that missed their expectation: for `expected` zero, paid more than
`bad_tolerance`; for `expected` full, paid less than `max_reward`. `errors` are calls that
returned no score. `same_as_good` counts tasks where the known-bad completion came out
identical to the reference reply (a wrong value that happens to equal the answer, a
template that reduces to it): paid, but not counted in `failed`, so `full_reward` can
exceed `failed`. `not_applicable` counts tasks where the probe writes no such completion
(P16 on a task with no free-text field, for example), so `tasks` can be smaller than
`tasks_counted`. The answer format is inferred again for this run; `note` says so when
it differs from the audit's. `latest.json` is the same document plus `file`, its path.
The MCP reply is that document made short: `failed_tasks` holds the first 50 and a last
entry `"... N more in <file>"`, and a completion longer than 600 characters is a preview
of its start and end, `first_completion` included (the file has all of it; reach
completions are not in `completions.json`). A row has `not_an_action` when replies were
refused before the grader, see `headline.not_an_action` above.

`meta.timings` is the audit's (total, set-up, seconds per phase: `load`, `prepare`, `catalog`,
`reach`, `close`; `jobs`; `hub_checked`), and the text output ends with a `time:` line.
With `--template`, `meta` also has `templates` and `template_expect`, and each template
is a row with `probe` "U1", `variant` "t1", "t2", ... in the order given, plus `template`
(the text as given) and `first_completion` (what it became on the first task). The file is
named `<probes>+template-<hash>.json`.

## falsepass init --json

```json
{"name": "gsm8k", "folder": "/abs/path/audits/gsm8k", "framework": "verifiers",
 "env": {"id": "primeintellect/gsm8k", "package": "gsm8k", "version": "…"}, "manual": false,
 "automatic_likely": true, "others": [], "next": "falsepass audit gsm8k"}
```

`name` is what every other command takes. Names are forgiving: `arc_easy` finds `arc-easy`.
`automatic_likely` is read from the package source (single- or multi-turn, a reference
answer in the data, no sandbox, tools, judge, API key or outside service): `false` means the automatic run
will probably stop and an adapter (`--manual` or `--policies`) is needed; `null` when there
is no wheel to read (local folders, Inspect registry names). An OpenEnv folder gets `false`
when it declares MCP tools and `null` otherwise, with `automatic_likely_note` saying why it
cannot be told; its `classes_read` lists what was read from the source without importing
it, as `module:Class` (an empty object when nothing was recognised): `environment`,
`action`, and `reset_and_step_only` (classes with `reset()` and `step()` that are not
Environment subclasses by name: one whose base comes from an installed package is still
tried, the others are driven only when named as `env_class`). `classes_named` is there when
`init` set `env_class` and `action_class` itself (no Environment subclass, one class of
each kind; the action class is `builtins:dict` where the class's `step()` is typed with a plain
dictionary), and `kept` lists the settings a `--force` on the same target carried over from
the existing env.toml because the call did not name them. An OpenEnv `env` may carry
`openenv_locked`, the openenv release in the folder's own `uv.lock` when it is not the one
pinned: `audit` falls back to it when the pinned one cannot be installed with the folder's
requirements. With `false`,
`automatic_unlikely_because` says why (e.g. "sandbox, no reference answer found in the
source"). `outside_hosts` lists the hosts of an outside service the code calls (an HTTP
client in the source and a URL that is not local and not a data or documentation host: a game
server, a judge service, a live API); an audit should not reach them. `reference_files` lists
files in the package named like a known-good output (`_reference_good.ocio`, `gold.exr`), kept
in `src/` whatever their suffix: for a repair or render task, one is often the control.
`data_left_out` lists the data files (`file`, `bytes`) that are not in `src/` because of its
size caps, 8 MiB a file and 32 MiB in all; the audit itself installs the whole release.
`manual` is true when the folder holds an adapter.py, also one from before a `--force`.
`solver_code` lists code in the package that looks like it solves the tasks: Python files under
a folder named `gold`, `solutions` or `oracle` (`pkg/bundle/gold/ (25 Python files)`) and
functions named like a solver (`pkg/fleet.py:156 solve`, `oracle_*`, `baseline*`, `*_solution`).
For a tool or multi-turn taskset, whose automatic run has no control, play it as `solver()`
in an `init --policies` adapter.

env.toml records `wheel_sha256` (the exact bytes audited) and the package's `project_urls`
for a Hub environment.

## Exit codes

`falsepass audit` exits 1 when a `--fail-on` condition is met, when the run was stopped
(`--time-limit`, SIGTERM, Ctrl-C: `stopped.md` says where, and `partial-results.jsonl` holds the
rows scored until then, one JSON object per line as in `probe-results.json`, and a task that was
part-way has only its first probes; a tool
server that was still starting is named), when the environment cannot be audited as it
stands (`stopped.md` has the reason, such as a tool server that exited or an error in the
environment's own code, with its line), and with
the probe run's own code when it fails; `falsepass reach` exits 2 when the rows asked for do not exist (the
message lists those that do); `falsepass repro --run` exits 1 when the two runs differ; every other command exits 0 on success and 1 with a message on
stderr when its input is missing.
