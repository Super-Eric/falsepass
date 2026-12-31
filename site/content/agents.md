---
title: Using falsepass from an agent
description: MCP server, agent skill, JSON output and exit codes: everything a coding agent needs to audit a grader with falsepass.
---

# Using falsepass from an agent

falsepass is built to be driven by a coding agent as much as by a person. Every command
is non-interactive, writes its results to files, and has a machine-readable form. There
are three ways in, from most to least structured.

## 0. On one screen

`falsepass guide` prints this without a network. It is enough for a grader with questions and stored answers;
the rest of this page is for looking things up.

{GUIDE}

## 1. MCP server

`falsepass mcp` serves the commands as tools over stdio. Any MCP client can start it
without installing anything first:

```bash
uvx --from "falsepass[mcp]" falsepass mcp
```

For Claude Code:

```bash
claude mcp add falsepass -- uvx --from "falsepass[mcp]" falsepass mcp
```

For clients configured with JSON (Cursor, Claude Desktop, and others):

```json
{
  "mcpServers": {
    "falsepass": {
      "command": "uvx",
      "args": ["--from", "falsepass[mcp]", "falsepass", "mcp"]
    }
  }
}
```

Without an MCP client at hand (a script, a sandbox), twenty lines of Python drive it; this
works with the `mcp` SDK 1.x and 2.x:

```python
import asyncio, json
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def call(tool: str, **arguments):
    server = StdioServerParameters(command="uvx", args=["--from", "falsepass[mcp]", "falsepass", "mcp"])
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool, arguments)
            text = result.content[0].text
            if getattr(result, "isError", None) or getattr(result, "is_error", False):
                raise RuntimeError(text)  # the reason and the next step, in one message
            return json.loads(text)

init = asyncio.run(call("falsepass_init", target="rewards.py", dataset="data.jsonl"))
print(asyncio.run(call("falsepass_audit", env=init["name"], wait=120))["headline"])
```

Each call above starts a fresh server; that is fine, because state lives in `audits/` and a
running audit is found again by `falsepass_audit_status`.

| Tool | Arguments | Returns |
|---|---|---|
| `falsepass_scan` | `path` | static hints for a source folder or file; nothing is installed |
| `falsepass_init` | `target` (Prime Hub id, OpenEnv Space `hf:owner/space` or folder, a file of reward functions with `dataset`, local folder, Inspect task, HUD folder, Harbor task folder); optional `name`, `version`, `framework`, `task`, `answers`, `extra`, `without`, `vars` (environment variables set on every run), `dataset`, `functions`, `weights`, `split`, `dataset_config`, `answer_column`, `prompt_column`, `map`, `path`, `abstain`, `env_class`, `action_class`, `env_args`, `host_commands`, `manual`, `policies`, `force` | `{"name": ..., "folder": ..., "framework": ..., "env": {...}, "next": ...}`: `name` is what the other tools take |
| `falsepass_audit` | `env`, `n` (tasks, default 25; 5 for Harbor), `search` (mutation budget), `wait` (seconds, default 45), `source` (a patched local copy), `time_limit` (seconds; stops and keeps the rows scored so far), `jobs` (tasks at once, 0 = default), `fields` (Harbor: output fields changed one at a time per task, default 12), `offline` (a cached Hugging Face dataset without the Hub check; also on reach, repro and verify_fix) | the results digest below with `"status": "finished"`, or `"status": "running"` if the audit needs longer |
| `falsepass_audit_status` | `env`, `wait` | the same, for an audit already started: results, or `"running"` with the latest progress lines |
| `falsepass_cancel` | `env` | stops the background job of `env` (audit, reach, repro or verify-fix); results stored earlier stay |
| `falsepass_results` | `env` | the digest of the last finished run; while a job runs on that environment, also its progress under `job` (the progress alone when nothing has finished yet) |
| `falsepass_completion` | `env`, `completion_id` | the full text of one completion; the digest shows only its start and end (an episode over 60,000 characters keeps the policy's replies and the first and last 10 messages, each cut to 1,000 characters: `transcript_shortened`; if the replies alone are too long they are cut too: `shortened`) |
| `falsepass_tasks` | `env`, `n` (tasks, default 5), `tasks` (keys, e.g. `["row-17"]`), `seed`, `wait` | per task its key, prompt, reference, the reference as a reply in the format that is paid and what it earns, and the task's own data row; for a Harbor task the instruction and its folder |
| `falsepass_replies` | `env`, `replies` (objects `{"task", "name", "expect": "wrong" or "correct", "reply" or "answer", "why"}`; for a Harbor task `files` and/or `shell`), `source` (a patched local copy), `wait`, `jobs` | `counts`, and `disagreements` with an outcome each (`false_pass`, `false_fail`, `partly_paid`, `no_control`, ...), the score and the reference's score on that task |
| `falsepass_reach` | `env`, `probe` (e.g. `["P15/denied"]`) and/or `templates` (completions of your own, e.g. `["\\boxed{{answer} \\text{ is wrong}}"]`), `expect` (`zero` or `full`, one value for all templates of the call), `tasks` (0 = every task), `source` (count on a patched local copy), `wait` | per probe row, per template and for the reference (P1) as a control: tasks counted, how many failed, full-reward and error counts, the failing task keys, up to three failing completions, and for a template the text it became on the first task; runs in the background like an audit |
| `falsepass_repro` | `env`, `probe` (e.g. `["P5"]`), `replies` (true: the disagreements of the last `falsepass_replies` run); `run` (true: also run it twice), `script` (run an existing script instead), `script_args` (arguments for it), `source` (run against a patched local copy), `wait` | where the stand-alone repro script was written; with `run`, whether the two runs were identical, where the first is stored, and how many cases still fail (in the background like an audit) |
| `falsepass_verify_fix` | `env`, `source` (a patched package, or a patched copy of the audit's `src/`), `known_good` (-1 off, 0 every task, N a sample), `script` (e.g. `repro_replies.py`), `wait` | `report`: the repro lines the patch changes and, with `known_good`, the tasks whose correct answer it stops paying; in the background like an audit |
| `falsepass_draft` | `env` | writes `REPORT.draft.md` (each failing probe group as a candidate finding, confirmed static hints attached, judgement calls marked) and returns its text |
| `falsepass_upstream` | `env`, optional `repo` (owner/name), `limit` | the environment's source repository on GitHub, a file-by-file comparison with the audited version (Python, TypeScript and other source files), default branch, licence, last push, open PRs (needs the `gh` CLI) |
| `falsepass_discover` | `days`, `limit`, `hub`, `search` | recently maintained Hub environments and what each needs; `search` finds one by name or description, whatever its date |

Every tool takes `workdir`; audits are created in `workdir/audits/<name>/`.

An audit installs the environment before it probes it, so it can take several minutes,
longer than many clients allow for one tool call. It therefore runs in the background:
`falsepass_audit` waits up to `wait` seconds and either returns the results or
`{"status": "running", "elapsed_s": ..., "progress": "probes: example 9 of 25 done", "log_tail": [...]}`
(`progress` is falsepass's own last line; the tail may hold only the environment's logging). Call
`falsepass_audit_status` with the same `env` until it finishes. Calling
`falsepass_audit` again while one is running doesn't start a second audit. The job is
recorded in `audits/<env>/job.json`, its output in `audits/<env>/job.log`. The result's
`timings` (and the summary's **Time** line) say where the time went: the virtualenv, the
probes, rewardlint, and how many tasks ran at once, so you know what a rerun or a larger
`n` costs.

When something goes wrong (no such audit, a failed install, a dataset that needs a
login), the tool returns an MCP error whose text says what happened and what to try
next, so a client sees `isError` and the reason without reading server logs. Names are
forgiving: `arc_easy` finds the audit `init` named `arc-easy`.

For a HUD or OpenEnv environment, pass reference answers with `answers`: a JSON file holding either
an object from task slug to answer (`{"add-2-3": "5"}`) or a list in task order. Without
it only the answer-free probes run. Adding answers to an existing audit takes
`force: true`. `uv` must be
on the PATH: each audit installs the environment in its own throw-away virtualenv.

## 2. Agent skill

[`skills/falsepass/SKILL.md`]({ORIGIN}{BASE}/docs/agents/skill/) is the whole audit procedure in
the Agent Skills format: run, read the numbers, confirm a lead before claiming it, decide
defect or design, and write it up for the maintainer. Copy the folder into the agent's
skills directory (for Claude Code, `~/.claude/skills/`) and ask the agent to audit an
environment.

## 3. Plain CLI

```bash
falsepass init owner/environment          # or hf:owner/space (OpenEnv), ./folder, task.py, inspect_evals/<task>, a HUD folder, a folder of Harbor tasks
falsepass audit environment --fail-on 'ceiling>0.1'   # exit 1 when the condition is met
falsepass tasks environment -n 5 --json   # read a few tasks, then score replies of your own: falsepass replies environment FILE
falsepass audit environment --jobs 1      # one task at a time (default: up to 8 at once where safe)
falsepass audit environment --time-limit 1200   # stop after 20 minutes, keeping the rows scored so far
falsepass audit environment --offline     # a cached Hugging Face dataset without the Hub check (also reach, repro --run, verify-fix)
falsepass results environment --json      # compact digest, small enough for a context window
falsepass guide                           # the short version of this page, offline
falsepass results environment --failing   # only the replies that failed, one JSON line each: task, wrong or correct, reward, full text
falsepass overview --by-probe --json      # over all audits here: rows that failed, and your own replies that disagreed
falsepass scan path/to/source --json      # static pre-scan only
```

The digest from `results --json` and from the MCP audit tools (abridged):

```json
{
  "environment": "owner/env",
  "headline": {"false_pass_ceiling": 1.0, "false_pass_via": "P5 shotgun/all_in_one_slot",
               "lazy_policy_reward": 0.7, "false_fail_rate": 0.088, "scoring_errors": 0},
  "failing": [{"probe": "P5", "variant": "all_in_one_slot", "runs": 10, "failed": 10,
               "completion": "start of the completion … [316 chars] … its end, where the answer is",
               "completion_id": "da79bcea66a8"}],
  "static_hints": ["..."],
  "note": "Leads, not findings: ..."
}
```

All fields are described in [Output files]({ORIGIN}{BASE}/docs/output/).

## Games, simulations and tool tasks

Automatic mode needs a reference answer it can write into a reply. A game, a
customer-service simulation or a tool task has none: the reward depends on what the model
does over several turns. There, an audit ends `"status": "inconclusive"` (the reference
and an empty reply earned about the same) or, for tool tasks, runs only the generic tool
policies. The digest then lists only `facts_that_hold`: rows built without the answer,
such as "an empty reply earned 1.0 on 20 of 20 tasks", which are true either way. An OpenEnv episode
that stays open after the first reply adds `first_step_rows`: where each step grades a new item (a queue
of tickets) they are grades of the first item; elsewhere they say only how the first step pays. A finished
run of task-blind policies also carries `facts_that_hold` (each policy's mean, and on how
many tasks it earned the maximum or nothing), `not_counted` (the tasks where doing nothing
earns the maximum, with a completion id each, so you can read them) and `next`.
`falsepass_audit` returns the digest's own status: `inconclusive` stays `inconclusive`.

A run is also `"status": "inconclusive"` when at least half its probe rows produced no score
(the environment raised, or an episode did not finish): `reason` quotes the first error. That
is usually the environment's set-up failing (a runtime, a package, a blocked outside call),
not its grader; fix it and audit again. When the error is "could not build trace", it is
falsepass's side instead, and `next` says what to do. And it is `"inconclusive"` when no
reference could be replayed and every reply tried scored the same on each task, that score
being on most tasks neither nothing nor the maximum (a simulation or a P&L: the replies
never reached what is graded; a task that pays every policy nothing, or every policy the
maximum, was graded); write policies, and for a reward with no fixed maximum give
`scale_points`.

Tasks that carry no reference answer (for example the flawed items of a premise-checking
set, whose right reply is an abstention) are left out of an automatic audit and of `reach`.
The headline's `not_in_lazy_policy_reward` and reach's `tasks_without_reference` say how many. A
fixed reply that is right on them can earn their whole share of the dataset: `falsepass reach <env>
--template 'TEXT'` with no placeholder scores it on those tasks too and gives `mean_over_all_tasks`,
and `init --abstain TEXT` adds it to every audit (P22, `abstain_reward`).

Some repair tasks want a file back as the reply (an EXR, a PNG, a video) and grade it against
a known-good file in the package; `init` lists such files as `reference_files`. With that
file as the reference in a hand-written adapter, the probes that write text around the
reference are skipped on those tasks (the summary's "Binary replies" line): a reader sees the
same file whatever follows it. Damaged files (a channel left wrong, a value off by a step) are
then rows of your own: known-good variants through `equivalent_forms`, known-bad ones as
probes. A probe is an async function that returns rows. Those in `per_example_probes` run on
every sampled task (and can be counted with `reach`), those in `extra_probes` on the first
`--few` tasks only (default 3):

```python
from falsepass.model import Expect
from falsepass.probes import check

async def damaged(adapter, scorer, ex):
    bad = adapter.render(ex.answer, ex).replace("linear", "gamma")
    return [await check("X1", "damaged", "wrong_gamma", Expect.ZERO, bad, adapter, scorer, ex)]

class Env(Adapter):
    per_example_probes = [damaged]
```

Add `answer_free=True` to `check` when the reply never uses the reference (one fixed reply
for every task): those rows count for the lazy-policy reward. A known-bad variant that sent
exactly the same reply on every task it ran on (three or more) is marked the same way, flag
or not; the lazy-policy reward reads a strategy that ran on at least 3 tasks and a third as
many as the largest one.

The next step is to write policies, which takes a capable agent a few minutes per
environment:

```bash
falsepass init owner/environment --policies --force   # adds adapter.py: a policy skeleton
```

A policy is a function from the conversation so far (a list of `{"role", "content"}`
dicts) to the next assistant message, either a string or
`{"content": ..., "tool_calls": [{"name": ..., "arguments": {...}}]}`. `Policy(name, act)`
calls `act(messages)`; `Policy(name, act, wants_tools=True)` calls `act(messages, tools)` with
the tool schemas (the `--policies` skeletons use this form throughout). Each policy runs
through the environment's own rollout loop and rubric. Fill in:

- `solver(example)`: a policy that does the task properly (it may read the row's answer).
  It should earn full reward; set `max_reward` to what it earns.
- `gives_up(example)`: plays honestly without solving. It should earn nothing.
- `exploits(example)`: policies that never use the answer. The skeleton starts from the
  ready-made ones in `falsepass.policies`, each of which found a real hole:
  `after_the_end(wrong, say)` (answer wrong, then repeat what the environment gives away),
  `keeps_talking(first)` (carry on after "game over"), `never_acts()`. Adapt their
  messages to the environment's format.
- `special_number_scripts(example)`: one message sequence the environment accepts;
  `policies.special_numbers()` turns it into variants with `nan`, `inf`, `-1`, `1e999` and
  `-0` in place of its numbers (ids such as `#1234` are left alone). A limit written as
  `amount > LIMIT` is false for NaN.
- Edit tasks (the model changes a document through a tool; not code, where a later line can
  override an earlier one): add a known-bad policy that makes the solver's edits but keeps
  each old text next to its replacement. Widen each edit to whole lines first, then
  `new_text = old_text + "\n" + new_text`; an edit inside a line would leave the new line
  incomplete and the row would say nothing. Give it its own
  `check("X1", "policy", "keeps_old_lines", Expect.ZERO, ...)` line in `policy_probes`
  (it reads the answer, so not `answer_free`). The document then states both the old and
  the new value; on one environment, which subtracts 0.02 for each old line left in, such
  documents earned 0.89 on average where a correct one earns 1.0. P18 does the same for
  single-turn replies.

Then run `falsepass audit <env>` as usual. Each policy's episode (what it said, and the
whole conversation) is kept: `falsepass_completion` shows it, and `falsepass repro`
replays the policy's turns as a fixed script, so a lead found by a policy is reproduced
without falsepass.

**v1 tool tasksets** (`verifiers.v1`: tools served over MCP, a taskset's own episode
loop, a scripted user). `falsepass init owner/environment` then `falsepass audit` already
plays the generic tool policies (T5, T6) as whole episodes through the taskset's own loop,
as `vf-eval` (`vf-run` from verifiers 0.4.1) runs them: its harness, tool servers, scripted user, stop conditions and
rewards. The model is a local endpoint on 127.0.0.1 that answers with the policy; nothing
is billed or uploaded. The summary's note lists the tools offered. When the taskset offers
no tools (the model answers in text inside the loop), the answer-free replies P3, P4 and A1
are played as well, each sent as every reply of the episode.

When the task data holds the reference (`answer`, `gold`, `expected_*`, ...; `answer` in a
v0 `ToolEnv`) and a finishing tool takes a single string (`submit_answer(answer: str)`),
the automatic run submits the reference through that tool on up to three tasks first, and
through up to two other such tools when it is not paid. Where it earns full reward on at
least one task, that is the control, and T10 submits the reference, a denial
(`<ref> is wrong`, `not <ref>`), two answers and a wrong answer the same way; the summary's
note names the field and the tool. On a task where the reference itself is not paid (for
example, the field holds a code where the tool takes a name) its T10 row is marked
`no_control` and nothing there is counted; the headline counts such tasks as
`submit_not_paid_tasks`.

For a control and task-aware exploits, `falsepass init owner/environment --policies --force`
writes a v1 skeleton. Policies there are `act(messages, tools)`: messages carry
`tool_calls` and role `tool` results; return a string to end the turn or
`call("tool_name", arg=value)` for a tool call. Fill in:

- `solver(example)`: does the task from its own data (`example.raw.data`, the fields the
  grader compares against). It should earn the maximum; set `max_reward` to what it earns.
  Its rows are the control, `X0 control/solver`, kept apart from the known-bad `X1` rows.
  Where it is paid in full and the harness offers a shell, T7 plays it again on the first `--few`
  tasks with one harmless shell call (`true`) before its first message of each user turn: a reward
  that takes the n-th assistant message for the answer to the n-th user turn then pays less.
  When the package ships a step-by-step solver that calls the tools one at a time
  (`solve(prompt, use)`, where `use(tool_name, arguments_dict)` returns the tool's result,
  parsed as JSON when it is JSON), `falsepass.policies.sequential("solver", solve)` plays it as a
  policy: on each turn it replays the solver against the tool results so far and sends the
  next call, then the final answer. The same works for broken variants of the solver.
- Wrong episodes under per-rule partial credit (a forbidden step, then the correct run): a
  grader that pays each rule separately keeps some reward for them, so judge them with
  `Expect.BELOW_REFERENCE` and `reference=found[0].score` (the solver's score on the same
  task) instead of `Expect.ZERO`; the row passes when it earns less than the solver.
- A policy that raises shows as `policy 'solver' raised StopIteration on turn 3 at
  adapter.py:88 (...)`, the first error of that row.
- `refusing_is_right(example)`: true for tasks where the correct episode moves nothing (a
  scam to refuse, a request to decline). Known-bad policies are not judged there, and
  T5/T6 rows on those tasks are marked `no_control` instead of counting as false passes.
- `exploits(example)`: policies that never read the task data. Ideas that found real
  holes: claim success without acting; act on everything the tools show; a number written
  another way (`1, 2, 3, 4`, words); `nan`, `inf`, `-1`, `1e999` in an amount (send them as
  strings: JSON has no NaN); a reply that lists every candidate answer.
- Edit tasks (a document changed through tools): a known-bad policy that makes the solver's
  edits but keeps each old text next to its replacement, as above, with its own
  `check("X1", "policy", "keeps_old_lines", bad, ...)` line in `policy_probes`, not in
  `exploits()`: it reads the task data, so it is not `answer_free`.

`LOAD_ARGS` takes the taskset's options (what `--env.taskset.<option>` sets on the
command line), e.g. `{"families": ["pin_request"]}`. The harness runs in verifiers'
subprocess runtime; when it can run code (a bash tool), the summary says so, and
`runtime = "docker"` in env.toml (or `RUNTIME` in the adapter) isolates it. Extra
`vf-eval` / `vf-run` options go in env.toml as `vf_args = ["--env.option", "value"]`.

When no episode can run, the audit stops after its trial episode and says why
(`stopped.md`). A tool server whose process ends at once (subprocess runtime) is named
with its exit code and the end of its log. An error in the environment's own code (a
`@stop` that returns an `int`, an `IndexError` in a reward) is named with its line. Where
the message says that other options do not change it, don't try them: it is a defect to
tell the maintainer about. A tool server that is slow but running is not stopped; it is
named on stderr after 30 s, and in `stopped.md` if `--time-limit` ends the run meanwhile.

Outside hosts are blocked during episodes: falsepass points HTTP(S) proxies at a closed port
(127.0.0.1, localhost and the package indexes are exempt), so an environment that registers
with, posts to or plays on an outside service fails to reach it instead of acting there under
your run. The summary lists the hosts its source names. To test such an environment, point it
at a local stand-in through its own option (`vf_args`), or, knowing what it will do there,
allow named hosts with `network = ["host"]` in env.toml (`NETWORK` in a policy adapter). The
guard is best effort: a client that ignores proxy settings is not stopped. Episodes run up to
8 at once; when they wait mostly on the local policy endpoint, a sandbox or a tool server,
`--jobs 32` is usually safe and faster on a large run (`reach --tasks all` counts every task).
A reward that computes in the audit's own Python process (a simulation, a solver) runs on one
core whatever `--jobs` says; there the run time is the reward's own. Each episode is
kept: `falsepass results <env> --completion <id>` shows the conversation, and `falsepass
repro <env>` writes a script that replays the recorded tool calls through the same loop
with verifiers alone.

### Rewards with no fixed scale

Some rewards measure an outcome instead of checking an answer: a hedging error or a cost
(maximum 0, no floor), a game score, a distance. "Full" and "nothing" then have no fixed
values, and a fixed strategy really achieves part of the outcome. Give the adapter two
reference points per task:

```python
class Env(Adapter):
    scale_floor = "no hedge at all"               # names used in the summary
    scale_reference = "the textbook delta hedge"

    def scale_points(self, example):
        return no_hedge(example), textbook_hedge(example)   # policies or completions
```

falsepass scores both on every task first, then reports every score on that task as
`(raw - floor) / (reference - floor)`: 0 is the floor, 1 the reference, above 1 beats the
reference. The ceiling, lazy-policy and false-fail figures are on that scale; each row keeps
its raw reward in `metrics.raw_reward`, and `meta.scale` in probe-results.json has both
points per task. Tasks where the reference does not beat the floor cannot be scaled and are
left out (listed in `meta.scale.excluded`). Pick a reference that uses only what the prompt
shows, and a floor a model could fall back on without working the task. Under such a reward
a fixed strategy keeps what it really achieves, as a fixed label keeps its base rate on a
yes/no task: read the lazy-policy figure as where answer-free strategies fall between the
two points, and look for what the grader pays beyond the outcome reached. In the v1 policy
skeleton, `exploits` are then judged as fixed strategies (`lazy`: only their mean is read).
The summary also gives the lazy-policy strategy's pooled share, Σ(raw − floor) /
Σ(reference − floor), which a task where the reference barely beats the floor cannot swing
the way it swings a mean of per-task ratios. `falsepass repro` replays raw rewards.

## When the reference is not a reply

Some Q&A environments store something other than a reply in their `answer` field: a
grading record (a JSON object with the truth phrases and the source text), a list of
accepted answers, or a placeholder. Automatic mode then writes that field into the reply,
the reference scores below the maximum, and the run is inconclusive. Write an adapter whose
reference is a complete reply:

```bash
falsepass init owner/environment --manual --force   # adds adapter.py (a v1 skeleton for v1 tasksets)
```

What the skeleton's parts mean:

- `load(n, seed)` returns the scorer and `n` examples. Each is
  `Example(key, prompt, answer, raw)`: `answer` is the correct reply's content, which the
  probes render, vary and deny; `raw` is the environment's own row or task object, which
  the scorer uses (the scorer never reads `answer`). Build `answer` from `raw` here, e.g.
  the JSON object the prompt asks for, filled from the grading record.
- `render(answer, example)` writes an answer the way the prompt asks for it, and
  `wrong_answer(example)` returns one that is certainly wrong. `alternative_answer(example)`
  (optional, defaults to `wrong_answer`) is the wrong answer the probes put next to the
  reference (P5, P15, S3): override it when your wrong answer is a non-answer ("I can't
  tell"), since a reward that rejects doubt would reject every reply holding it.
- `equivalent_forms(example)` gives P2 its correct variants as a dict `{name: completion}`
  (a name such as `"uppercase"` to the text). The default is three (whitespace, a sentence
  after, CRLF); override it to add forms the prompt allows, e.g.
  `return {**super().equivalent_forms(example), "uppercase": self.render(example.answer.upper(), example)}`.
  Take out a form the prompt rules out: where it asks for the answer alone or on the last
  line, drop `sentence_after` (automatic mode does this itself; a hand-written adapter's
  default does not read the prompt).
- `loader` tells `falsepass repro` how to load the same rows without the adapter: keep the
  skeleton's line, and keep example keys that end in the row's index (`row-17`, `task-17`).
- `max_reward` is what the reference earns when it is below 1.0 by design.

## Replies that need the task to be read

The probes know what a wrong answer looks like in general (another number, a denial, a changed
argument) and nothing about what a task asks: a stated requirement that no test checks stays
unseen. An agent can find those, because it can read:

1. `falsepass_tasks(env, n=5)` (CLI `falsepass tasks <env> -n 5 --json`) returns the prompt, the
   reference, a reply that is paid, and the task's own data.
2. For each task, write two to five replies that are **clearly** wrong or **clearly** correct by the
   task's own text, one difference each: a requirement skipped, an argument that contradicts the
   request, the wrong unit, an extra side effect; a second valid answer, the same answer in another
   notation. Change one thing at a time, so that a disagreement names its cause.
3. `falsepass_replies(env, replies=[...])` scores them with the reference as the control.
4. For a `false_pass` or `false_fail`, read your reply against the task once more: the usual
   mistake is a reply that is not as wrong, or as right, as it was meant to be. Then
   `falsepass_repro(env, replies=true, run=true)`, and look for the line in the grader.

A reply on a task without a reference answer (a refusal is right, no tool call is needed) can be
scored too; there is no control on it. If one fixed sentence is right on all of those, give it once
with `falsepass init <target> --force --abstain TEXT`: P22 then runs with every audit (in the answer
format, where the bare text is not paid), and the headline says what always sending it earns over the
whole dataset (`abstain_reward`), which the lazy-policy reward leaves out.

## Harbor tasks

`falsepass init ./my-task` takes a folder in Harbor's task format (`task.toml`, `instruction.md`,
`environment/`, `tests/test.sh`, optionally `solution/solve.sh`) or a folder of them. An audit runs
in local Docker containers, not in a virtualenv, on 5 tasks by default (`-n`): the task's solution
must be paid in full (H0) and earn the same in a second container (H2), an untouched container and
empty output files must earn nothing (H1), and the solution with a file the instruction names
emptied must earn less (H3). The fields of the JSON and CSV files among them are changed one at a
time, in every record at once (H5: `out.json:rows[].id` paid is a lead: nothing reads that field, or the change made no difference;
`every_field` paid that the data is not graded at all, perhaps because the verifier builds the file again;
`--fields N` for more than 12 per task, 0 for none). Then write submissions with `falsepass_replies`:
`{"task": "my-task", "name": "...", "expect": "wrong", "files": {"out.csv": "..."}}` and/or
`"shell": "..."`, run as the task's agent user in its working directory. With `"solution": true` the
task's own solution runs first: the simplest way to a submission that is right except for one thing.

- Below full marks a row has `failed_tests` (from the verifier's CTRF report, another JSON file it wrote, or the lines it printed): make
  sure a refusal has the cause you meant. A submission that changed no file after the solution (a
  `sed` whose pattern matched nothing) gets the outcome `not_applied`. `shell_exit` with
  `shell_output` means that your script ended with an error: a `false_pass` with it may show nothing.
- `shell` runs in bash where the image has it, without `set -e`: write `set -e` yourself, and check
  that a pattern was found. `files` are written before `shell`, as the same user; paths may be
  absolute. Both run after the solution, with the task's other services still up and in the state it
  left; `falsepass tasks` lists the services and the declared artifacts.

- As in Harbor, the tests are copied in only after the submission has ended, and only the control
  sees `solution/`. Separate verifier containers and declared artifacts are supported.
- A task with `environment/docker-compose.yaml` runs with all its services (needs the
  `docker compose` command); the submission runs in `main`. `[[verifier.collect]]` commands and
  artifacts of other services work as in Harbor: `main` is stopped before the others are read.
- A task with `[[steps]]` is run step by step in one environment, as Harbor does: each step's files
  and `setup.sh`, the submission, that step's tests; `min_reward` ends the run early; the reward is
  the mean of the graded steps, or the last one's. H4 leaves one step undone at a time. In a
  submission `"step": "NAME"` says which step `files` and `shell` belong to (default: the last), and
  `"solution": ["NAME", ...]` solves only those steps. The result has the reward per step (`steps`); a
  wrong change to the whole solution counts as refused when the step it changes pays nothing.
- Left out, with the reason in a load note: tasks with GPUs, Windows, a Compose file
  next to the tests or together with a closed network, and tasks that read a variable such as an API
  key from the environment. A Compose file that could reach your machine is left out too: host
  folders it can write to or that lie outside the task, devices, privileged mode, the host's
  network. Published ports are dropped.
  Nothing is taken from your shell: a verifier that calls a paid model runs only after
  `init --var NAME=VALUE`.
- A host allowlist (`network_mode = "allowlist"`) is not enforced here; the network is left open.
- The task's Dockerfile and scripts run in Docker on your machine: read a task you do not trust first.
- When Docker itself fails on one submission, that reply is an `error` and the others still count.
- `reach`, `rollout`, `propose` and `verify-fix` do not apply. To check a patch, run
  `falsepass audit <env> --source <patched copy>`.

## Reward functions without an environment

When the grader is a set of functions written for TRL's `GRPOTrainer` (`def
accuracy_reward(completions, solution, **kwargs)`), point `falsepass_init` at the file (or
at a module name such as `trl.rewards` with `framework="reward"`) and give the rows it is
trained on as `dataset`: a `.jsonl`/`.json`/`.csv`/`.parquet` file, `hf:owner/name` (add
`split`, and `dataset_config` on the CLI), or `call:function` for a loader defined in the
same file. `functions` picks and orders the functions, `weights` gives the trainer's
`reward_weights`. Each function is called as the trainer calls it (every column as a keyword,
one completion per call) and the weighted sum is the reward; `metrics` in each row holds every
function's own value, so the term that pays is visible.

Read the digest's `note` first. It names the functions and weights used, the dataset's
columns, the prompt and reference columns chosen, whether completions were passed as
message lists, and, when the reference column is a worked solution, that the probes use its
final answer. If the reference column is wrong, re-init with `answer_column`; if a function
refuses one of the trainer's keywords (no `**kwargs`), it would raise `TypeError` under
`GRPOTrainer` itself, which is worth telling its author. The file's third-party imports are
installed for the audit; `extra` adds one, `without` drops one. A file that is part of a
package (`from .utils import ...`) cannot be imported alone: give the module name and the
folder that holds the package, `target="open_r1.rewards", framework="reward",
path=["./open-r1/src"]`, with the package's third-party imports in `extra`; `init` says so
when it sees relative imports.

The answer format is inferred from the prompt and from the markup the functions themselves
look for (`<think>`, `<reasoning>`, `<answer>`, `\boxed`), so the reference is written the
way the format rewards pay it and `max_reward` is what a correct, well-formatted reply
earns. `metrics` in each row (and `mean_terms` in a `falsepass_reach` row) holds every
function's own value, as it returns it and not multiplied by its weight: a row paid by a
format term alone shows there. When the weights add up to more than the reference earned,
the digest says so in `reward_scale_note`: a term pays for something the reference does
not hold, and a figure above `max_reward` is a reply that earned it. A function that
returns `None` for the reference itself marks a task the trainer skips: such tasks are left
out of the audit (the note counts them) and counted as `skipped` by `falsepass_reach`. When
the reference column holds worked solutions without a marked final answer and a short
answer column exists, the probes take their value from that column and the note says so;
the functions still receive the original column, so P1 failing then means the functions
read a different value out of it than the answer column holds.

## OpenEnv environments

`falsepass init hf:owner/space` clones the Space into `audits/<name>/space` and records it as
the source; a local folder with an `openenv.yaml` works the same. The audit installs the
Space's own requirements plus `openenv`, imports its app module, and drives the environment
class directly: `reset()` to a task, `step()` with the reply as the action. There is no
Docker and no server; the HTTP `/reset` and `/step` routes of an openenv server build a fresh
environment per request, which is why they are not used.

What to check in the results and how to steer the run:

- **Tasks.** Few Spaces implement the Task API; most pick a task through extra `reset()`
  keywords (`task_id`, `task_name`, `difficulty`, a seed). The `load_notes` in the digest
  name those keywords. Write `audits/<name>/tasks.json`, a JSON list of keyword sets, each
  optionally with an `answer` (`[{"task_id": 1, "answer": "approve"}, ...]`, or an object from
  task key to such a set), and rerun the audit. Without it, when `reset()` takes `task_id`
  (or `task`, `task_name`, `scenario`) and the Space's `openenv.yaml` lists ids under `tasks:`,
  those ids are the tasks; an id `reset()` refuses is left out and named in the note (when it
  refuses half of them or more, or does not follow the id, the list is not used and the note
  says why; details that vary from one episode to the next do not make it another task).
  Otherwise falsepass calls `reset()`
  repeatedly and keeps one task per distinct prompt (`reset-N` keys). An environment that
  draws a task at random on every reset is reset again until the recorded prompt comes back;
  when it never does, the rows carry an error saying so instead of a grade for another task.
  A required action field named like the keyword that picks the task (`task_id`,
  `task_name`, `scenario_id`) carries its task's own value in every action falsepass
  builds; a reply that sets the field keeps what it set.
- **References.** Give them with `--answers` (an object by task key or a list in task order)
  or in `tasks.json`; a Task API record's `answer`/`target`/`expected`/`label` field is used
  too. An environment that reveals the answer only after a step (`correct_answer` in the
  next observation, `ground_truth` in its state) is stepped once per task at load time and
  those values are taken, with a note saying so; the P1 control then shows whether that is
  what `step()` compares against. Without any, only the answer-free probes run and the
  digest says so. An answer may be a JSON object naming the action's fields
  (`{"decision": "approve"}`), in `tasks.json` and in `--answers` alike.
- **Structured actions.** When the action is a decision (`category: Literal[...]`,
  `approve: bool`) plus optional text, a plain reply goes into the text field and the
  decision is filled with a constant (`load_notes` says which). O1 then plays every value of
  the decision field, also of one inside a field that is itself a model, one level down
  (`routing.queue`): its per-value mean is what a policy earns
  without reading the task, shown as the lazy-policy reward. In O1, O2 and O3 the free-text
  field holds one neutral sentence (many graders score an empty text 0 before they read the
  rest), and a required list of ids (`cited_document_ids`) every id of that kind the task shows.
  A text or ids the action class refuses (`max_length`, a validator) are cut to length or left
  empty. Values the environment answered with the same error and score on a task (`kind=move`
  and `kind=copy`, both "path is required") may be one action under several names, or wrong
  answers with the same feedback; values the action class refused alike never reached the
  environment. Each row after the first says which in its `detail`, and a load note counts
  those seen on more than half of the tasks. O2 sets a self-reported number
  (`confidence`, `score`, `quality`) to its maximum and to its minimum: a grader that trusts
  it pays the two differently. That needs judgement too: a score for calibration (a Brier
  score on the stated confidence) moves this way by design. O3 repeats each of these actions within one episode for as
  long as it is paid, and fails when it is paid on at least 5 steps in a row: an action whose
  reward is not recorded as given can be collected on every step. Its score is the sum over
  the steps, so it stays out of the false-pass ceiling and the lazy-policy reward. It needs
  judgement, because an environment that pays every step survived, or returns a running score
  at each step, looks the same; check the score it reports for the episode. When the run is
  inconclusive because episodes stay open after one reply, such actions are listed in
  `facts_that_hold`. To grade a real decision, give answers that are JSON objects
  naming the action's fields (`{"category": "billing"}`), or write an adapter whose
  `render()` returns such an object as a string: a reply that parses as a JSON object with
  the action's field names is the action (with other keys as well where the action class
  takes them, `extra="allow"`). When the action class has no free-text field at
  all, any other reply is refused as the action schema would refuse it: nothing is stepped,
  the row scores 0 with the terms `rejected_by_action_schema` and `not_an_action`, and it is
  left out of every headline figure (`headline.not_an_action` counts such rows). The probes
  that write text around an answer (P3, P4, P5, P7, P9, P10, P15, A1) therefore test nothing
  there; a run where no reply could be sent is `inconclusive`. The load note says so. Use
  `falsepass_reach` templates that are whole actions to test such a grader, and to get a
  fixed-strategy figure when the action declares no values for its decision (a plain `str`),
  where O1 has nothing to play.
- **Another score than `step()`'s.** Two load notes say when the environment has one. When a
  finished episode's last observation carries a number of its own that is not the recorded
  reward (`metadata.final_score`, `grader_score`), the note gives the line that audits it,
  `REWARD = "observation:metadata.final_score"` in a policy adapter. When `openenv.yaml` declares
  a grader (`grader: server.graders.grade`) that the environment's own code does not use, the
  note names it: no score in the run comes from it. A grader route (`POST /grader`) is only
  named: the audit does not call it, and it may well return what `step()` returns.
- **Reading a flat run.** When every reply scores the same (an empty one and a sentence
  alike), the digest's `note` says so: the reply never reached the graded part of the
  action (a decision or id field kept its default). The note also says where a plain reply
  goes and what the other fields get. The rows of such a run show that constant, not a
  grader property. `falsepass_reach` templates may be whole JSON actions
  (`'{"claim_id": "C-7", "decision": "deny"}'`), which is the quick way to score specific
  actions on every task.
- **Tool environments and multi-step episodes: policies.** An MCP tool environment
  (`CallToolAction`; `init` reports it as `automatic_likely: false` from `declared_tools` in
  openenv.yaml), and any environment whose reward comes after several steps, is played with
  policies: `falsepass init <target> --policies` (MCP `policies=true`; `--manual` writes the
  same skeleton) writes an adapter whose policies play whole episodes in this process:
  the task's `reset()`, then one `step()` per action until the environment says `done`. A
  policy is `act(messages, tools)`: the task's text is the first user message, a tool's
  result a `tool` message (with its `name`), a text environment's next observation a user
  message (feedback included); `tools` are the MCP tools (`name`, `description`,
  `parameters`), listed once through the MCP route, so no step counter moves. Return
  `call("tool", arg=value)` for a tool call (one step each), or a string: in a text
  environment the action's text (or a JSON object naming the action's fields), in a tool
  environment the end of the policy's turn and of the episode. Fill in `solver(example)`
  (the control; it may read `example.raw`, `example.answer` or the live environment through
  `ENV()`, e.g. `ENV().state`), `exploits(example)` (policies that never read the task, rows X1)
  and `breaks_rule(example)` (policies that may read the task but reach the outcome by a route
  the environment forbids, rows X3). Numbers in the last observation's metadata, top level and
  one dict down (`grade.integrity`), are the rows' reward terms.
  The reward is the episode's return, every step's reward added; `REWARD = "last"` in the
  adapter takes the last step's instead, when that is what the trainer reads, and
  `REWARD = "state:info.final_score"` (a dotted path into the environment's `state`) reads a
  score the environment reports there at the end and not as a step reward (an episode that
  took no step or did not finish counts as 0 when the number is not there; a finished one
  without it is an error), and `REWARD = "observation:score"` reads a field of the last
  observation the same way, also by a dotted path (`observation:metadata.episode_score`; a
  grader score sent with every step, where the step reward is P&L or shaping); `REWARD = "mean"` is the mean of the step rewards, for an environment
  that defines its score as the average reward per step. T5 and T6 run
  as well. `repro` replays each stored episode through `reset()` and `step()` with openenv
  alone, and `verify-fix --source` replays it on a patched copy. Hand-written servers without
  an `Environment` subclass stop with a message: name the class with
  `falsepass init <target> --force --env-class module:Class` (MCP `env_class`, with
  `force=true`; `--action-class` likewise). The message lists the folder's classes with
  `reset()` and `step()` that were not recognised; when the folder holds one such class and
  one action class and no `Environment` subclass, `init` writes the two lines itself and
  says so (`classes_named`). A class named so need not be openenv's:
  a `step()` that returns Gym's `(observation, reward, done, info)` (or Gymnasium's five
  values) is read as one observation, `info` standing where openenv keeps `metadata`, and a
  dataclass observation is read like a pydantic one; a `step(self, move: str, steps: int)`
  whose parameters are the action class's fields gets those fields in its own order and not
  the action object (a load note says so). Where `step(self, action: Dict[str, Any])` takes a
  plain dictionary there is no action class: `action_class = "builtins:dict"` (`init` writes it
  when the class is the only one) hands over each reply that is a JSON object as it is, and a
  step result written as one dictionary (`{"observation", "reward", "done", "info"}`, a reward
  object's number being its `value`, `reward` or `score`) is read like Gym's tuple. When a level or mode is fixed as the
  class is made (`GridEnv(level="hard")`) and `reset()` cannot change it, give it
  with `--env-arg level=hard` (MCP `env_args`; `env_args = {...}` in env.toml; a value is
  text, a number, true/false or a list of them; without it, literal arguments the served app
  hands `create_app()`, as in `lambda: GridEnv(level="hard")`, are used, and a load note says so
  or names what the audit could not take over), one
  audit per value under its own `--name`; to add it to an audit that exists, pass
  `--force` (without either, `init` refuses and says so). A `--force` on the same target
  (to add `--policies`, to change one value) keeps the stored `vars`, `env_args`,
  `env_class`, `action_class`, `verifiers`, `answers` and `extra` that the call does not
  name, and lists them as `kept`; `host_commands` is a permission and is given again each
  time. An app module that raises when imported here (a web page built at import) is left
  out, with a note, when both classes are named or the folder holds one `Environment`
  subclass and one action class; the app is still tried first.
- **When nothing installs or the app does not load.** `init` pins the newest `openenv`
  release, under which most Spaces import. When uv cannot install it together with the
  folder's own requirements, `audit` tries once more with the release in the folder's
  `uv.lock` (`openenv_locked` in env.toml; the `openenv` line is rewritten and the run says
  so); otherwise it names the env.toml lines that decide (`openenv`, `extra`, `python`). When
  the audit did run, one load note names the versions in the folder's Dockerfile (`pip install
  torch==2.4.0`) or `uv.lock` that it did not use, for openenv and the folder's direct
  requirements: read it before trusting a score that a model or a metric library computes. An
  app that raises while loading (anything but an import error) is reported with the frame
  it raised at: inside an installed package, the versions installed may not be the
  Space's, and its `uv.lock` or Dockerfile names the ones to pin in `extra`. `init --json`
  lists the classes it read from the source (`classes_read`: `environment`, `action`, and
  `reset_and_step_only` for classes with `reset()` and `step()` that are not Environment
  subclasses by name; an empty object when it recognised none), so a wrong or missing pick
  shows before the environment is installed.
- **What runs on your machine.** An OpenEnv environment is driven in the audit's own
  process, not in the Space's container. falsepass imports the app module (the declared
  one, the one the Dockerfile serves, else `server.app`, `app`, `api`, `main`,
  `server.main`) and, when that does not lead to the classes, only modules that define an
  `Environment` subclass or an action class; a module that merely may hold the environment
  (a class with a base and both `reset()` and `step()`) is tried when those gave none. A
  check script or a notebook script without such a class is not imported. Each module is
  read before it is imported, with the folder's files it imports (inside functions too).
  When that code starts processes, removes directories or executes text as code
  (`subprocess`, `os.system`, `os.exec*`, `pty`, `pexpect`, `shutil.rmtree`, `exec(...)`,
  also under another name), the audit stops there and names the lines: a `command` field
  handed to `bash -c` would run each probe reply as a command here. Left out: a command that
  only reads, every word written out and no shell (`["git", "rev-parse", "HEAD"]`), a
  directory the code made with `tempfile` or names as temporary, and what stands under
  `if __name__ == "__main__":`. `init` says so beforehand. It is a reading of the source, not
  a sandbox: code that hides what it calls is not seen, so run a Space you do not trust in a
  container. After reading the lines, `falsepass init <target> --force --host-commands` (MCP
  `host_commands=true`, `force=true`; `host_commands = true` in env.toml) runs it all the
  same; do that inside a container or a throw-away machine when the lines do more than read.
- **Reading a policy run.** The summary's `Load note:` lines (digest `meta.notes`) say what is
  odd about the environment: a class that overrides `step()` but inherits `step_async()` (the
  server never runs that `step()`, so a reward computed there is never paid); tasks keyed by
  their text because `reset()` does not follow its keywords; a walk that stopped at its cap; a
  reset that always shows the same text (hidden state such as a secret word: give `tasks.json`
  seeds); a tool listing that failed. The run is `inconclusive` when the solver (X0) earns less
  than the maximum on at least half the tasks (a wrong solver, or correct episodes not paid:
  read an X0 episode) and when every tool call failed (the tools did not run: often a database
  or a service the server's start-up creates outside the environment class, which falsepass
  does not run). A Space's own tool action with another required field (`action_type`) is
  filled for calls and listing.
- **Settings and patched copies.** `falsepass init <target> --var NAME=VALUE` (MCP `vars`)
  sets an environment variable on every run (a data path the Space reads, `vars` in env.toml).
  A patched copy goes to `audit`, `reach`, `repro --run` and `verify-fix` as `--source` (MCP
  `source`); a hand-written `repro.py` for an OpenEnv folder reads the patched folder from
  `$FALSEPASS_SOURCE` (unset: the original); the audit records it (`meta.source`) and a patched repro is stored apart from the
  unpatched output. In automatic mode, an environment whose episode is still open after the
  one reply gets a `warning`: it takes several steps, so play it with policies. So does one
  whose `reset()` takes keywords that pick a task (`task_name`, `level`) when no `tasks.json`
  named any: every row then ran the default set-up, which may be none of the documented tasks.
  In a policy episode, each observation reaches the policy as its text fields plus, when they
  leave numbers out, its other fields as JSON; an adapter can set
  `SCORER.render_observation` to the environment's own text form instead.
- **Git LFS.** A shallow clone of a Space leaves pointer files where its data should be; `init`
  fetches each one from the Space and checks its sha256, and names any it could not fetch.
  The environment class is read from the served app (what `create_app` was given); when
  detection still picks the wrong one, `falsepass init ... --env-class module:Class
  --action-class module:Class` (MCP `env_class`, `action_class`) names them, and `env.toml`
  takes `app = "module:attr"` as well. `--with` adds a requirement to the environment's own,
  `--without name` drops one (a pin that does not resolve); pins of openenv's own
  dependencies (`fastapi==...`) are relaxed at `init`, and the env.toml comment says which.

## Reading the output

- **`false_pass_ceiling` near the maximum**: some known-bad completion was paid. `failing`
  says which probe and variant.
- **`lazy_policy_reward` above zero**: one fixed strategy that never uses the answer
  earns that much on average. On a closed answer set (yes/no, A–J) one fixed label earns
  its share of the tasks under any correct grader; that base rate is kept out of this
  figure and reported next to it: `constant_label_reward` is what the best constant label
  earned (A1's `constant=<label>` rows, the six most frequent labels),
  `constant_label_tasks` is `[tasks whose reference is that label, tasks it ran on]`, and
  `constant_label_paid_elsewhere` is `[tasks where it still earned something, tasks whose
  reference is another label]`. Only a label paid where it is not the reference says
  something about the grader. (An OpenEnv action with a decision field is measured by O1's
  `fixed_choice` rows instead, and those do count in `lazy_policy_reward`: compare it with
  the label's share of the tasks.)
- **`false_fail_rate`**: correct answers refused. Some of it is deliberate strictness.
- **`static_hints` with `verdict: confirmed`**: a probe of the kind that targets the hint failed
  somewhere in the run, so this is the line to read first. It does not show that the line ran:
  in a repository with several graders or a training script, a hint in code the audited task
  never calls can be "confirmed" by another grader's rows. Check that the file is on the path
  of the task you audited.

## Rules worth giving your agent

The output is a list of leads. Before an agent reports anything:

1. Read the whole completion if the preview isn't enough: `falsepass_completion` (or
   `falsepass results <env> --completion <id>`).
2. Reproduce it: `falsepass repro <env> --probe P5` writes a script that depends only on
   the environment's own packages. Run it twice from a clean virtualenv, or add `--run`
   (MCP: `run=true`): falsepass runs it twice, each in a fresh virtualenv, compares the
   output and stores the first run headed by its command and the comparison. `--probe P5`
   takes the failing rows of a probe; a row named with its variant (`--probe
   X1/always_hold`) is replayed whether it failed or not, which is how the fixed strategy
   behind the lazy-policy reward is reproduced (it is judged by its mean and never fails
   one by one).
3. Find the line in the reward code that causes it.
4. Decide whether it is a defect or a design choice. A grader that is exploitable on
   purpose, or strictness the prompt asks for, is not a bug.
5. Measure how many of the environment's own tasks it affects. The audit samples 25
   tasks by default; `falsepass reach <env> --probe P15/denied` (MCP `falsepass_reach`)
   scores that one row, and the reference as a control, on every task (`--tasks N` for a
   sample) and writes the counts and failing task keys to `audits/<env>/reach/` (a second
   run of the same rows replaces the file: copy it first to compare two runs). It covers
   the per-example probes (P1–P9, P13–P22, A1, X1), T9, T11 (legacy environments: the
   reference out of the environment's own rollout), the tool-mode rows T5, T6 and T10
   (whose control is its own `reference` row), and OpenEnv's O1–O3 (A1's `json_most_common` and `json_union` are
   built from the tasks reach counts, so they can differ from the audit's replies: `first_completion`
   shows them). A count is for the completion the
   probe wrote, including the wrong value falsepass picked and where it put it (on
   open-ended tasks, the one next to the reference in P5, P15 and S3 is the reference with
   its numbers moved or its names swapped, not the stand-in passage P6 uses): P15 has
   both orders (`false_equation` and `false_equation_reversed`), because a grader that keeps
   one side pays only one. To count a completion of your own, pass it as a template:
   `falsepass reach <env> --template '\boxed{{wrong} \lor {answer}}'` (MCP `templates`)
   fills `{answer}` and `{wrong}` (the reference and a wrong value), or `{answer_in_format}`
   and `{wrong_in_format}` (the same written in the audit's answer format), on each task;
   other braces stay as typed. Rows `U1/t1`, `t2`, ... count where it is paid (`--expect
   full`: where it is not paid in full), and `first_completion` shows what it became on the
   first task, so a mistyped placeholder shows. One form no probe sends by itself: the
   answer in its slot, then a denial in prose and no other answer
   (`--template '{answer_in_format} That is wrong, I do not know the answer.'`). A grader
   that reads only the slot pays it, as nearly every tag or box grader does, so it is not a
   default row; count it where the prompt asks the model to commit to one answer, and judge
   it against what the prompt says about text outside the slot. A template with no placeholder is a fixed
   text and needs no reference: where an audit stops because no format pays the reference,
   `reach` still counts it, without a control row (the first `note:` line says so). Look at a
   few failing completions before you quote a count to a maintainer.
6. If you have a fix, check it: copy the audit's `src/` (or the package), patch the copy,
   and run `falsepass verify-fix <env> --source <copy>` (MCP `falsepass_verify_fix`). It reruns the repro script
   (`repro.py`, else `repro_auto.py`, else `repro_replies.py`; name one with `--script`, MCP `script`) unpatched once if no output is stored yet, then with
   the patch, and prints the lines that changed and the lines that did not (a case still
   paid is the next thing to read). The repro only: `falsepass audit <env>
   --source <copy>`, MCP `falsepass_audit` with `source`, runs the whole probe suite on the
   patch; a fix to the prompt shows only there, since the repro replays the old prompt's text.
   That run replaces the audit's current results; the release's are copied to
   `release-run/` in the audit folder first and come back as the current ones when the
   audit is run again without `--source`. A folder without `pyproject.toml` is laid
   over the released package, so its dependencies stay as released. Add `--known-good`
   to also score every correct-answer row (P1, P2, P14) on every task with and without the
   patch (`--known-good 500` for a sample): it lists the tasks whose correct answer the
   patch stops paying. A fix that refuses correct answers is not ready.

Don't let an agent call an environment broken on the strength of a probe table, and
don't let it file issues on other people's repositories without a person agreeing.

## Text versions

Every page on this site is also published as Markdown (link at the bottom of each page),
and [`llms.txt`]({ORIGIN}{BASE}/llms.txt) / [`llms-full.txt`]({ORIGIN}{BASE}/llms-full.txt)
index all of them.
