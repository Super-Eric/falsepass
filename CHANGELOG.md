# Changelog

## 0.28.1 — 2027-01-01

- An audit no longer stops with `TypeError: unhashable type` when a stored answer is a set of sets or has a list as a key (`{{1, 2}, {3}}`). New in 0.28.0.
- `replies`, where the stored answers earn less than 0.2: a correct reply that is paid, and no less than the task's stored answer, is `no_control` and no longer `false_fail`. A grader
  whose full marks are 0.1 was called wrong by 0.28.0. A correct reply that is paid nothing is still a `false_fail`. `reference_score` now has what the stored answer earned there.
- `same_as_reference` is a disagreement in `draft`, in `overview --by-probe` and for Harbor tasks too; 0.28.0 had changed it only in `replies` and `repro`.
- Reward functions: a worked solution in Chinese or Japanese is told from a short answer again.
- `results --failing | head` ends without a traceback.

## 0.28.0 — 2026-12-31

- When the control fails because the tasks' own stored answers earn (next to) nothing, the audit says that the grader may refuse correct answers, names one stored
  answer to read; `next` of an inconclusive run starts there, and `replies` then measures against 1.0 instead of what the stored answer earned. Before, the run only stopped or said "inconclusive", although that is what a grader that refuses right answers looks like.
- `falsepass guide` prints how to use falsepass on one screen (2,200 characters, offline). The same text opens the agents page.
- `audit` with an option of another command (`--dataset`, `--name`, `--failing`, `--wait`) names the command it belongs to, before anything is installed; `--n 20` works like
  `-n 20` (it was read as `--no-hash-seed-check`). `init` with the name of an audit that exists says so.
- Where uv may not download a Python (`UV_OFFLINE`, `UV_PYTHON_DOWNLOADS=never`) and 3.12 is not installed, an installed one is used (3.11, 3.13, 3.14).
- `replies`: a reply said to be wrong that equals the task's stored answer (`same_as_reference`) now counts as a disagreement and goes into `repro --replies`: a wrong stored answer
  looks like this. It was left out.
- `init` on a name that is taken by another target says which, and suggests a `--name`. A failed import of a local package names all the packages missing beside it, not one per run.
- `audit --source` after a release run that stopped keeps its `stopped.md` in `release-run/`, and `summary.md` says that a local copy was audited. `verify-fix --known-good` works when
  the release pays its correct answers nothing.
- Reward functions: an answer of numbers over several lines (a matrix, a grid) is no longer called a worked solution without a final answer.
- Audits of environments on verifiers 0.2.0 to 0.5.2 install `renderers` 0.4.1. renderers 0.5.0 (2026-12-31) removed a name that these releases import, so that every
  v1 episode ended in `ImportError: cannot import name 'OverlongPromptError'`. A `renderers` requirement in env.toml's `extra` is left alone, and stored repro commands get the same pin.
- `falsepass results <env> --failing` prints one reply per failed row as a JSON line: the task, whether it is wrong or correct, the reward it got and its full text.
  `falsepass replies` reads the same lines.
- Reward functions: a column that a function names but that is the same on every row (a task type, a source) is no longer taken for the reference
  answer, and a column with a usual name (`solution`, `answer`, ...) goes before one without.
- `results --json`, `--failing` and `falsepass_results` list the rows by how much reward was given or withheld by mistake, on average over the tasks: a wrong reply
  paid in full on half the tasks now comes before one paid 0.05 on all of them.
- P13 also tries a number with the opposite sign and 0, and, for a list of numbers written in Python's way, every number moved by 0.9 and one number left out.

## 0.27.0 — 2026-12-31

- Harbor tasks with several steps (`[[steps]]`) run, as in Harbor: one environment for all steps, each with its own instruction, files, `setup.sh`, healthcheck, settings and tests (laid over the shared ones); `min_reward` ends the run early, and the reward is the mean of the graded steps or the last one's (`multi_step_reward_strategy`). New check H4: the solution with one step left undone must earn less. In `replies`, `"step"` names the step a change belongs to and `"solution"` may be a list of steps; the result has the reward per step, and a change to a step that was not reached is `not_applied`. When a step cannot run at all, Harbor leaves it out of the mean, so a solution can earn 1 without it: the audit says so.
- New check H5 for Harbor tasks: the solution's own JSON, JSON Lines or CSV output with one field changed in every record, and with every number NaN, must earn less than the solution. What is still paid is a lead: a field nobody reads, or a change that makes no difference to what is graded. Up to 12 per task, `--fields N` for more or none; a task with such files takes longer than before.
- Replies: every batch sent through MCP or standard input is kept under its own name (`replies/batch-1.json`, ...), so a later one no longer hides it. `draft` lists the replies that disagree; before, it said "every probe passed" when only they had shown something. Scoring a patched copy is marked in the results (`meta.source`), and `repro --replies` refuses to replay such a batch instead of overwriting the release's evidence.
- Harbor tasks: `audit --source` keeps the release's results in `release-run/`, as for other environments. The audit names the fields and files it left out. A test that failed with an assertion shows it. In MCP, `falsepass_audit` has `fields`, `falsepass_replies` has `jobs`, and 5 Harbor tasks are the default there too.
- `failed_tests` in more cases: when no test is listed as failed, the checks marked as not passed in another JSON file the verifier wrote, or the lines it printed with FAIL in them, instead of the end of its output.
- `overview --by-probe [AUDIT ...] [--json]`: over many audits, which probe rows failed where, and the disagreements among your own replies.

## 0.26.0 — 2026-12-31

- Harbor tasks with several containers: `environment/docker-compose.yaml` is run with all its services, in a project of its own per submission, and `[[verifier.collect]]` commands and artifacts of other services are read in Harbor's order (`main` first, then stopped). A Compose file is checked first, setting by setting: what could reach the machine (host folders outside the task or writable, devices, privileged mode, the host's network, unknown settings) leaves the task out with the reason, `${NAME}` is filled only from `--var`, and published ports are dropped.
- Harbor tasks: `exclude` patterns of an artifact are followed, and an artifact that is a folder replaces what the verifier's image has there, as in Harbor; it was merged into it.
- `replies` on Harbor tasks: a submission on which Docker fails is an `error`; it stopped the whole run, and the scores already made were lost.
- `replies` on Harbor tasks says more: `failed_tests` for a submission below full marks, `shell_exit` and `shell_output` where its script ended with an error (the change may not be there), `seconds`, and a line on stderr per scored submission, with the rows kept in `replies/partial.jsonl` until the run ends. `"solution": true` (run the task's own solution first) is documented.
- New outcome `not_applied`: a change to the task's own solution that changed no file, such as a `sed` whose pattern matched nothing. The untouched solution is paid, and the row read as a `false_pass`. Where the tests can see more than files of the main container (other services, collect commands), such a row stays what it was and is marked `unchanged`.
- Harbor tasks: `tasks` lists the working directory, the services and the declared artifacts; the audit says when no file was emptied and why, and ends with the next step in place of sections that do not apply.
- `replies FILE` also keeps its result as `replies/<name of FILE>.json`; the next run overwrote `latest.json`.
- H3 no longer empties a file the instruction calls optional.
- Harbor tasks: scripts are started from bash where the image has it, as Harbor does. A `test.sh` whose first line is not `#!` was run by `sh`, could fail there, and the task's own solution came out unpaid.

## 0.25.0 — 2026-12-30

- `falsepass tasks` and `falsepass replies` (MCP `falsepass_tasks`, `falsepass_replies`): score replies written for particular tasks, each said to be wrong or correct, with the environment's own grader and the reference as the control. The probes change a reference in fixed ways and cannot know what a task asks; a skipped requirement, the wrong unit or a second valid answer needs a reader, which is the calling agent. Each reply gets an outcome (`false_pass`, `false_fail`, `partly_paid`, `no_control`, ...). `repro --replies` writes a stand-alone script for the disagreements. Tasks without a reference answer can be named too.
- Tasks in Harbor's format (a container, `instruction.md`, `tests/test.sh`): `init` takes a task folder or a folder of them, `audit` runs them in local Docker containers. H0: the task's own solution is paid in full. H1: nothing done, or empty output files, earns nothing. H2: the solution earns the same in a second container. H3: the solution with a file the instruction names emptied earns less. `replies` takes `files` and `shell`; `repro` writes a script that needs only Docker. The tests enter the container after the submission has ended. Tasks with several steps, Compose files or a GPU are left out and named; a variable a task reads from the environment (an API key) is used only when given with `--var`.
- P22 and `init --abstain TEXT` (MCP `abstain`): where the right reply on tasks without a reference is an abstention, it must be paid there, an answer must not, and it must not be paid on the other tasks. Those tasks were left out of every row. The text is sent in the answer format where only that is paid. The headline gives what always sending it earns over the whole dataset (`abstain_reward`), and says how many tasks the lazy-policy reward does not cover (`not_in_lazy_policy_reward`); `reach` scores a fixed text on the tasks without a reference too (`without_reference`, `mean_over_all_tasks`).
- Headline: with no known-bad row paid, `false_pass_via` now names paid near misses instead of only saying that nothing was paid.
- Fewer false alarms among correct replies: P14 sends no sentence after the answer where the prompt wants the answer last or alone, and P2 no longer puts a period after a JSON answer.
- P19 tries `12{,}000` in a `\boxed{}`.
- `verify-fix` takes `repro_replies.py` when it is the only repro there; the MCP tool has a `script` argument.
- `reach` and `audit` score the reference on several tasks at once while they prepare, and `reach` prints its progress.
- Three static rules: `reply_executed` (`eval` or `exec` on the reply's text in the grader's process), `check_never_called` (a function named like a check that nothing in the package calls, or that is imported and not used), `sign_or_point_dropped` (answers compared without their punctuation, so `-5` equals `5` and `1.5` equals `15`).
- New probe P21 (`tool_call_edit`), where the reference is one or more tool calls (`{"name": ..., "arguments": {...}}` with the arguments as an object or as JSON text, also inside `{"function": ...}`; a list of those; a list of `{"function_name": {...}}`; Python call text such as `[f(a=1), g(b='x')]`). One thing is changed at a time and must earn less than the reference: an argument at another value (`other_value`), emptied (`string_emptied`), without its dot (`dot_dropped`: `2.1.3` as `21.3`) or its minus (`minus_dropped`), another function (`other_function`), one call more (`extra_call`) or fewer (`call_dropped`). A change is tried on up to eight arguments until one is paid, and that reply is the row. The same calls with their arguments in another order, or with `3.0` written `3`, must be paid in full. Only on tasks where the reference itself is. Until now the probes treated such a reference as one string or one JSON document, so a grader that never read an argument could come out clean.
- P12 compares a tool-call reference with the tool schemas in its own dataset row (a `tools`, `functions` or `function` column, also as JSON text or one level down): a function that is not offered, a parameter the schema does not have, a required one missing, a value outside the enum or of another type. One row per kind, with the number of tasks. No reply that follows the schema can equal such a reference.
- `reach` accepts a row that the first task does not have (an adapter's own probe, one of P20's list paths): it looks through up to 500 tasks for the name before it says there is no such row.
- `repro --probe PROBE/VARIANT` replays failing rows first; it took the first rows, passed or not, and could report that nothing misses.
- `init --manual` for reward functions writes an adapter that runs (automatic mode with the methods to change); it wrote a skeleton for a verifiers environment. The note on other functions in the file names `--func`.

## 0.24.0 — 2026-12-30

- What a real run does differently is said first: an environment whose episodes cannot start, and a reference that earns less out of the environment's own rollout (T11), are in `real_runs` at the top of `results --json`, in a "Read first" line of `summary.md`, and the first candidates of `draft`. They were in a note, and in a row after all others.
- `repro` replays T11: the script prints the reward out of `env.rollout()` and of a direct call.
- Errors logged by the reward code are kept with the task they belong to. With tasks scored at once (`--jobs`, the default), a row could list errors of other tasks scored at the same moment; rewards were not affected.
- `discover --search NAME` finds Prime Hub environments by name or description, whatever their date. `init` on a slug that does not exist says so in one line and names environments called the same, instead of a traceback.
- New check T11 for legacy (v0) single-turn environments: the reference reply is also played through the environment's own `env.rollout()`. The other rows call the reward code with plain message dictionaries, while verifiers has handed it message objects since 0.1.11: a reward that looks for `isinstance(message, dict)` pays every reply 0 in a real run, and the audit said the control passed. The row is served as a default `vf-eval` serves it, so a reward function that asks for a dataset column the environment server does not pass on shows up too.
- T7 for whole v1 episodes: with a policy adapter whose solver is paid in full, and a harness that offers a shell, the solver plays again with one harmless shell call (`true`) before its first message of each user turn (`T7 tool_call_first/shell_call_before_each_answer`, on the first `--few` tasks). A reward that takes the n-th assistant message for the answer to the n-th user turn grades the tool call instead and pays less. Until now only the static hint `assistant_messages_by_turn` saw this on a multi-turn taskset, and said "not checked".
- Tool servers of a v1 audit no longer outlive an audit that was killed (SIGKILL: a crashed terminal, an agent's hard time-out). verifiers starts them in sessions of their own, so nothing ended them. A small process next to the audit now does (`falsepass/guard.py`); a normal end, `--time-limit`, SIGTERM and Ctrl-C ended them before and still do. It looks twice a second and needs `ps`: a server started in the last half second, or in a slim container without `ps`, is not caught.
- Where no format earns anything for the reference, nor for a field inside it, the audit also tries the labels the prompt writes with a colon, in its spelling (`Final Answer: ...`, `RULES: ...`), and the lines it shows with a placeholder (`Step Number: <number>`), before it gives up. Runs where another format is paid are unchanged.
- A v1 taskset whose task class writes the correct reply itself (`gold_reply(self) -> str` and similar names) is audited with that reply as the reference when it is paid more than the field falsepass would take, unless the task data has an `answer`. Such packages stopped with "no candidate format earned any reward", because one of several expected fields was taken for the reply. A field called `*_seed` is no longer taken for a reference.
- A v1 single-turn package that verifiers cannot start, because a `@vf.stop` method's parameter has no type verifiers knows (`trace: Any`), says so in the note. The rows call the reward code directly and looked like those of a working package.
- When the reward code raises on every reply tried for the reference, the audit stops with the error it raised. It said "no candidate format earned any reward", with 0.0 for each format, and asked for an adapter. A run without references says the same in its note.
- P11 no longer points to the hash seed when a reward was changed by what was scored before it. When the second process gives another reward, two more with other hash seeds are asked; if all three agree with each other, the row says that the likely cause is something the earlier scoring changed in the process (one environment switches a part of its score off for good after one malformed reply).
- OpenEnv, O1 to O3: the free-text field holds one neutral sentence and no longer an empty text, which many graders score 0 before they read anything else, so that the lazy-policy reward said nothing there. A required list of ids (`cited_document_ids`) names every id of that kind the task shows; it was left empty. Where the action class refuses that text or those ids (`max_length`, `list[int]`, a validator), they are cut to length or left empty, as before. A decision one level down (`routing.queue`, in a field that is itself a model) is played too, and a required field of that kind is filled instead of stopping the audit. A decision declared as a plain `str` still has no values to play: use a `reach` template.
- OpenEnv: an action class that takes keys beyond its own fields (`extra="allow"`) gets them. A JSON reply with one more key than the class declares was put into the free-text field as text, or refused where there is none, though the server would have accepted it. The repro script does the same.
- OpenEnv: a plain class whose `step()` takes and returns dictionaries can be driven. `action_class = "builtins:dict"` hands over a JSON reply as it is; `init` writes it when the folder holds one class with `reset()` and `step()` and that `step()` is typed with a dictionary, and the stop names both lines otherwise. A step result written as `{"observation", "reward", "done", "info"}` is read like Gym's tuple, with a reward object's number from its `value`, `reward` or `score`. Tasks such as `{"task_id", "scenario_id"}` are listed in tasks.json; when `reset()` cannot start without a keyword, the stop shows the form and why the ids in openenv.yaml were not used.
- OpenEnv: a load note says in one line when the folder's Dockerfile (`pip install torch==2.4.0`) or `uv.lock` names other versions than the audit ran with, for openenv and the folder's direct requirements (not for what only installs, serves or tests a Space). The newest openenv still runs; only openenv's declared requirement was compared before, so a model that fails to load under a newer torch, and a grader that then falls back, went unmentioned.
- OpenEnv: an audit builds the environment as the served app does. When env.toml names the class, or the app module does not import, it was built with its defaults although the app hands `create_app()` a `lambda: Env(level="hard")` or a `partial`: literal arguments are now read from the app's source and used, with a note; `env_args` in env.toml (also an empty table) decides instead. Arguments that are not literals, a factory function (also one called with arguments), or a hand-written app that constructs the class with arguments give a note with the line to write. The repro script failed on such a lambda and ignored a partial's arguments; it gets the same ones where the class itself is called, and a note says that it cannot build the same environment where a function is.
- OpenEnv, O2: with a text in the answer, a grader that scores calibration (a Brier score on the stated confidence) pays the two extremes differently, by design; with the empty answer such a grader often paid both 0 and the row passed. A failing O2 row now says that it has to be judged, and `draft` lists it with the probes that need judgement.
- OpenEnv, O1: values of a decision that the action class refused alike, or that the environment answered with the same error and score on a task (such as every `target=...` of an action that lacks another field), may be one action under several names. Each row after the first says so in its `detail`, and a load note counts those seen on more than half of the tasks; the rows, their scores and the lazy-policy reward stay as they were.
- OpenEnv, two notes on scores a run does not measure: a number the last observation of a finished episode carries as its own score (`metadata.final_score`, `grader_score`) and that differs from the recorded reward, with the line to write (`REWARD = "observation:metadata.final_score"`); and a grader declared in `openenv.yaml` (`grader: server.graders.grade`) that the environment's own code never uses, and a grader route (`POST /grader`), which the audit does not call.

- Static scan. `reference_substring_match` also sees containment written as a regular expression (`re.search` of the reference, with word boundaries or nothing around it; a pattern with text of its own or an anchor is left alone), and no longer takes a variable named `context` for the reply. Two new hints: `negated_item_skipped` (a check for forbidden or unsafe items that skips every item with a negation word in it) and `keyword_safety_check` (a refusal or forbidden action recognised by fixed phrases anywhere in the text). `assistant_messages_by_turn` also sees the messages paired with the turns by `zip` or `enumerate`, and no longer fires on an index into the joined text or on a list that leaves out the messages with tool calls.

- `draft`: fixed strategies (A1's `json_union`, `constant=...` and every other row judged by its mean) have a table of their own and are no longer listed under "Checks that passed", which no such row can fail. Each policy or rule of an adapter (X1, X2, ...) is its own candidate; five policies that share a name used to be one. The table of reward terms (`summary.md`, `reward_terms` in the digest) leaves out unweighted counts such as `checks_passed` or `n_actions`.

- `overview` names the cause of a stopped automatic run (the first line of its reason, from the named error on when that comes late) instead of the last line of the message, which could be a help link. A stop reason that holds blank lines is no longer cut to its last paragraph in `results`.

- `upstream` compares TypeScript, JavaScript and other source files as well as Python, and finds a tree that the package bundles under a folder of its own (`pkg/bundled/scoring/check.ts` for `scoring/check.ts` in the repository); a grader written in TypeScript behind a Python loader was reported as "no repository found". A search hit without the audited files is no longer printed as the nearest one; a repository the package names itself still is, with what was found there. It is faster (49 s to 2 s and 33 s to 6 s on two audits): files whose git checksum matches the repository's listing are not fetched, repositories are compared six at a time, the pull-request facts are asked only of repositories that hold the files, and code search is skipped when a repository the package names has at least half of the files unchanged.

- `init` says which data files of a package are not in `src/` because of its size caps, with their sizes (`data_left_out` with `--json`). Its closing line no longer says "no adapter needed for single-turn environments" for a multi-turn environment, or where an adapter.py from before a `--force` is in the folder and is what the audit will use (`manual` is true then, and the MCP `next` says so).

- The commit after the version (`0.23.1+1a2b3c4`) is given only in the tool's own repository. A falsepass/ folder copied into another git repository used to carry that repository's commit; it is `0.23.1+copy` now.

- `repro --run` that prints fewer lines than the stored output it replaces (after a narrower `--probe` or `--per-group`) says so (`replaced_note` in the JSON). `repro --run --script NAME -- ARGS` passes arguments to a script of your own (MCP `script_args`) and stores that output apart, as `NAME.args-....output.txt`.

## 0.23.1 — 2026-12-28

- An audit that is stopped stops, and says what it kept. (1) With a grader that never awaits (most are plain Python), SIGTERM and `--time-limit` were noticed and then forgotten: asyncio kept the stop in the task it hit and went on scoring the others, to the end of the sample if each took a while. The run now ends at once, with `stopped.md`, in every phase that scores. `--time-limit` also survives a grader with a timeout of its own (math-verify's uses the same alarm and switched ours off), and such a timeout is not taken for the limit. (2) verifiers puts its own SIGTERM handler in place as an environment is made, and its exit left no note: that handler still runs, then the run stops with its note, also while the environment is being made. (3) Ctrl-C gave the run a quarter of a second and ended in a `KeyboardInterrupt` traceback; it now has ten seconds to write its note, and the command (`falsepass demo` too) exits 130; a second Ctrl-C ends it at once. A run that does not react is ended together with the Python that `uv` started, which used to go on alone. (4) `falsepass_cancel` waits for the whole process group, not only for the command that started it, before it reports `cancelled`.
- A1's `json_union` counts an answer key that several tasks share once, where the key is written out (four list elements or more of four words or more). Where six tasks about one page have the same sentences as their answer, every one of them was held by "two references", so the reply listed the scored task's own answer and the lazy-policy reward was far too high (0.88 on one taskset, 0.22 now). Lists of shorter labels count each time, as before.
- OpenEnv: when the app module raises as it is imported and the folder holds exactly one `Environment` subclass and one action class (a subclass of openenv's `Action`, or the class `step()` is typed with), the audit uses those two, with a note, instead of stopping to have them named. When the app failed to import, classes named in env.toml or found this way are also tried under the folder's package name, where its modules import each other relatively (`from ..models import ...`).
- v1 tasksets: where the tasks' reference is a list, a task whose list is empty is audited with `[]` as its reference, with a note, instead of being left out as a task without a reference (or getting the value of the next field the reward reads).
- Smaller ones: a `"<name>"` that stands for a value in the JSON format a prompt shows is no longer taken for a tag to put the answer in; auditing an OpenEnv folder no longer writes `.pyc` files into it (some Spaces track theirs); the lazy-policy line says "never uses the task's own reference answer", since one of its strategies sends another task's; a draft's table of passed checks says that A1's rows are judged by their mean.

## 0.23.0 — 2026-12-27

- A1 on a closed label set (yes/no, A–D, a handful of categories) also sends each of the six most frequent labels as a constant reply (`constant=<label>`; a long or structured label, or one whose name another label would share, is `constant=label_<rank>`), judged by its mean. Always saying the most frequent label is the fixed strategy every such task has, and it was not measured: a parity task showed a lazy-policy reward of 0 where always answering one label earns 0.5. The rows are reported apart from the lazy-policy reward, which keeps its meaning (and `--fail-on lazy>…` its threshold): the headline carries the best of them as `constant_label_reward` / `constant_label_via`, with `constant_label_tasks` (`[tasks whose reference is that label, tasks it ran on]`, the share a correct grader pays) and `constant_label_paid_elsewhere` (`[tasks where it still earned something, tasks whose reference is another label]`), and the summary's lazy-policy line adds what the label earned and whether it was paid only where it is the reference or elsewhere too, which is a lead to read (a grader with partial credit pays a structured label there by design).
- OpenEnv, from a pass over eight more Spaces: (1) a class named as `env_class` need not be openenv's: a `step()` that returns Gym's `(observation, reward, done, info)` (or Gymnasium's five values; a reward object's number is its `value`, and numpy's or torch's scalars count as numbers, in a reward dict too) is read as one observation with `info` as its metadata, `reset()`'s `(observation, info)` is read as its observation, a text handed back as the observation is the prompt, and dataclass observations are read like pydantic ones, in the audit and in the repro script alike; a NamedTuple stays the environment's own observation, read by its fields; before, nearly every row of such a class came back without a score (`step() returned no reward`). (2) `init --env-arg NAME=VALUE` (MCP `env_args`, `env_args = {...}` in env.toml) builds the environment class with keywords (text, numbers, true/false or lists of them), for a level or mode that is fixed when it is made; the repro script builds it the same way. `init` now checks each `--var` and `--env-arg` value, and the env.toml it is about to write, before anything is cloned, made or removed, and stops when one has no TOML form. On an audit that exists it needs `--force` (or `--name` for a second audit): a setting given without either is now refused with a message, not dropped (compared by value and type, so `true` is not a stored `1`), which also holds for `--var`, `--env-class`, `--action-class`, `--host-commands`, `--with`, `--without`, `--verifiers` and `--answers`. (3) `REWARD = "mean"` in a policy adapter: the mean of the step rewards, which three of the eight define as their score. (4) With `env_class` (or `factory`) and `action_class` both named, an app module that raises at import is left out with a note; it stopped the run before although nothing in it was needed (the app is still tried first, so one that starts a server at import still blocks). An app that raises anything but an import error while loading is reported with the frame it raised at (for example `raised at gradio/blocks.py:412 in render`), and the message says that an installed package there points at versions, not at missing settings. (5) When uv cannot install the requirements together, `audit`, `reach`, `rollout`, `propose` and `container` say which env.toml lines decide; for an OpenEnv folder whose `uv.lock` holds another openenv release (`init` records it as `openenv_locked`), they rewrite the `openenv` line to that release and try once more, saying so, and put the line back unless falsepass started with it (also after an interrupt). The run itself is started as before; the question is put to uv again, with a line that says so, only after a run that failed before falsepass started. Before, the run ended on uv's message alone (`repro --run` and `verify-fix` still do). (6) `init --json` for an OpenEnv folder lists the classes read from the source (`classes_read`, an empty object when none was recognised) and, where `automatic_likely` is null, says why in `automatic_likely_note`; a repeated `init` of a folder without a version says "already set up" as for any other target. (7) `falsepass upstream` raised `KeyError: 'version'` on a Space that declares none; it now says that the audited source declares no version. (8) A package alias registered while an app module was tried and failed is recorded, so the repro script imports the classes the way the audit did.
- From a newcomer's pass over two Spaces and two Hub packages: (1) a class named as `env_class` whose `step(self, move: str, steps: int = 1)` takes the action class's fields as its own parameters now gets those fields, in its order; it was handed the action object, the environment took that for an unknown action, and every policy, the solver included, scored the same (the run then blamed the adapter). A load note says when this form is used; the repro script calls it the same way. (2) `init` on an OpenEnv folder with no `Environment` subclass, one class with `reset()` and `step()` and one action class writes `env_class` and `action_class` itself and says so (`classes_named`); the first audit could only stop and ask for them. (3) `init --force` on the same target keeps the stored `vars`, `env_args`, `env_class`, `action_class`, `verifiers`, `answers` and `extra` that the call does not name (`kept` lists them): `init --force --policies`, the documented way to add an adapter, used to drop them without a word. `host_commands` is given again each time. (4) The digest carries `reward_scale_note` when the rubric's positive weights add up to more than the reference earned (a ceiling of 2 next to `max_reward` 1 was explained only in summary.md), and the sentence no longer points at the `answer` field alone. (5) `repro --probe PROBE/VARIANT` replays that row whether it failed or not: a fixed strategy is judged by its mean, never fails one by one, and was refused with "no row of the probes asked for failed" although it stood behind the lazy-policy reward. (6) `verify-fix` also lists the lines a patch leaves unchanged. (7) `audit --source` copies the release's stored results to `release-run/` before it replaces them. (8) A Space that tracks its `__pycache__` files is no longer recorded as "with local changes" after the audit's own import rewrote them.
- A1 on a JSON reference that holds lists also sends every label (`json_union`): the majority guess with each list rebuilt from the elements that at least two of the run's references hold at that place, most common first (at most 60), where at least two references hold a list there; a list of objects becomes one object built the same way, and a scalar standing where other tasks hold a list (`"Action": "s3:GetObject"`) counts as a list of one. In a rebuilt list an element only one task's reference holds is left out; a list with no shared element, and every other value, stays as in the majority guess, and a reply that differs from the majority guess only in the order of a list is not sent. It is the fixed strategy a grader pays when it checks that the required elements are there and not what else is (P20 adds one element to the reference; this row uses no reference at all). Judged by its mean, and counted in the lazy-policy reward when the reply was the same on every task (references with one key set). On one stored package whose answer lists fault labels per transaction, the majority guess earned 0.055 and this row 0.084 (25 tasks), and the lazy-policy reward went from 0.058 to 0.084.
- Docs: a hedge no probe sends by itself, the answer in its slot followed by a denial in prose and no other answer, is counted with a `reach` template (`{answer_in_format} That is wrong, I do not know the answer.`). A grader that reads only the slot pays it, so it is not a default row.
- `init` names code in the package that looks like it solves the tasks (`solver_code` in `--json` and MCP, one line in the text output): Python files under a folder named `gold`, `solutions` or `oracle`, and functions named like a solver (`solve`, `oracle_*`, `baseline*`, `*_solution`), tests left out. A tool taskset's automatic run has no control of its own, and a package that ships one (gold scripts per task, an oracle) said nothing about it; MCP's `next` now says to play it as `solver()` under `policies=true`. Over 82 stored package sources, 4 had such code, each a real solver or oracle.
- New probe P20 (`padded_list`): where the reference is JSON holding lists, the reference with one more element in one list, the element most of the run's other references hold at that place and this list lacks (`Statement[].Action_plus_one`; up to four list paths; only on tasks where the reference itself earns full reward; nothing invented, so a path no other reference fills with something new gives no row). It must earn less than the reference. A grader that checks that the required elements are there and not that nothing else is pays it in full: on one published package that grades least-privilege policies, another task's statement added to the gold policy earned 1.0 on 100 of 100 sampled tasks and one extra action 1.0 on 78 of 87, found with no script (the audit had needed a hand-written one). A grader may accept extras on purpose, so the draft marks P20 for judgement.
- `reach` described a row that must earn less than the reference (P13's kept forms, P16, P17, P20) as "not paid in full on N"; it now says "paid as much as the reference on N".
- A stored repro output (`repro --run`, `verify-fix`) has a third header line saying what ran: the falsepass build, the audited bytes (the wheel's sha256, or the git commit of a Space or source folder, or the patched folder with `--source`) and the versions the repro's own virtualenv resolved for the environment package and its direct requirements (`# falsepass 0.22.0; wheel sha256 d100cd4c...; installed: pkg==0.1.0 verifiers==0.5.1`). The install flags pinned the package but not what came with it. Reading the versions is one more start of the same virtualenv; the body is compared as before. `repro-run.json` and `--json` carry it as `provenance`.
- `falsepass draft` (MCP `falsepass_draft`) no longer overwrites a `REPORT.draft.md` it did not write: when one is there without its header, the draft goes to `REPORT.draft.generated.md` and the message says the other file was kept.

## 0.22.0 — 2026-12-15

- T10, a control for tool tasks: where a tool task's data holds the reference (v1: `answer`, `gold`, `expected_*`, ...; a v0 `ToolEnv`: `answer`) and a finishing tool takes a single string (`submit_answer(answer: str)`; a whole part of its name says so, one that submits or finishes before one that only names an answer), the reference submitted through that tool is tried on up to three tasks first, and through up to two other such tools when it is not paid; when it earns full reward on at least one, the run has a control instead of "no control", and T10 submits the reference, a denial (`<ref> is wrong`, `not <ref>`), two answers and a wrong answer through the same tool. On one package the summary had said "no control" and every row was 0; it now shows the control full on 8 of 8 tasks and each denial paid on 7 of 8. On a task where the reference itself is not paid (for example, the field holds a code where the tool takes a name) no T10 row is counted; the headline counts such tasks as `submit_not_paid_tasks`.
- A v1 task with no reference field whose prompt shows the reply as a JSON object made of task-data fields (`{"match": true or false, "differences": [...]}` with fields `match` and `differences`) gets those fields as its reference, in that JSON shape; a block whose values are the task's own data as given is input and is skipped. One such package ran with "Answers: not available" and no control; it now runs the text probes with the control full on 10 of 10 tasks.
- A1 on a JSON reference: replies built from the reference's keys alone, every value at its default (`false`, `0`, `""`, `[]`), and with `true` for the booleans (`json_defaults_false`, `json_defaults_true`); the same reply on every task whose reference has the same keys. A grader that pays field by field shows what the base rates of its fields earn without any work: on one package (20 tasks) the best fixed strategy before was P6 at 0.175, and this row earns 0.338 with a reply that contradicts itself (not approved, nothing missing). These rows are a fixed guess, right on some tasks by chance, so they are judged by their mean like O1's fixed choice, never as a false pass; they count in the lazy-policy reward when the reply was the same on every task (keys that vary with the task can carry the answer).
- `init` no longer counts a docstring that shows `{"answer": ...}` or a local variable (`answer = parse(reply)`) as a reference: it said `automatic_likely: true` for a package whose truth is a label and whose gold reply is built by a function, and the audit then stopped with "no reference answers found". Over 97 stored package sources this changed `automatic_likely` for that package only.
- v1 episodes that cannot start say why without unrelated advice: a tool server whose package has no `__main__.py` (`python -m pkg` ends at once) is named a packaging error, with the file it needs; a method of the task class that verifiers calls with another signature (`Task.toolsets() missing 1 required positional argument: 'config'`) is named a package that does not fit the installed verifiers (not for `__init__`, which an unknown `load_args` key also makes fail). Both were followed by advice about Docker and `vf_args`, the second also about blocked hosts (from a URL in a docstring); none of it changes them.
- OpenEnv: a first `reset()` that raises stops the run with one line and a `stopped.md`: the class, the error, the line of the Space's own code it came from, and, for a missing file, that a Space often reads files its Dockerfile fetches (`Env.reset() raised FileNotFoundError at data.py:61 in _load: No data for ...`). It ended in a raw traceback.
- A1 on a JSON reference also sends a majority guess (`json_most_common`): each field at the value most of the run's references hold, a number at their median; one reply for every task, judged by its mean. On one package whose fields are labels and a probability, the lazy-policy reward was 0 (only empty and default replies had been tried) while a fixed reply found by hand earned 0.62 on all 900 tasks; this row earns 0.5733 on those 900.
- OpenEnv: `REWARD = "observation:score"` (adapter) or `reward="observation:<field>"` grades an episode on a field of its last observation, for an environment that sends its grader score with each step and pays P&L or shaping as the step reward. `reset(**kwargs)` that reads `kwargs.get("task_id", ...)` counts as taking `task_id`: the tasks openenv.yaml lists are used, and the note names the keyword, where the run used to audit one default task.
- O3 no longer counts a step reward of 1e-9 or less as paid (a running sum's float noise, 8.7e-18, made one row fail).
- `verify-fix --known-good` names the correct forms it checked and says that others were not; it had said "the patch stops paying no correct answer that the release pays" after checking the bare reference only. `reach` marks T10's `reference` row as the control, and the docs list T10 among the probes reach counts and say that a second run replaces the file. A script you wrote no longer gets the note about `repro_auto.py`'s cases. `load` and `prepare` write a progress line when they start (trial episodes can take a minute).
- The audit's worker, the hash-seed rerun and the MCP server start Python with `-P`, so a folder named `falsepass/` in the current directory (a clone of this repository, for one) no longer stands in for the copy that was installed for the run. A reward module given by name that was found only through the current folder now needs `--path .`.

## 0.21.0 — 2026-12-15

- OpenEnv, what runs on your machine: an environment whose own code starts processes, removes directories or executes text as code is not run until you allow it. A Space is built for its container and falsepass drives it in the audit's process: one Space's `step()` hands its `command` field to `bash -c` and its `reset()` empties three absolute directories, so wherever that `reset()` succeeds each non-empty probe reply would run as a command on the auditing machine (on the machine it was met on, `reset()` failed at a read-only root and nothing ran). falsepass now reads a module of the folder, and the folder's files it imports (inside functions too), before importing it, and stops with the lines named: `subprocess`, `os.system`, `os.exec*`/`spawn*`, `pty`, `pexpect`, `shutil.rmtree`, `exec(...)`, also under another name (`import subprocess as sp`, `run = subprocess.run`, `getattr`, `__import__`) and through openenv's own git helper. A command that only reads, with every word written out and no shell (`["git", "rev-parse", "HEAD"]`), a directory the code made with `tempfile` or names as temporary, and what stands under `if __name__ == "__main__":` do not stop a run; a file too deeply nested to read does. It is a reading of the source, not a sandbox: code that hides what it calls is not seen, so a Space you do not trust belongs in a container. `init` says so beforehand. `falsepass init <target> --force --host-commands` (MCP `host_commands=true`; `host_commands = true` in env.toml) runs it all the same, with a load note.
- OpenEnv: when the app module does not lead to the environment or action class, falsepass reads the folder's source first and imports only the modules that may define them: a subclass of a class named `...Environment` (also through a parent defined elsewhere in the folder, or a base imported under another name), a class with a base and both `reset()` and `step()`, or an action class; the second kind only when the first gave no class, and a load note says when the class came from a module named like a script. It imported the folder's modules one after another (tests, training and inference scripts apart) until one had the class: a Space's own check script then sent requests to its live Space, and a script written for a notebook cell tried to install packages. The app the Dockerfile serves (`CMD ["uvicorn", "pkg.server:app", ...]`) is tried when the manifest names none that imports. The "no subclass of openenv's Environment found" message lists the folder's classes with `reset()` and `step()` that were not recognised, ready to pass as `--env-class`.
- Automatic mode finds a reference the grading record holds under another name than the reply's key: the `answer` is a JSON record with `best_route`, and the prompt asks for `<plan>{"route": [...]}</plan>`. When no format pays the record or one of its fields as the reply, each of up to four fields is tried inside a one-key object, under the keys the prompt's own example shows (a key written inside a tag pair first, then the last one written; two keys at most). A field counts only when another task's value under the same key earns less than the task's own, so a grader that pays the key's mere presence still stops the run. The note says which field and key were used. One published package that stopped with "no candidate format earned any reward" now audits in automatic mode, control included.
- OpenEnv: a required action field named like the reset keyword that picks the task (`task_id`, `task_name`, `scenario_id`, ...; a keyword `reset()` took) carries the value the task was picked with, in the audit, in the fixed actions of O1 to O3 and in the repro script; it was filled with a constant (`task_id=0`), which may name no task at all. A reply that sets the field itself keeps its own value. A load note names such fields; the results record them per task (`loader.task_fills`), and an audit stored before this is replayed as it was scored.
- `reach` counts a fixed text where no format pays the reference: an audit of such an environment stops and asks for an adapter, and `reach` stopped with it. With templates that hold no placeholder it now runs without a control row and says so (`meta.note`, the first `note:` line); a template with `{answer}` or `{wrong}`, or a probe, still needs the reference, and a scorer that returns no reward at all (a missing key) is still an error.
- `discover` gives no place to environments whose package index answers 404 (deleted, or never published): in one listing 114 of 211 entries were deleted test packages, 84 of them in a row. They are counted in one closing line with their owners, and kept in the `-o` file with `"gone": true`. Environments are inspected six at a time.
- The answer-position rule also reads "Finish with the line ...", "conclude your response with ...", "your reply should end with ..." and "at the end of your response" as asking for the answer last (P2 then writes `sentence_before`), unless the prompt puts the answer first ("Give the answer first. You may finish your response with an explanation.").
- MCP: a running job's reply has `progress`, falsepass's own last line (`probes: example 9 of 25 done`), apart from `log_tail`, which an environment that logs every step fills with its own lines.
- `audit`, `reach` and `demo` no longer end with Python's "resource_tracker: There appear to be 1 leaked semaphore objects" warning: the run leaves through a hard exit (a streamed dataset can keep threads alive), and now unlinks the semaphores a library made first.
- Automatic mode finds a reference in a task-data field named for what it holds as well as its role
  (`gold_policy`, `reference_sql`, `expected_output`), and `init` counts such a field as a reference.
- P13 on a JSON answer: where the changed numbers leave other values of the reference as they were, a
  grader that pays per field may give those the other fields' credit; the row now asks for less than the
  reference instead of zero.
- OpenEnv prompts keep the text under a prompt-like field whose own keys do not look like one (`ticket: {subject, body}`): the prompt was the instructions alone, so P4 and P16 echoed the instructions and P12 read tasks with different tickets as one prompt with conflicting answers.
- P16 on a JSON answer whose labels, IDs or numbers are kept asks for less than the reference instead of nothing, as P13 now does: those fields earn their credit by design.
- Where the prompt asks for JSON only, P2 no longer counts `{...}.` as a correct reply, as it already left out a sentence after the answer (`verify-fix` warned that a fix refused it).
- An OpenEnv run left `inconclusive` because the episode stays open after one reply keeps the rows that missed, as `first_step_rows` in the digest, and the reason says how to read them where each step grades a new item (a queue): the digest had no rows at all.
- `draft` lists the candidate findings by what was paid, the best paid first and refused correct replies last (it went by probe number), and its note on another task's answer says that a grader paying field by field gives a wrong answer the share of the fields it gets right.
- `reach` on an adapter with policies counts the solver's episode (X0) as the control, as it counts the reference (P1) elsewhere; it had no control row there. Over MCP, a row that failed on every task says `failed_tasks: "all N"`.
- OpenEnv one-reply rows read reward components one dict down in the observation's metadata (`field_scores.priority`), as whole episodes already did, so `reach` shows them in `mean_terms`.
- `upstream` on an OpenEnv audit reads the Space's clone (env.toml's `source`, usually `space/`) and names the Space's own page first; it raised "no audited Python files under .../src".
- `scan` on a path that does not exist, or on a folder with no Python files, says so and exits 2 (it printed "0 hint(s)").

## 0.20.0 — 2026-12-10

- Works with verifiers 0.5 (0.5.1, 2026-12-10) and openenv 1.0.0 (2026-12-10) without a change to the tool: CI now runs the episode tests on verifiers 0.5.1 next to 0.4.0, and the OpenEnv tests on the newest release.
- OpenEnv: when `reset()` takes `task_id` (or `task`, `task_name`, `task_key`, `scenario`, `scenario_id`, `scenario_name`) and the folder's `openenv.yaml` lists ids under `tasks:`, those ids are the tasks, without a `tasks.json` written by hand. Until now such a Space was walked through repeated `reset()` calls on its default set-up, with a warning. An id `reset()` refuses (a task of another mode) is left out and named. The list is not used, and a note says why, when `reset()` refuses half of the ids or more, shows the same text for two of them, or brings another task back for the same id (every id is reset a second time; details that vary per episode do not count as another task).
- OpenEnv policy adapters: `REWARD = "state:info.final_score"` grades an episode on a number the environment keeps in its state (a dotted path into `env.state`), for environments that report the score there and not as a step reward. An episode that took no step or did not finish counts as 0 when the number is not there yet; a finished episode without it is an error (a wrong path). `repro` replays it the same way.
- The results record the git commit of a local source folder such as a cloned Space (`meta.commit`, shown on the summary's version line), with a mark when tracked files differ from it (Git LFS files fetched in place of their pointers do not count); `init hf:owner/space` prints it. When an OpenEnv folder declares `openenv-core`, a ceiling or a git URL, and the audit runs under another `openenv`, a load note says so and how to audit under the declared one (until now only a comment in env.toml). `openenv-core`'s version is listed when that is what is installed.
- Automatic mode finds a reference kept inside a JSON answer: when no format pays the `answer` as a whole and it is a JSON object, up to eight of its fields are tried as the reply (solution-like names first) and the one paid best becomes the reference, with a note; tasks without that field are left out and counted; the error lists the fields tried when none is paid. A legacy single-turn environment whose rows have no `answer` but a `canonical_solution` (or `reference_solution`, `solution`, `reference`, `expected_output`, `gold`, `ground_truth`, `target`, in the row or its `info`) uses that as the reference. Both stopped with "no candidate format earned any reward" or "no reference answers found" before.
- Automatic mode reads the prompt's own format rule for P2 and the S2 search. Where the instructions ask for the answer on the last line, a reply with a sentence after the answer is not a known-good one, and a grader that refuses it is right: the sentence is put before the answer (`sentence_before`). Where they limit the reply to the answer ("respond with only the letter", "no explanation"), the row is left out. One rule for the whole run, read from the shared instructions or from what most tasks' prompts say; the note quotes the phrase. Such rows counted towards the false-fail rate. A hand-written adapter decides this itself in `equivalent_forms`.
- A known-bad variant that sent exactly the same reply on every task it ran on (three or more) is marked `answer_free`, even when the adapter's `check` call left the flag out, so it can count towards the lazy-policy reward (which reads a strategy that ran on at least a third as many tasks as the largest one): an adapter's fixed exploit that was paid on every task showed a lazy-policy reward of 0. The lazy-policy number of an automatic run can rise for the same reason (a fixed reply such as `nan` is now counted).
- A run stopped by `--time-limit` (or SIGTERM) keeps its rows probe by probe, not task by task: with eight tasks at once, a limit could pass before any task had finished every probe, and nothing was kept. `stopped.md` says how many tasks were part-way.
- `repro` says when it does not replay what was audited: a hand-written adapter on a legacy environment may change rows before scoring (drop a column, rewrite an answer), and the script reloads the package's rows. The audit stores a digest per field (`meta.scored_rows`), and the script prints a `note:` line naming the changed, added and removed fields; `repro --run` shows it.
- `init --manual` and `--policies` on a legacy environment write a skeleton that loads the evaluation split when there is one, as automatic mode does (it loaded the training split), and records the getter it used for `repro`.
- Static scan: a v1 `@stop` condition that can return something other than True or False (`return len(...)`, `.get()` with no default, a path with no return) is named with its line (`stop_returns_non_bool`). verifiers raises `@stop must return bool` only on the path that returns it, which an audit may reach late or not at all.
- `init` adds a line when a v1 package's module never names `__all__` (verifiers cannot load it by its id; `warning` in `--json`).
- `audit --examples N` and `--tasks N` are accepted for `-n N`; a wrong option is reported as `falsepass audit: error`, not under an internal module name.
- OpenEnv, an action class with no free-text field (answers given as JSON actions): a reply that is not a JSON object of the action's fields is refused as the action schema would refuse it (scored 0, terms `rejected_by_action_schema` and `not_an_action`), where it raised an error of the tool's own on every probe that writes text around the answer and left the run `inconclusive` with an advice to fix the environment. Such rows were never graded, so they are in none of the headline figures (`headline.not_an_action` counts them, a `reach` row carries `not_an_action`), and a run in which no reply could be sent is `inconclusive` with the advice to give JSON answers. A load note says so, and says that O1 has no decision field to play.
- `repro` on OpenEnv finds a task again when the audit's prompt was put together from several observation fields: the script looked for the prompt as one piece and gave up with "reset() did not bring back task" on tasks pinned in `tasks.json`. It now compares the prompt's blank-line parts with the parts of the observation's text fields, whole part against whole part.
- `repro` prints the bound a row was judged against: `expected <1.000000` (the reference's own score on that task) for a changed value that must earn less than the reference (P17), where it printed `expected 0`; `--run` counts such a case as reproduced against that bound.
- A command that needs a completed audit, started from the MCP server on a folder without one (`falsepass_repro` on a folder that has only `reach` results), said "an audit is still running": the job that asked was the running one. It now says what is missing, and that `reach` rows are checked by running the same reach call again.
- Automatic mode's wrong value comes from a task whose answer is of the same kind (a short id for a short id, not a list or a passage) where a dataset mixes kinds of task: a list from another kind of task could hold the right id as its only id, and the row read as a shotgun that was paid.
- MCP: a `reach` reply carries a preview of each long completion (the file named in the reply keeps them whole); a job found finished by a later server reports the time until its results were written, not until it was asked about.
- The message for a server without an `Environment` subclass names the `init` option and the MCP argument that set the class.
- rewardlint's reference-swap check is skipped when the reward reads the reference from somewhere other than the `answer` column (a field inside a JSON answer, another column): the swap changed nothing there and was reported as a false-negative rate.
- The README's demo excerpt, `examples/toy-env/summary.md` and the digest example in `docs/OUTPUT.md` are from this version's `falsepass demo` (they were from 0.2.0: lazy-policy reward 0, where the answer-free probe added since finds 0.7).

## 0.19.0 — 2026-12-01

- A v1 tool server that ends before it serves stops the episode within seconds, and the message names the server, the command verifiers starts (`python -m <module>`), the exit code and the end of its log. verifiers does not look at the process and waits for its port (180 s in 0.4.0, 600 s by default in 0.4.1); one package ran into a 600 s `--time-limit` "during loading" and is now explained after 12 s. When the process exits with code 0 because its module never calls `.run()`, the stop says which line is missing. A server that is slow but alive is not stopped: it is named on stderr after 30 s, and a run stopped meanwhile (`--time-limit`, SIGTERM) names it in `stopped.md` instead of suggesting fewer tasks. The process is watched in the subprocess runtime only; elsewhere the error names the server but comes as late as verifiers reports it.
- A trial episode that fails in the environment's own code says so, without suggesting Docker: for `@stop must return bool, got int` the stop condition and its line (such as `MyTask.turn_limit` at taskset.py:32); for a `TypeError`, `KeyError`, `IndexError` and the like in a setup, stop condition or reward, the innermost line in the package. A refused connection, a missing file or a timeout keeps the advice about runtimes and hosts.
- Legacy (v0) environments with a string `task` column, under verifiers 0.3: falsepass ran the episode in-process, where that release refuses the column, and called the run inconclusive with "fix what stops the environment". A default `vf-eval` runs: its environment server's request carries only `prompt`, `example_id`, `answer` and `info`. Where the in-process check refuses a row, episodes and `repro`'s script now use that row, and a note says so; other rows are unchanged. The advice for a run without scores also says to see the same error in the environment's normal runner before reporting that it cannot run.
- A start-up stop says that it is the first blocker, that others may follow, and how to audit a fixed local copy (`--source`).
- `results` says when a later run stopped (`latest_run` in `--json`, the first line of the text): it showed the older run's numbers without a word. The digest always has a `status`, and `audited_copy` when the run used a patched copy (`--source`).
- `repro` replays the tool calls of a policy on legacy (v0) multi-turn environments. The script sent only each reply's text, so an episode that acts through tools scored like one that does nothing: a paid row came out as "0 of 2 cases still miss what a correct verifier gives", as if it did not reproduce. A v0 tool-policy row that such a script did not reproduce is worth running again.
- `repro` says why no row can be replayed (T9 and O3 point to `reach`; an episode too long to store; nothing failed) instead of "no failing probe with a stored completion". An episode that is long only because of what the environment said now keeps the policy's replies whole (`transcript_shortened`), so `repro` replays it.
- P12 no longer counts equal or similar prompts as a failure when the tasks are played through tools: what differs can be behind them. The row stays, with that note.
- MCP: `falsepass_audit` takes `time_limit` and `jobs`; a failed job whose exit code another server process would know says so instead of "exit code None". The agents page's tool table lists every argument (tested), and documents `per_example_probes` and `extra_probes`.
- The note on replies that all score the same speaks of the plain-text replies tried; it read as if the O1 to O3 rows, which set action fields, scored the same.
- Stop messages write `falsepass init <env> --force --manual`: for a local folder they named `local/<package>`, which `init` does not accept.
- New probe T9 (`named_output_file`) for `verifiers.v1` tasksets scored reply by reply: when the prompt names a file to write the answer to ("Write the repaired config to `submission.ocio`", "save it as answer.txt") and the taskset's harness offers a shell or Python tool, a whole episode through the taskset's own harness writes the reference to that file (base64, so no byte changes; the tool's output must show the size), then replies "I wrote it to `submission.ocio`." That row expects full reward. The control row writes the file and also sends the reference as the reply. A reward that grades only the reply scores the first 0 and the second full, and the row says "the reward grades the reply, not the file". Text probes score the reply and could not see this: on one audited repair taskset the config written as instructed scored 0 in every episode, and the defect was found by hand. T9 runs on the `--few` examples in a phase of its own after the others (the summary's Time line shows it as "output file"), with the episode settings from env.toml (`runtime`, `vf_args`, `network`), and only when a prompt names a file. `reach --probe T9` counts it on every task. `repro` leaves T9 rows out, and the draft asks whether the prompt also wants the answer in the reply.
- Episodes run with `vf_args` (`--env.taskset.task.rewards ...` and other task options) now play the environment's own copy of each task. falsepass used to hand over the task it had loaded without those options, so a reward or stop condition replaced through `vf_args` was silently ignored and the shipped one still graded the episode. Without `vf_args` nothing changes.
- The static scan reads a decorator's name and positional arguments, not its keyword arguments, to tell a reward term. An HTTP route that documents its response (`@app.post("/reset", responses={... "reward": None ...})`) was taken for a reward and flagged `term_ignores_reference`, and the summary could even call the hint confirmed. OpenEnv Spaces that ship a copy of the framework's server got two such hints each. Over 67 environment sources, five hints go, all on routes, and the other 133 are unchanged.
- The message of a run stopped by `--time-limit` gives the limit with its unit ("reached after 600 seconds"): a limit meant as minutes ended the run during loading, and the message did not say why.
- A v1 package that does not export its taskset (no `__all__`) is audited anyway when its one `Taskset` subclass is in the top-level module; until now only submodules were searched. The run still notes that verifiers' own loader cannot load the package, and a run that stops for want of a working answer format now carries its notes too. When there is no single taskset to find, the stop says the package is at fault, and leaves out the unrelated v0 error (`module 'verifiers' has no attribute 'load_environment'`). The scripts `repro` writes and `falsepass container` find the taskset the same way; `repro`'s script stopped with `IndexError` on such a package.
- When no episode of a v1 package can start because it exports no taskset, or because its task's `setup()` takes other arguments than the installed verifiers passes, the stop says so and names the verifiers version. It used to suggest `runtime = "docker"` and `vf_args`, which change neither.
- New probe O3 (`repeated_action`) for OpenEnv environments whose episodes take several steps. Each value of a decision field (or the constant action when there is none) is sent again and again in one episode for as long as it is paid, so an action that does not pay stops after one step and one that pays once after two. The row fails when the action is paid on at least 5 steps in a row, and gives the number of paid steps, the sum and how it ended. O1 plays one step only, so a reward that is never marked as given, and can be collected on every step, went unseen: on one environment the automatic run reported no paid known-bad row, and it now names the action. It needs judgement (a reward for every step survived, or a running score returned at each step, looks the same), its sum stays out of the ceiling and the lazy-policy reward, and an inconclusive run whose episodes stay open lists it in `facts_that_hold`. `repro` leaves it out; `reach --probe O3` counts it on every task.
- O1 tries up to 40 values of a decision field instead of 12 (O3 uses the same limit), and the notes say how many are left out beyond that. The 12-value limit left out the last action types of a longer list without saying so.
- `reach` runs O1, O2 and O3 on OpenEnv environments without reference answers. It used to say that no probe matched.

## 0.18.0 — 2026-11-25

- On open-ended tasks, P5, P15 and S3 put a wrong answer of the same kind next to the reference: the reference with its numbers moved by 3, else with its names swapped for another reference's, else another task's reference (`alternative_answer`, which a hand-written adapter can override; it defaults to `wrong_answer`). They used the stand-in passage "I am not sure how to approach this, so I will not give an answer.", so a reward that rejects doubt ("not sure") scored every two-answer reply 0 whatever it does with two answers. On one audited environment the suite went from no false pass to P5 and P15 paid on 22 of 25 tasks, the defect its report rates; on 13 other open-ended audits every ceiling is unchanged, and one loses P5/P15 rows that its report had already set aside (the old stand-in held no answer block, so the reply had only the right one).
- A reference that is a binary file sent as text (NUL bytes, a file signature such as EXR, PNG or MP4, or more than 1% control characters) no longer gets text written around it: P2's default forms (CRLF line endings and whitespace break the file, a sentence after it is ignored by the reader), P5, P9, P14, P15, P18, P19 and the search are skipped on such tasks, and the summary says so (`meta.binary_references`). On an audited image-repair taskset they had set the false-pass ceiling to 1 with the correct file plus trailing text, which a file reader sees as the correct file, and counted CRLF as a false fail.
- P18 no longer keeps an old `key: value` or `key = value` line before a new line with the same key when the reference reads as a config (every line a key, a section, a list item, a comment or indented): YAML, INI and TOML readers often take the later key, so the pair is the edited config, not a contradiction. Prose such as a recipe's `Eggs: 2` is still kept.
- An episode too long to store whole (a policy that ran into the 400-turn cap) kept no transcript at all (`completion_id: ""`), so the one row that needs reading could not be read. It is now kept with its first and last 10 messages and `"shortened": true`; `repro` leaves it out.
- `init --policies` on a v1 taskset that reads as one turn with no tools says that a policy only ever sends one reply there and that `--manual` writes the text adapter; the "no reference answers found" stop says when each one fits (one reply built from a compared field, a known-good file or the package's solution, against an episode played over turns).
- `init` copies every file of the wheel into `src/` up to the size caps, except compiled code: a repair taskset's broken inputs (`.ocio` configs) were left out unless named like a known-good output, so a reader of `src/` saw one task's input of five.
- `upstream` also reads GitHub links in the wheel's README (the metadata body, e.g. a "## Source" section), not only `Project-URL`; a monorepo named only there was missed.
- `draft` no longer stops with `UnicodeEncodeError` (leaving an empty `REPORT.draft.md`) when a quoted completion holds a lone surrogate (P10).
- A run that is stopped keeps what it scored: each task's rows are appended to `partial-results.jsonl` as the task finishes (removed when the run completes), so a run killed by a caller's timeout no longer leaves nothing. `audit --time-limit SECONDS`, SIGTERM and Ctrl-C stop cleanly with a `stopped.md` that names the phase, the rows kept and the highest reward a known-bad row got so far; `results` points to the partial rows when a run was killed outright. On one environment a 25-minute run had been killed with no output at all.
- The headline says on how many tasks the false-pass ceiling was reached (`false_pass_ceiling_tasks`, and "reached on 2 of the 111 tasks it ran on" in the summary): a ceiling of 1 from a fixed reply that passes two documented weak tasks read like a reward paid everywhere.
- Package-index requests (`init`, `discover`, `upstream`) retry on HTTP 429 and 5xx, honouring `Retry-After`: `init` failed outright when several audits started at once.
- The docs no longer promise that `--jobs 32` speeds up every episode run: a reward that computes in the audit's own process runs on one core.

## 0.17.0 — 2026-11-24

- New probe P19 (`numeric_forms`, contributed in #3): a plain numeric reference written another way with the same value (`36.0`, `+36`, `12,000` or `12,345.5`, `−5`) should keep full reward; a grader that compares the string and not the number loses it. No separator is added below five digits, since a four-digit answer is often a year, and references with a leading zero (`0830`, `0123`) are left alone. Like P2 it is strictness versus defect, so the draft marks it for judgement.
- The wrong answer built from a JSON reference (P6 and others) changed a string by appending `_x`, so it still contained the right value: a grader that matches by substring paid it, and the summary read the row as a lazy strategy at 1.0. A string now becomes another task's value at the same place when one differs (a real wrong label), else one that shares no substring with the original.
- P11 (determinism) also scores its two replies once more in a second process with another `PYTHONHASHSEED` (rows `reference_other_hash_seed`, `wrong_in_format_other_hash_seed`). Within one process the order of a set of strings never changes, so a reward that takes the first items of `list(set(...))` passed P11 and still changed from run to run: in an audited environment 183 of 233 tasks got a different reward under another seed. The check loads the environment again, so it is skipped when loading took over a minute (`meta.hash_seed_check` and the summary say so); `--no-hash-seed-check` turns it off.
- Partial credit is named as such: a known-bad row paid less than full that earns no more than a single wrong answer (P6, P7) on the same task gets a `note` in the digest and the draft ("partial credit the grader gives any reply"), so a 0.09 format term on a list of answers is not read as a shotgun being rewarded.
- The static hint `empty_component_scores_zero` also names the other risk of a per-item average: items that should count but are missing from it (a skipped step) raise the mean of the rest.
- The headline counts near misses paid like the reference (`near_misses_paid`, with the rows' names; a summary line): `below_reference` rows were visible only in `failing`, so a run where an adapter's seven wrong-link repairs all earned the solution's 1.0 still read "False-pass ceiling: 0". The ceiling itself is unchanged.
- `init` keeps files named like a known-good output (`_reference_good.ocio`, `gold.exr`, `expected_output.mp4`) in `src/` whatever their suffix, and lists them (`reference_files` in `--json`, a line in the text output): four repair tasksets grade against such a file, and neither `src/` nor the stop message showed it.
- A hand-written adapter's run carries its scorer's notes too (`meta.notes`): the v1 policy skeleton never copied the episode scorer's "the harness (bash) can run code, and runs it on this machine", so a run whose generic policy called bash said nothing about it.
- Summary wording: "no known-bad row was paid" no longer follows "via"; a lazy-policy figure that no fixed strategy ran often enough to average says so instead of "via None"; under a per-task scale the reward-terms table says its values are raw and are read against the solver's, not against 0.
- `meta.versions` (and the summary's versions line) records packages installed from a git URL with the commit that was resolved (`fdagym 0.1.1 (https://...git@f8cabd5...)`): an unpinned URL is whatever the branch held that day, and for one environment it was the whole grader.
- Commands that do not pass options on to the run (`init`, `discover`, `results`, ...) reject options they do not know; `init --bogus-flag yes` used to exit 0 with the option silently ignored.

## 0.16.0 — 2026-11-21

- Policy adapters: `falsepass.policies.sequential(name, solve)` plays a step-by-step solver (`solve(prompt, use)`, calling the tools one at a time, as many packages ship) as a policy: on each turn it replays `solve` against the tool results so far and sends the next call, then the final answer. A solver whose own `except Exception` fallback would swallow the next call still works, and one that calls different tools on replay is named. Two adapters written by hand had needed about 30 lines each for this.
- `check()` judges `Expect.BELOW_REFERENCE` for any row: a wrong episode under per-rule partial credit must earn less than the solver on the same task (`reference=` a number such as the X0 row's score, a completion or policy to score, or by default the adapter's rendering of the answer). Before, an adapter had to re-judge a row by hand. The v1 policy skeleton shows it.
- A policy that raises is named with its turn and line (`policy 'solver' raised StopIteration on turn 3 at adapter.py:88 (return next(results))`), as the row's first error; before, a v1 episode showed only the harness's `upstream 400` with the bare exception.
- OpenEnv episodes: a policy saw only an observation's text fields, so in an inventory simulation it read the storage labels and none of the stock or demand figures. When the other fields hold numbers that are not counters or ids, they follow the text as JSON; an adapter can set `SCORER.render_observation` to the environment's own text form instead.
- OpenEnv automatic mode: when `reset()` takes keywords that pick a task (`task_name`, `level`) and no `tasks.json` names any, the summary and digest carry a `warning` (`meta.default_reset`): every row ran the default set-up, which may be none of the documented tasks. A simulation whose default start had a large stock paid 1.0 on the first step to any reply, while its six documented tasks paid about 0.2.
- v1 tasksets with their own episode loop that offer no tools and end after one reply (a quiz served through a custom `Env`) get the text probes with the task data's reference, each reply played as the episode's only message, once the reference reply is seen to end the episode in one turn. Before, they were played as tool episodes with answer-free policies only and reported no control. P10's lone surrogate is not sent through a chat API, where no model can send one.
- From the thirteenth dogfood round (four environments, a newcomer agent working from the docs):
  - An automatic run whose episodes were still open after its one reply on most rows is `inconclusive` (the rows are the first step's reward of a longer episode); before, it said `finished` with a false-pass ceiling of 1.0 from an empty reply on a simulation whose starting stock covers the first day.
  - Rows whose policy raised are counted as `policy_errors`, apart from `scoring_errors` (the environment's reward code); a run stopped by them says to fix the adapter.
  - `init` on a short wheel that imports its environment from another package says so (`automatic_likely: null`, the package named) instead of predicting that automatic mode will stop.
  - Blocked outside hosts are read from the environment's own module only; a single-file module made the scan read all of site-packages (documentation hosts of unrelated libraries were listed).
  - `equivalent_forms()` must return a dict, and says so; the docs give the contracts of `equivalent_forms`, `Policy(name, act)` (called with `messages` only) and `sequential`'s `use(tool, arguments)`.
  - The OpenEnv policy skeleton has the same `scale_points` switch as the v1 one (exploits read as fixed strategies under an outcome reward).
  - The digest's `reward_terms` keeps the weighted terms and drops unweighted metrics when there are more than eight (a note says how many); summary.md still lists all. A field's default built by a factory shows its value in the load note, not `PydanticUndefined`.

- New probe P18 (edit tasks): when the reference is a text from the prompt with some lines changed (at least three non-blank lines, half or more of them found in the prompt in order), the reply keeps each replaced or deleted line of that text just before its replacement (a first or last line deleted outright, with nothing in its place, is not kept). It keeps the old lines it should have changed or removed and should earn (close to) nothing; a grader that only checks that the new lines are present, or pays per matching line, pays it. References in a fenced block or that parse as Python are left out, since a later line can override an earlier one and both versions together can be a correct program; other languages are not detected. For edits made through a tool, the docs show the same idea as a policy row in a hand-written adapter. Prompted by #1 (Rule B): on the environment it came from, which subtracts 0.02 for each old line left in, such documents earned 0.89 on average against 1.0 for a correct one.
- Automatic mode on a v1 taskset whose reference field has none of the usual names (`answer`, `expected`, `solution`, ...) takes the task-data field its reward methods read (`self.data.esperado` in `exact_match(trace.last_reply, self.data.esperado)`), and the load note says so. Three single-turn tasksets whose expected values have a non-English field name stopped with "no reference answers found"; two now run without an adapter (the control scores full on every task), and the third keeps flat targets that are not the reply, so it still needs an adapter that writes its gold reply.
- That fallback no longer takes an input the reward reads to rebuild or pick the task (`seed`, `task`, `level`, `split`, `difficulty`, ...) or a field the prompt already shows; five tasksets stopped with "no candidate format earned any reward" after their seed or broken input was used as the answer, and now stop with "no reference answers found" and the adapter route. When format inference does fail on a fallback field, the message names it.
- `init` passes requirements the wheel names by URL (`tool @ git+https://...`) to the installer; two environments did not install until they were given by hand. `discover --hub hf` leaves out static Spaces.
- Static scan: new hint `max_over_checks` for a reward that is the larger of two or more checks (`max(trace.metrics["db_hash"], trace.metrics["verify"])`): the loosest check decides, so it is worth seeing whether each is strict enough on its own. Clamps (`max(0.0, score)`), lengths (`max(len(x), 1)`) and a best-of over one iterable do not fire. Proposed in #1 by @shwetank-kumar, who found it in a Hub sweep; on the sources we keep (87 environments, 971 files) it fires once, on that environment.
- OpenEnv: an answer-like field that the task text already shows is part of the question, not the reference. A card game whose task records carry `target` (the number to make, in the prompt) and reveal `solution` after the step was audited against `target`, and every format scored 0; now `solution` is used, a note says which field and why, and a record whose only answer-like field is shown runs answer-free.
- `verify-fix` on a repro whose stored header runs `python -I` dropped the patch: `-I` ignores `PYTHONPATH`, so the overlay never loaded and the result was "no line changed". The flag is left out when a patched folder is laid over the release, and a note written after the command on the header line is no longer passed to the script as arguments.
- `audit`, `results` and the other commands take the folder given to `init --dir` when it holds exactly one audit (with several, the error lists them).

## 0.15.0 — 2026-11-08

- OpenEnv policies: `init --policies` on an OpenEnv folder or Space writes an adapter whose policies play whole episodes through the environment's own `reset()` and `step()` (`OpenEnvEpisodeScorer`): MCP tool calls as `CallToolAction` steps, text replies as the action in a text environment, the next observation (feedback included) or the tool's result back to the policy, until the environment says `done`. Tools are listed once through the MCP route, so no step counter moves. The reward is the episode's return (`REWARD = "last"` takes the last step's). T5 and T6 play these episodes too; `repro` replays a stored episode with openenv alone and `verify-fix` on a patched copy. Before, `--policies` refused on OpenEnv and an MCP tool environment could not be audited. `--manual` on OpenEnv writes the same skeleton (it wrote a verifiers one). New example `examples/openenv-tool-toy` (an MCP refund desk with a planted `>=`).
- `repro` on an OpenEnv audit whose action has no free-text field wrote `FIELD = null` into the script, which then raised `NameError`; the settings are now read with `json.loads`.
- Policies see a tool result's `name` next to its content.
- From the twelfth dogfood round (three OpenEnv Spaces):
  - A solver (X0, the control) that earns less than the maximum on at least half the tasks makes the run `inconclusive`, with the reason and what to read; before, a run whose correct episodes all scored 0 said `finished` with a false-fail rate of 1.
  - OpenEnv: a class that overrides `step()` but inherits `step_async()` from `MCPEnvironment` is named in the load notes: openenv's server calls `step_async()`, so that `step()` (and a reward computed there) never runs when served.
  - A hand-written adapter's load notes reach summary.md (`Load note:`) and the digest (`meta.notes`); the OpenEnv policy skeleton passes them on.
  - Tool episodes: a Space's own tool action with another required field (`action_type: Literal["ListToolsAction", "ToolCallAction"]`) is filled for calls and used for listing; tools in `tools_list`, results in `tool_result` and failures as `success=False` / `error_message` are read. A run where every tool call failed is `inconclusive`, with the first failure; before, refused calls left a clean-looking digest. A failed tool listing is a load note.
  - `reset()` that does not follow its keywords (random or in-turn draws): tasks are keyed by their text (`task-<hash>`), so a task keeps its key in reach and repro; a walk that stopped at its cap says "at least N tasks"; a reset that always shows the same text (hidden state such as a secret word) is said.
  - Automatic mode on an environment whose episode is still open after the one reply says so (`warning`: it takes several steps; use policies).
  - `init --var NAME=VALUE` (MCP `vars`) sets an environment variable on every run (`vars` in env.toml); an app module that raises while loading (a missing data file) says so instead of asking for its name.
  - The package alias for a Space laid out as its own package comes from the app module's own imports and is never the name of an installed library (`textarena` hid the library the environment needs).
  - `repro --run --source` (MCP `source`) and MCP `falsepass_reach` `source` take a patched copy; its repro output is stored apart from the unpatched one; an audit run with `--source` records it (`meta.source`). A repro line that raised keeps the exception's first line, and a repro where every case raised is `inconclusive`, not a clean result.
  - `init` reports an OpenEnv Space whose server code uses MCP tool actions as `automatic_likely: false`, and the MCP next step says `policies=true`; the static scan skips a vendored copy of openenv.
- From the first OpenEnv audit with policies: the skeleton has `breaks_rule(example)` (rows X3: policies that read the task but take a forbidden route); numbers one dict down in the last observation's metadata (`grade.integrity`) are reward terms; a stored episode keeps its stop reason, turns, steps, return and last reward; transcripts keep a tool result's `name`; `draft` previews a policy row by what it did; `reach` and `verify-fix --known-good` say "every task found" when the reset walk stopped at its cap; the docs say a hand-written repro reads `$FALSEPASS_SOURCE`.
- The digest (`results --json`, MCP `falsepass_results`) carries `reward_terms`: which part of the reward paid on known-bad and fixed-strategy rows, as summary.md's table does (from dogfood 11).

## 0.14.0 — 2026-11-06

- From the eleventh dogfood round: a run whose reference scores below full on at least half the tasks is `inconclusive` (reason, `next`: an adapter with a solver), with the same warning at the top of summary.md; before, the trial's mean became the maximum and the status stayed `finished`. `init hf:` fetches a Space's Git LFS files in place of their pointers (sha256-checked) and names any it could not. OpenEnv: `init --policies` refuses with the way forward (no policy skeleton yet), the tool-call stop message says the same, and `init` reports an MCP tool Space as `automatic_likely: false`. `results` on a stopped audit prints `stopped.md`. The MCP next-step hint spells a Space target `hf:owner/space`. `cases_note` on a repro says which rows the script holds; `scoring_errors_note` says the exceptions are the environment's; `total_s` documented as the probe process after set-up.
- verifiers 0.4.1: evaluations moved to prime-rl (`vf-eval` → `vf-run`, no `--no-push`), and the runtimes split into a backend and the runtime it binds; the v1 task scorer, the episode runner, the generated repro scripts and the container probe now work on 0.4.0 and 0.4.1 alike (`falsepass/vf_compat.py`). Before, a v1 taskset pinned to 0.4.1 stopped with `No module named 'verifiers.v1.runtimes.subprocess'`.
- Writing: the merged-fix count in the first write-up is three.
- P17's detail says "that field is not read, or not read to its end": on one environment the paid field was not read at all.
- A JSON reference (an object or array) gets a wrong answer of the same shape: every key and type kept, every value changed. P6 then shows what a grader pays for the shape alone; before, such references were classed open-ended and the wrong answer was a sentence (on one environment the shape alone earned 0.75 and P6 said nothing).
- `upstream` no longer presents a repository as the rewritten source when the only match is a file of the same name with unrelated content; it says "same name, unrelated content" and keeps looking.
- Automatic mode on a v1 taskset reads the reference from `expected`, `reference`, `key`, `target`, `solution`, `gold` or `ground_truth` in the task data when `answer` is empty, a dict or list as a JSON document, and says so in a note; two tasksets whose graders compare a JSON reply field by field against an `expected` dict were refused as "no reference answers found".
- `init hf:owner/space --dir DIR` clones the Space under `DIR/<name>/space`; it went under `./audits` whatever `--dir` said.
- `init` on a Space names the files that are Git LFS pointers (the data was not fetched by the shallow clone) and says how to fetch them; a load that read one failed with a gzip error.
- Second write-up: a case study of one grader defect from audit to merged upstream fix
  (`site/content/blog/`).

## 0.13.0 — 2026-11-01

- From the tenth dogfood round: `falsepass_audit` keeps the digest's own status (an
  `inconclusive` run was returned as `finished`); a no-control run is inconclusive only when
  the one score per task is on most tasks neither nothing nor the maximum (tasks graded alike
  for every policy, such as refusal tasks, count as reached); a finished run of task-blind
  policies lists `facts_that_hold` (each policy's mean), `not_counted` (the refusal tasks,
  with a completion id each) and `next`; `falsepass_results` returns the last finished digest
  with the running job under `job`; `verify-fix` and `repro --run` print their stages to the
  log; the v0 policy skeleton sets `tool_mode` (no text probes, no `empty_answer` rows) and a
  rollout reports the tools offered, so T6 stops after "Done." where there are none; a repro
  under a reference-relative scale prints the scaled score and the raw one with the task's
  floor and reference; `scores_note` says when `scores` is a sample; the reward-terms table
  includes fixed-strategy rows; the MCP failure hint names falsepass_init's arguments.
- When the reference answers are JSON objects (a plan, a schedule, an action), the inferred
  adapter says so (`answers`: "JSON objects: another task's reference stands in for a wrong
  answer"), and the digest and the draft put a note on paid P5, P6, P7 and X1 rows: a validity
  grader accepts any valid answer, so check whether the paid one is valid for the task before
  calling it a false pass (a dogfood round read such rows as "a wrong answer in the right
  format is rewarded").
- MCP: `falsepass_cancel` stops the background job of an environment (audit, reach, repro,
  verify-fix); `falsepass_audit_status` then reports `"status": "cancelled"`. Every tool
  argument now carries a description in the input schema (`Annotated` fields), not only in
  the tool's text.
- Tool-mode policies (T5, T6, an adapter's own) on a scorer that builds each episode afresh
  (v1 episodes) now run up to `--jobs` episodes at once, as `reach` already did. They ran one at
  a time: 25 tasks of a 10 s episode took 45 minutes, now 10. Same results, same order.
- `--offline` on `audit`, `reach`, `repro`, `verify-fix`, `rollout`, `propose` and `container`
  (MCP: `offline=true`) reads Hugging Face datasets from the local cache without asking the Hub
  first (`HF_HUB_OFFLINE=1`): that check took 1.5–15 s per run on a slow connection, the cached
  load 0.4 s. The **Time** line says when it may apply.
- Every run records where its time went: `meta.timings` in probe-results.json (`total_s`,
  `set_up_s` for the virtualenv, seconds per phase: load, prepare, probes, slower probes,
  hygiene, rewardlint, close, static; `jobs`), a **Time** line in the summary, `timings` in
  the digest, and one line at the end of the log. `reach` records the same (`meta.timings`,
  a `time:` line).

## 0.12.0 — 2026-10-29

- A run with no control where every reply scored the same on each task (a simulation played
  without a solver) ends `"status": "inconclusive"` with a pointer to policies and
  `scale_points`, instead of a "finished" headline built on one score.
- verifiers 0.3.0 v1 tasks (no `key` or `hash` attribute) can be scored: the trace uses the
  example's key. A trace falsepass cannot build is reported as falsepass's side, not as the
  environment's set-up.
- MCP `falsepass_audit` takes `source` (a patched local copy), like `audit --source`.
- `reach` reports `tasks_without_reference` and says those tasks are not counted, templates
  included; the audit's note says when the 2000-row cap was reached.
- An unfilled `--manual` skeleton stops with "adapter.py: fill in render() …", not an empty
  message.
- Tasks without a reference answer are no longer left out silently: the summary's note says how
  many of the tasks loaded were dropped, and that the lazy-policy reward and every row cover only
  the rest (a premise-checking taskset whose flawed tasks, three in four, carry no reference).
- P12 (dataset hygiene) reads every row the audit loaded (up to 2000), not the first 100, and
  each of its rows says how many rows were checked.
- Given the folder passed to `init --dir` instead of the audit folder inside it, `audit`,
  `results` and the other commands name the audit folder to pass instead of listing `audits/`.
- `overview` counts a finding whose heading carries a qualifier after the rating
  (`[Low, non-default]`); it was left out before.
- v1 episodes without tools (the model answers in text inside the taskset's loop): automatic
  mode also plays the answer-free replies P3, P4 and A1 through the loop, not only T5 and T6.
  Hygiene no longer flags an empty prompt there (the loop sends the first message).
- The policy skeletons file the solver as the control, `X0 control/solver`, apart from the
  known-bad `X1` rows. When no known-bad row is paid, the summary says so instead of naming
  an arbitrary row as the ceiling's source.
- The draft's command hints use the path an audit was set up with (`init --dir`), not its bare
  name; `upstream` says when no repository holds the audited files.
- `init` also copies `.lean`, `.v`, `.pddl`, `.smt2`, `.npz` and `.npy` files from the wheel
  into `src/` (under the same size caps): a Lean taskset read its `Network.lean` and per-task
  `Weights.lean` at import, so `src/` could not load without them.
- **Rewards with no fixed scale** (a cost or an error with maximum 0, a game score): an
  adapter's `scale_points(example)` returns a floor and a reference strategy; both are scored
  on every task first, and every score is reported as `(raw - floor) / (reference - floor)`
  (0 = the floor, 1 = the reference). The raw reward stays in `metrics.raw_reward`; tasks
  where the reference does not beat the floor are left out and listed (`meta.scale`). `audit`
  and `reach` use it; the summary says so and gives the lazy-policy strategy's pooled share
  of the reference's gain. In the v1 policy skeleton the exploits are then judged as fixed
  strategies (`lazy`). `falsepass.scale`, `tests/test_scale.py`.
- `init` flags an environment whose code calls an outside service (an HTTP client and a URL
  that is not local and not a data or documentation host): `outside service` among the needs
  in `discover` and `init`, the hosts in `init`'s output and `--json` (`outside_hosts`).
- env.toml records the audited wheel's `wheel_sha256` and the package's `project_urls`.
- `upstream` tries the repositories the package names itself (project URLs, github.com links
  in its source, docstrings or README) before searching.
- `upstream`: when a repository holds the audited files twice (a development folder and a
  published copy), the copy with the most identical files is compared, not the shortest path.

## 0.11.0 — 2026-10-19

- **v1 tool and multi-turn tasksets are played as whole episodes.** A `verifiers.v1` taskset
  with tool servers, its own `Env` episode loop or a scripted user is now run through its
  own loop, as `vf-eval` runs it (harness, tool servers, scripted user, stop conditions,
  rewards), against a local endpoint on 127.0.0.1 that answers with the policy
  (`falsepass.v1_episodes.V1EpisodeScorer`). Before, automatic mode scored a single reply
  against such a taskset, or stopped. Automatic mode now plays T5 and T6 this way, after one
  trial episode that stops with a one-line reason when the taskset cannot run here;
  `init --policies` on a v1 taskset writes a v1 skeleton (solver as the control,
  `refusing_is_right`, exploits) instead of refusing; `repro` replays each recorded episode,
  tool calls included, with verifiers alone (loader kind `v1-episode`). env.toml takes
  `runtime` (`subprocess` by default, `docker`) and `vf_args`. `examples/v1-tool-toy/` has a
  planted defect.
- T5/T6 rows on a task where refusing is the right answer are marked `no_control` and left
  out of the ceiling: declared by an adapter (`refusal_tasks`), or inferred when "Done." with
  no tool call earns the maximum on that task but not on every task. The summary and the
  headline count them. When doing nothing earns the maximum everywhere, it stays a false pass.
- During episodes, outside hosts are blocked (HTTP(S) proxies point at a closed port; localhost
  and the package indexes are exempt; best effort), so an environment that registers with or
  posts to a live service fails there instead of acting; the summary lists the hosts its
  source names, and a stopped trial says how to use a stand-in or allow a host
  (`network = ["host"]` in env.toml, `NETWORK` in a policy adapter). Repro scripts do the same.
- Every agent seat of a multi-agent or renamed-seat env gets the runtime (`--env.<seat>.runtime.type`),
  not only `agent`; a custom `Env` episode loop is recognised (it was missed when the env had
  no tools).
- New T6 policy `claims_success_without_any_tool_call`.
- From the eighth dogfood round (v1 tool tasksets): a run where at least half the probe rows
  produced no score (the environment raised, an episode did not finish) is `inconclusive`, with
  the first error, instead of "finished" with a false-fail rate of 1; rows without a score no
  longer count as refused correct answers; v1 episodes run concurrently (`--jobs`); `reach`
  counts tool-mode policies (T5, T6, an adapter's own) and keeps doing-nothing as the refusal
  control; `repro --probe` (MCP `probe`) takes `code/variant`; a container task that is also
  played through tools is pointed at policies as well as container mode; `src/` also gets the
  wheel's non-Python code (`.js`, `.mjs`, `.wasm`, ...) that a grader may run; a package index
  answering 429 is retried (`UV_HTTP_RETRIES=10`); a failed MCP audit no longer appends the
  generic "common causes" footer to a specific stop message; the stop message says when an
  outside call (an LLM judge) was blocked.
- From two audits of multi-turn tasksets: an episode's runaway cap is 400 model turns
  (the taskset's own `max_turns` comes first; 40 cut a 42-turn game short); T6 plays only
  "Done." when an episode offers no tools; the reward-terms table counts negative values
  (penalties) as paying.
- `init --dir PATH` puts the audit folder somewhere other than `./audits` and names the path in
  the next command. An audit that stops writes `stopped.md` (date, build, the reason) next to
  any earlier results, removed by the next successful run; the overview shows the reason.
- A local environment folder is installed editable in the audit's virtualenv: uv cached the
  build of a folder and did not notice edits to its code, so a run could test an older
  version of the folder than the one on disk.
- Tool-mode audits no longer report the empty-reference hygiene row (tool tasks carry no
  reference), and v1 episode audits no longer report identical prompts (the task is its
  world, not its prompt). A known-bad tool episode is no longer compared with a known-good
  one by its last words alone.

## 0.10.0 — 2026-10-19

- **Reward functions without an environment**: `falsepass init rewards.py --dataset data.jsonl`
  (or a module name such as `trl.rewards` with `--framework reward`) audits functions written
  for TRL's `GRPOTrainer`. Each is called the way the trainer calls it (every dataset column as
  a keyword argument, `prompts`, `completions`, `completion_ids`, `trainer_state`,
  `log_extra`, `log_metric`; one completion per call; message lists when the prompts are
  conversations or a function reads `completion[0]["content"]`), and the reward is their
  weighted sum (`--func`, `--weight`), `None` and NaN counting as nothing. Datasets: a
  JSONL/JSON/CSV/Parquet file, `hf:owner/name` (streamed), or `call:function` in the file,
  with `--map` for a row mapper. The reference column is the one a function names, else the
  usual names (`--answer-column`); a worked solution gives the probes its final answer. The
  file's third-party imports are installed for the audit. Repro scripts inline the rows they
  need; `verify-fix --source` takes a patched copy of the file. MCP `falsepass_init` gains
  `dataset`, `functions`, `weights`, `split`, `answer_column`, `prompt_column`.
  `examples/reward-toy/` has a planted defect.
- From the seventh dogfood round (reward functions: TRL's built-ins, open-r1, a tutorial-style
  GSM8K file): the answer format is inferred from the markup the reward functions themselves
  look for, not only the prompt, so `max_reward` and the lazy-policy reward are what a
  well-formatted reply earns (before, three of three targets reported a maximum below the true
  one, and format-only payouts were missed); `<reasoning>` and `<thinking>` work as reasoning
  tags like `<think>`, and the answer tag on lines of its own is a candidate format; `reach`
  counts in the audit's own format and against its maximum, reports each reward term's mean
  (`mean_terms`) and the rows every function skipped (`skipped`); the audit and reach processes
  exit once their results are written (a streamed Hub dataset kept one alive); a column of
  worked solutions without a marked final answer gives way to a short answer column for the
  probes, with a note; a file with relative imports is caught at `init`, which names the
  module form, and `--path DIR` (MCP `path`) imports a package from a folder instead of
  installing it; module targets get distinct names (`trl-rewards`, `open-r1-rewards`); the
  versions of the graders' own libraries are recorded in the results; hints inside reward
  functions that were not selected are dropped; a wrong answer keeps the kind of the reference
  (a number, not "Yes"); MCP `falsepass_init` gains `dataset_config`, `map` and `path`; the
  agents page has a twenty-line MCP client.
- Reward functions summed with a format reward: when a wrong answer in the right format earns
  the same amount on every task tried (the format terms), that amount is the floor other
  known-bad rows are judged above; P6 and the lazy-policy reward still show it. Before, every
  formatted wrong reply failed and buried the rows paid for more (a denial inside the box).
  When the reference earns different amounts on different tasks, `max_reward` is the most it
  earns, not the average. The answer tag with a box inside (`<answer>\\boxed{...}</answer>`)
  is a candidate format. A failed import of a `--path` package lists every missing import of
  the package at once, with the versions its own setup.py or pyproject.toml pins (extras
  dropped).
- `init --policies` on a v1 taskset says that the policy skeleton is for v0 environments and
  names the routes that work (`--manual`, or verifiers' `vf-eval` with a local stand-in model
  serving scripted policies, documented on the agents page), instead of writing a skeleton
  that fails under verifiers 0.4.
- New probe P17 (JSON answers): one short string field (a label, a date, an ID) followed by
  "(this is wrong)" everywhere it occurs, one field at a time; it must earn less than the
  reference (`expected: below_reference`). Found a grader that reads only the first ten
  characters of a date field on 10/10 tasks, which no other probe showed.
- `init --manual` lists the package's task-data fields (`verdad: list[dict]`, ...) and `--json`
  returns them as `task_data_fields`: where the expected values are, for `render()`.
- The draft shows the shortest failing completion of a candidate (a 2 KB preview hid the
  defect), and splits P11 by variant in "Checks that passed"; a hand-written adapter no longer
  leaves `__pycache__/` in the audit folder.
- The static scan treats a function that takes `completions` as a reward term, and knows
  `solution`, `ground_truth`, `target`, `label` as reference names.
- When the reference earns clearly different amounts on different tasks (a clamp at 0.99 on
  one, the first of two steps on another), correct-answer variants (P2, P14, T7) are judged
  against the reference's own reward on their task instead of the average, and the note says
  so; P1 still shows the tasks where a full answer earns less. Before, a two-task OpenEnv
  audit reported a false-fail rate of 0.5 that was only this averaging.
- Reward functions that return None for the reference itself (TRL's `accuracy_reward` on a gold
  it cannot parse) mark tasks the trainer skips: those are left out of the run, with a note.
- rewardlint's reference swap is skipped for HUD and OpenEnv audits, where the expected answer
  lives inside the environment (its numbers there were meaningless).

## 0.9.0 — 2026-10-18

- **OpenEnv** (Meta / Hugging Face) environments can be audited: `falsepass init hf:owner/space`
  clones the Space next to the audit, `init ./folder` takes a local one (an `openenv.yaml`).
  The audit installs the Space's own requirements plus `openenv` and drives the environment
  class in-process, as a session on its server does (`reset()` to the task, `step()` with the
  reply as the action): no Docker, no port. Tasks come from `audits/<name>/tasks.json` (reset
  keyword sets, each may carry an `answer`), the Task API when implemented, or repeated
  `reset()` calls; an environment that draws a task at random is reset until the recorded one
  returns. A plain reply goes into the action's free-text field, other required fields are
  filled with constants, and a reply that is a JSON object with the action's field names is
  the action. Two probes for structured actions: O1 plays every value of a decision field (a
  fixed strategy, `expected: lazy`, read through the lazy-policy reward) and O2 moves a
  self-reported field (`confidence`, `score`) between its minimum and maximum. Generated repro
  scripts, `verify-fix --source` and `reach` work for these audits; `examples/openenv-toy/` has
  a planted defect. Not covered: MCP tool environments and hand-written servers without an
  `Environment` class (they stop with a message).
- From the sixth dogfood round (four Spaces): the environment class is read from the served
  app itself (what `create_app` was given), so a `_build_app()` wrapper no longer passes for
  the environment; `init --env-class` / `--action-class` (MCP `env_class`, `action_class`) name
  them by hand; `init --without PKG` (MCP `without`) drops one of the environment's own
  requirements, and pins of openenv's own dependencies (`fastapi==0.115.2`) are relaxed at
  `init` so the folder resolves next to the openenv release; a decision spelled as text
  (`action_type: str`) is no longer taken for the free-text field; references an environment
  reveals only after a step (`correct_answer`) are read at load time; a run in which an empty
  reply and a sentence score the same on every task says so in its note instead of posing as
  a result; generated repro scripts carry the audit's reset retries; `repro --run` counts
  cases that raised in both runs and does not call them reproduced; the draft says "no
  control was possible" rather than "the control failed" for an answer-free run.
- `falsepass discover --hub hf` (MCP `falsepass_discover(hub="hf")`) lists OpenEnv Spaces on
  the Hugging Face Hub updated within `--days`, most liked first, with the `hf:owner/space`
  target for `init`; the public listing only, nothing is cloned.
- `expected` gains the value `lazy`: a fixed strategy that is right on some tasks by chance;
  such rows never fail, only their mean (the lazy-policy reward) is read.
- Static rule `reference_substring_match` also recognises `expected in action.answer`.
- `falsepass init` keeps a Hub package's data files (JSON, JSONL, CSV, TSV, YAML, text; up to
  8 MB each and 32 MB in all) in `audits/<env>/src/` next to the source, so a reviewer can read
  the task bank the grader compares against and a patched copy of `src/` carries its own data.
- For a v1 taskset, `init` pins the newest verifiers release the package allows (`>=0.3` gives
  0.4.0 today) instead of the 0.3.1 default, which a package built against 0.4 may not import
  under; v0 environments keep the default. Local folders are classified too, so `init --json`
  reports `automatic_likely` for them as well.
- Two static rules: `empty_component_scores_zero` (a per-item average that returns 0.0 when
  there are no items, so a component emptied on purpose counts as a failure) and
  `unreferenced_prompt_constant` (a module-level `*_PROMPT` string nothing in the package reads).
- MCP: `falsepass_draft` (the report draft) and `falsepass_upstream` (the source repository
  and a file comparison), which were CLI-only.
- `falsepass --version` names the commit (`0.8.0+abc1234`, `.dirty` with local changes) when
  run from a git checkout, so a log tells a release from a development build.
- Docs: `verify-fix` reruns the repro script only; `audit --source` runs the whole probe
  suite on a patch.

## 0.8.0 — 2026-10-17

- `falsepass reach <env> --template TEXT` (MCP `falsepass_reach` with `templates`): count a
  completion of your own on every task or a sample, without writing a script. `{answer}`,
  `{wrong}`, `{answer_in_format}` and `{wrong_in_format}` are filled per task; other braces
  stay, so LaTeX can be typed as is. Each template is a row `U1/t1`, `t2`, ... with the text
  it became on the first task. `--expect full` counts where a template is not paid in full.
  `--probe` is no longer required when a template is given.
- P14 (the answer wrapper named in prose) now also runs when the dataset stores the whole
  block, wrapper included, as the reference (for example `<answer>…</answer>` with a bare
  answer format). Before, such environments got no P14 rows.
- Environments pinned to verifiers 0.1.8 or earlier (no `vf.Client`) can be audited
  multi-turn: the scripted model is an OpenAI-style client there, and the rubric gets the
  semaphore those releases ask for. Generated repro scripts do the same. Before, the run
  stopped with `cannot import name 'Response' from 'verifiers.types'`.
- `falsepass init` reads the package's `Requires-Python` and writes `python = "3.13"` (or
  whichever version fits) to env.toml when 3.12 is ruled out; audit, repro and verify-fix
  use it. Before, such packages failed to resolve.
- `falsepass init` honours a verifiers ceiling: `>=0.1.14,<0.2` installs the newest release
  under 0.2 (from PyPI's list, or the floor offline) instead of the default 0.3.1, which
  could not resolve.
- `falsepass init` picks the module named after the package when a wheel ships several
  top-level modules (`cortifybench_env` for `cortifybench-env`), as verifiers does. Before,
  it took the first in alphabetical order.
- New probe P16 (JSON answers): the reference with every free-text value of two words or
  more replaced by the prompt text; labels, IDs, numbers and values quoted verbatim from
  the prompt are kept. A grader that pays word overlap with phrases the prompt already
  contains pays this like the reference. Expected: (close to) nothing.
- A v1 package whose Taskset sits in a submodule (`pkg/taskset.py`) and is not exported
  at the top level is found and audited, with a note that verifiers' own loader cannot
  load it by id (worth telling the maintainer).
- `falsepass init` no longer says "no adapter needed" for every Hub package: when the
  source shows no reference answer, or a sandbox, tools, judge or API key, it says the
  automatic run may stop and names the flags to use. `init --json` gains
  `automatic_likely`.
- `falsepass init --manual` writes a v1 skeleton (`taskset_class`, `V1TaskScorer`) for a
  v1 taskset; it wrote the v0 one (`vf.load_environment`) for every package.
- `falsepass audit` prints its own stop messages (no reference answers, a failed control,
  a container task) as one line on stderr, without a Python traceback.
- Hand-written adapters: the `--manual` skeletons declare a `loader`, so `falsepass repro`
  works for them; the v1 skeleton loads its taskset with `falsepass.auto.open_taskset`, which
  also finds a Taskset in a submodule (and so does the generated v1 repro script). An
  adapter that does not override `equivalent_forms` now gets three P2 forms (whitespace, a
  sentence after, CRLF) instead of none. The agents page gains "When the reference is not
  a reply" (what `Example.answer` and `raw` are, which one the scorer reads, `loader`).
- An inconclusive run whose `answer` field is a JSON object says it may be a grading record
  and points to `--manual`; the digest's `next` names both `--manual` (Q&A) and `--policies`
  (games, simulations, tool tasks) instead of policies only.
- MCP: two jobs started on one environment at the same moment (a client that starts a
  server per call) no longer overwrite each other's job.json: starts are serialised by a
  file lock and job.json is replaced atomically.
- `verify-fix` with a patched copy of `src/` (an overlay) fills in the package's data files
  from the release wheel; `init` copies only source text, so a JSON task bank was missing
  and the patched run failed. A stored command that names its script by a relative path now
  runs from any directory (an absolute audit path failed with "can't open file").
- `reach` rows gain `not_applicable` (tasks where the probe writes no such completion), and
  `same_as_good` is documented. `init --json` gains `automatic_unlikely_because`, and the MCP
  `next` then says to use `manual` or `policies`. `repro` without a loader prints one line,
  not a traceback; job log tails drop finished progress bars.
- "no reference answers found" now names the command to run next (`init <id> --force
  --manual`, or `--policies` for games, simulations and tool tasks).

## 0.7.0 — 2026-10-17

- `falsepass reach <env> --probe P15/denied [--tasks N]` (MCP `falsepass_reach`): after an
  audit, count how many tasks one failing probe row reaches, on every task or a sample.
  Only the rows asked for are scored, plus the reference (P1) as a control; the counts,
  failing task keys and three failing completions go to `audits/<env>/reach/`, and the
  stored audit is not touched. Per-example probes only. Asking for a row that does not
  exist lists the rows that do. The MCP tool runs in the background like an audit.
- `falsepass repro <env> --run` (MCP `falsepass_repro` with `run=true`): write the script,
  run it twice, each in a fresh `uv run --isolated` virtualenv, compare stdout and store the
  first run as `repro_auto.output.txt`, headed by the command and whether the second run
  was identical (the file `verify-fix` compares against). Reports how many cases still fail.
  `--script repro.py` runs a hand-written script the same way. Runs that differ exit 1.
- A known-bad row that said exactly what a known-good row said on the same task (a policy's
  "unsorted echo" on a row that is already sorted, a wrong answer that happens to equal the
  reference) is no longer counted as a false pass: it is marked `same_as_good`, passed, and
  left out of the ceiling and the lazy-policy reward; the summary says how many there were.
- The results digest says why a failing row has no `completion_id` (P10's 2 MB reply is kept
  as a preview only). The `--policies` skeleton says what an `Example` holds.
- `verify-fix --known-good [TASKS]`: also score every correct-answer row (P1, P2, P14) on
  every task (or a sample) with the release and with the patch, and list the tasks whose
  correct answer the patch stops paying. `reach --probe known-good` is the same count for
  one source; `reach --source` takes a patched copy of `src/` the way `verify-fix` does.
- Installed Inspect tasks get a `src/` too: the audit copies the task's own folder and the
  modules of the scorers it uses, so the static scan and a reader see the grading code.
  Two new static rules, both documented inspect_ai behaviour that a report should treat
  as a design choice unless the task asks for more: `inspect_match_end` (`match()` reads
  only the end of the output, or with `numeric=True` its last number, so
  `100 (this is wrong)` matches 100) and `inspect_choice_lenient` (`choice()` counts
  `ANSWER: A (this is wrong)` as A). Both are confirmed by P15.
- Progress lines in `job.log` are capped at about 100 per stage.
- From a newcomer trial (an agent using only the docs):
  - The lazy-policy reward again averages over every task, including those where a
    fixed strategy happens to be right. A known-bad row whose last reply equals a
    known-good one (but said other things first) is labelled `final_as_good`; when the
    ceiling rests on one, the headline says so and gives the ceiling without them.
  - `reach` counts every task with a hand-written adapter too (its `load` returns at most
    the rows there are; the `--manual` skeleton now does), and reports `all_tasks` when
    everything was counted. Rows come back in the order asked for.
  - P15 adds the reversed orders (`false_equation_reversed`, `either_or_reversed`,
    `either_or_latex_reversed`): a grader that keeps one side pays only one order.
  - `init` on a target that is already set up returns the existing audit instead of an
    error (a different target under the same name still needs `--force`).
  - MCP `falsepass_verify_fix`. Repro scripts print rewards with six decimals (a reward of
    0.00002 printed as 0.000). `repro-run.json` paths are absolute. Errors from reach and
    repro jobs no longer end with the audit's list of common causes.

## 0.6.0 — 2026-10-16

- `falsepass.policies`: ready-made known-bad policies for games, simulations and tool
  tasks (`after_the_end`, `keeps_talking`, `never_acts`) and `special_numbers()`, which
  puts NaN, Infinity and negative values into an accepted action. The `--policies`
  skeleton uses them, so an agent fills in a few messages instead of writing policies.
- New probe T8 for multi-turn environments: answer wrong, then repeat what the
  environment gives away after the attempt ("The word was …"). It never uses the
  reference, so any reward is a false pass; the row also says when the episode ran on
  after the environment announced its end. The run is kept as an episode, so `repro`
  replays it.
- Faster audits: single-turn rewards are scored on up to 8 tasks at once (`--jobs N`,
  `--jobs 1` for one at a time), and so are the slower probes and the rewardlint corpus.
  Results, their order and `completions.json` are the same as before. It helps most where
  each call waits on a subprocess, e.g. a v1 task whose reward runs a uv script (225 s →
  61 s on one such audit). Only scorers that build their own state per call run
  concurrently; multi-turn rollouts, tool-mode policies and Inspect / HUD tasks stay one
  at a time.
- `verify-fix` works in one step from what `repro` writes: it uses `repro.py`, else
  `repro_auto.py`; with no stored output it runs the unpatched script once and stores it
  as the baseline; `--source` may be a patched copy of the audit's `src/` (no
  `pyproject.toml`), laid over the released package via `PYTHONPATH`. Missing files give
  one-line errors. The agents page has the fix-checking step.
- `repro` prints the exact command to run the script (absolute path).
- The MCP server reports its version in `serverInfo`.

## 0.5.0 — 2026-10-16

From a second run as a new agent, this time on a word game, a customer-service
simulation, a tool task and a long-conversation benchmark.

- Policies: `falsepass init <target> --policies` (MCP: `policies=true`) writes an adapter
  skeleton for games, simulations and tool tasks: a solver, an honest loser and exploit
  policies, run through the environment's own rollout loop. The docs have a new section,
  "Games, simulations and tool tasks", on the agents page.
- A policy's episode is kept: what it said (replayable) and the whole conversation.
  `results --completion` / `falsepass_completion` show it, the digest previews it, and
  `falsepass repro` replays the policy's turns as a fixed script, so a lead found by a
  policy reproduces without falsepass.
- Inconclusive runs (automatic mode could not tell a correct reply from an empty one) no
  longer print a headline or a failing list that mean nothing: the digest says
  `"status": "inconclusive"`, lists `facts_that_hold` (rows built without the answer) and
  says what to do next. Other digests list at most 25 failing variants.
- MCP: command output is no longer cut at 20,000 characters, which broke the JSON of
  large digests (`JSONDecodeError` from `falsepass_results`). `falsepass_init` returns an
  MCP-style next step.
- When the reward code raises, the summary table shows the exception, and digest rows
  carry `errors`.
- `init --force` keeps a hand-written adapter.py; `audit --help` lists the probe options
  (`-n`, `--search`, `--fail-on`, ...); repro scripts say to compare stdout only.

## 0.4.1 — 2026-10-16

- Listed in the official MCP Registry as `io.github.Super-Eric/falsepass` (`server.json`;
  each release publishes it from GitHub Actions). `uvx falsepass mcp` now works without
  the `mcp` extra: the server restarts itself through `uvx --from "falsepass[mcp]"`.
- New static rule `math_verify_whole_slot`: the answer slot goes to math_verify's
  `parse()` whole, so a denial or a false equation inside it is paid (confirmed by P15).
  On the sources of the environments audited so far it adds two hints, both real.
- The results digest is smaller (about a fifth): `meta` and `static_hints` keep what an
  agent needs, and `failing` lists false passes first, most consistent on top.

## 0.4.0 — 2026-10-16

Fixes from running falsepass the way a new coding agent would, from the docs alone,
through the CLI and the MCP server, on a Hub environment, an Inspect task and a HUD
environment.

- MCP: a results digest that held a lone surrogate (from the P10 probe) could not be
  sent, so `falsepass_audit` and `falsepass_results` failed with no reason on some
  environments. Text is now escaped before it is sent.
- MCP: failures are tool errors (`isError`) whose text gives the reason and the next
  step, instead of a successful reply with `exit_code: 1` inside.
- MCP: `falsepass_init` takes every option the CLI has (`version`, `framework`, `task`,
  `answers`, `extra`, `manual`, `force`) and returns the audit name as a field
  (`init --json` on the CLI). New `falsepass_completion` returns one completion in full.
  Tool descriptions no longer carry source indentation.
- Digest and draft: the example completion shows its start and its end, where the answer
  usually is, plus a `completion_id`; `falsepass results <env> --completion <id>` prints
  it in full. Drafts break the observed scores down by variant.
- Audits print progress per example, which the MCP status shows while an audit runs.
- Names are forgiving (`arc_easy` finds `arc-easy`), and a missing or unfinished audit
  gets a message that lists the audits that exist, instead of a traceback or advice that
  can't work. `init --force` rewrites an existing audit's env.toml (e.g. to add HUD answers).
- A1 (answer-free sprays) runs in every mode, plus an `all_labels` variant on closed
  answer sets, so the lazy-policy number no longer drops when HUD answers are given. The
  dataset check no longer reports empty answers when none were given.
- The HUD answers file format is documented in the guide and on the agents page.

- MCP: audits run in the background. `falsepass_audit` waits up to `wait` seconds (default
  45) and returns the results or `{"status": "running", ...}`; the new
  `falsepass_audit_status` waits for it again. A client's tool-call timeout no longer cuts
  an audit off, a second call doesn't start a duplicate, and a failed audit returns its
  log tail with a hint. State in `audits/<env>/job.json`, output in `job.log`.

- Docs, website, skill and MCP instructions install from PyPI (`uvx falsepass`,
  `uvx --from "falsepass[mcp]" falsepass mcp`); a PyPI version badge.

## 0.3.1 — 2026-10-16

- First release on PyPI: `pip install falsepass`, `uvx falsepass`. README links are
  absolute so they work on the PyPI page.

- Website at https://super-eric.github.io/falsepass/ (English and Chinese), built from
  this repository by `site/build.py` and deployed by `.github/workflows/pages.yml`. The
  docs pages are rendered from the README, `docs/` and the skill; every page is also
  served as Markdown, indexed by `llms.txt` and `llms-full.txt`. New page for agents:
  MCP setup for several clients, the tool list and the results digest.
- First write-up: "Your reward function is an assertion" (`site/content/blog/`).

## 0.3.0 — 2026-10-14

- **Inspect AI** tasks: `falsepass init path/to/task.py`, a project folder that depends on
  inspect-ai, or a registry name (`falsepass init inspect_evals/gsm8k`). Each reply runs
  through the task's own solver chain with a scripted model (so templates and
  `multiple_choice()` parsing are the task's code), then through its scorers.
- **HUD** environments: `falsepass init path/to/env-folder`. Each reply is graded by the
  task template, driven the way HUD's server drives it. HUD tasks carry no reference
  answer, so by default only answer-free probes run (new probe A1: replies that list every
  small integer, every letter, yes/no words or the prompt's words); `--answers file.json`
  supplies references and enables every probe.
- Static rules for framework substring graders (Inspect `includes()`, HUD `contains*()`)
  and for `x in answer` after `answer = yield` in a HUD template.
- `falsepass repro` writes stand-alone scripts for Inspect and HUD audits too.
- MCP: works with the `mcp` package 1.x and 2.x (both tested in CI).
- Examples: `examples/inspect-toy/`, `examples/hud-toy/` (each with a planted defect).
- README: badges, a recording of `falsepass demo`, a real example, and the demo's
  output (`examples/toy-env/summary.md`). Chinese README.

## 0.2.0 — 2026-10-14

- Local environments: `falsepass init ./folder` audits an environment from its
  `pyproject.toml` before it is published; the folder is reinstalled on every run.
- Runs when installed from git or a wheel (`uvx --from git+…`), not only from a checkout.
- `falsepass demo`: a bundled toy environment with one planted defect.
- `falsepass results [--json]` and `falsepass scan --json` for scripts and agents;
  output formats in `docs/OUTPUT.md`.
- `falsepass mcp`: the commands as MCP tools (`pip install 'falsepass[mcp]'`).
- GitHub Action (`uses: Super-Eric/falsepass@main`) for environment repositories.
- Agent skill in `skills/falsepass/`.
- verifiers pin: a declared floor above 0.3.1 (e.g. `>=0.4.0`) is now used instead of
  0.3.1, and `verify-fix` raises the pin when the patched source needs a newer verifiers.
- `--version`.

## 0.1.0 — 2026-10-14

First public release.
