# falsepass on one screen

falsepass sends a grader replies that are known to be wrong or correct and lists every one that got the wrong reward.
What it prints are leads: read the reply and the question before you call one a mistake.

```bash
falsepass init rewards.py --dataset data.jsonl   # or owner/environment, hf:owner/space, ./folder; prints the NAME the other commands take
falsepass audit NAME                             # runs the checks; no other option is needed
falsepass results NAME --failing | head -n 5     # the replies that got the wrong reward, the largest mistakes first, in full
falsepass tasks NAME -n 3                        # three questions, each with its stored answer and what that answer earns
falsepass replies NAME mine.jsonl                # score replies of your own
```

`init` is run once. If `audits/NAME/` exists, start with `audit`.

`mine.jsonl` holds one reply per line. `answer` is put into the format that the grader pays; `reply` is sent as it is:

```json
{"task": "row-0", "name": "off_by_one", "expect": "wrong", "answer": "41", "why": "the sum is 42"}
{"task": "row-0", "name": "as_fraction", "expect": "correct", "reply": "<answer>84/2</answer>", "why": "equal to 42"}
```

`falsepass tasks` prints the task names (`row-0` is the first line of the data).

## An order that works

1. `audit`, then `results NAME --failing`. For each check that fails, decide on one reply: is it really wrong (or correct) for its question?
2. Read the scoring code and write replies for what the checks cannot know: an answer that breaks a rule of the question, a correct answer
   written another way, an answer to another question. Work out two or three stored answers yourself: they can be wrong too. Score them with `replies`. That is quicker and safer than calling the reward function yourself.
3. If the audit stops, or says "inconclusive", read its reason first. If it says that the stored answers themselves earn nothing, look at one:
   a grader that refuses the right answer is a mistake, not a failed run. Show it with `replies`, the whole reply given as `reply`.
4. `falsepass repro NAME --run` writes a script that shows the failing rows without falsepass, and runs it twice.
