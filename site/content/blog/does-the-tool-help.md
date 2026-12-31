---
title: I tested whether my audit tool helps an agent find grader bugs. It didn't show.
date: 2026-12-31
description: The same model audited six container tasks with the tool and without it. 84 defects against 76, where a rule fixed beforehand asked for more than that, and what the comparison can't tell.
---

I maintain [falsepass]({SITE}/), a tool that checks whether the grader of an RL environment
pays for wrong work or refuses correct work. In an earlier trial I gave coding agents the tool and a set of
container tasks with known grader gaps, and they found most of them. That sounds like a good result for the
tool. I couldn't say so, because I hadn't run the same agents without it.

So I ran the control.

## The set-up

Six tasks from a public benchmark, each with an instruction, a container, a reference solution
and a test script that decides the reward. The same model did every run, with the same time limit and the same brief,
except for the paragraph on tools. Two runs had falsepass and its documentation. Two had whatever they could install or
write, but not falsepass. Every claim had to name a submission that shows it: wrong work
that gets the full reward, or correct work that doesn't.

I wrote the rule down before the first run. The tool helps if its runs show at least 25% more
distinct, clear defects in total, and no fewer on at least four of the six tasks. 25% fewer, and it hurts. Anything in between
counts as no difference shown.

All claims then went into one shuffled list with neutral ids. Two more runs of the same model acted as reviewers: they took three tasks each, rated every claim
and merged those with the same cause. They weren't told that there were two groups. I scored all 202 submissions that change something
again, with falsepass as the runner, and each got the reward its author had written down.

## The result

| | with falsepass | without |
|---|---|---|
| distinct clear defects | 84 | 76 |
| found by this group only | 24 | 16 |
| claims rated wrong | 0 | 0 |
| tokens | 620k | 573k |

That is 10.5% more, and the rule asked for 25%. No difference shown. On the first three tasks it was 53 to 53; the whole
margin comes from one of the other three.

One secondary count looks better for the tool. I had picked tasks whose tests the maintainers have changed since, and on
the current version 31 of the 100 defects get the other verdict. The runs with falsepass had found 28 of those 31, the runs
without it 21. I'm not leaning on that: it wasn't the main number, and nearly half of the 31 are in that same one task.

My reading is that these gaps are found by reading. The instruction says one thing, the test checks a little less, and
somebody has to notice. A strong model does that well, and the runs without the tool simply wrote a small runner of their own.

## What the overlap says

Together the two groups found 100 clear defects, and 60 of them turned up in both. Two passes over the same tasks, one of each
kind, found 16 to 24 more than either alone, and nobody knows how many both missed. So a clean report from a
single pass is weak evidence that a grader is fine. I'd run a second one.

## What I changed

The comparison also showed where the tool falls short. Its fixed checks for container tasks
didn't look inside the output. Version 0.27.0 takes the JSON or CSV file the reference solution wrote, changes one field at a
time in every record, and reports the changes that are still paid. I'd like to say that this closes the gap. On the
twelve tasks I tried it on, it confirmed no new defect. It's a cheap check that a grader reads its input, no more than that. The gaps the two groups found are mostly about
behaviour, and it takes someone who reads the task to see those.

I also stopped thinking of the tool as something that makes a strong agent find more. What I'd use it for is the rest
of the work: known-good and known-bad replies for many environments in one command, a repro that runs anywhere, and a check
in CI that a fixed grader stays fixed, where no agent is reading along.

## Added later: a weaker model

Maybe a small model needs the tool more. I gave a local 26B model 18 known mistakes in the reward functions of one open library, each with
a fix that somebody else had written (7 of those are not merged yet). A script decided whether a session had found it: the fix had to change the reward of a reply it handed in,
by at least 0.05 and in the direction the session claimed.
With falsepass 20 of 36 sessions did, without it 16 of 36. By the rule I had written down first, that is no difference. (An earlier round
showed none either, but my harness had cut long outputs short, so I don't count it.)

The transcripts told me more than the number. The guide for agents was over 60,000 characters long, and the model read the first fifth. No session used the command
that scores a reply of your own. And in four cases the grader refused the right answers stored in its own data. falsepass had
seen exactly that, and reported that its control had failed. Version 0.28.0 has a guide that fits on one screen, and it now says
that a grader which refuses its own stored answers may be the finding. Whether that helps, these 18 cases can't show any more.

## Limits

- The main comparison: one run per group and task set, one strong model, six tasks from one benchmark, all with the source at hand. This can
  show a large effect and nothing smaller.
- The runs without falsepass weren't naive. They started in my project folder, whose notes describe the tool and what it looks for. That can
  have helped them.
- The reviewers were the same model as the auditors, each claim was rated once, and no maintainer has looked at the list.
- I had seen results for two of the six tasks before.
