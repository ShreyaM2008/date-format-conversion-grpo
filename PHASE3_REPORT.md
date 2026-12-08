# Phase 3 Report

Model: Qwen/Qwen2.5-0.5B-Instruct, fine-tuned with GRPO for 100 steps (learning rate 1e-6, 2 outputs per prompt).
All results come from scripts/evaluate.py, which scores the first line of each output. Raw outputs are in logs/.

## 1. Reward function and results

The reward (src/rewards.py) scores the first line of the model's output against the correct answer:

- 1.0 for an exact match (YYYY-MM-DD, or INVALID for an impossible date)
- 0.2 for each correct part (year, month, day) if the output is a real date in YYYY-MM-DD form but not exactly right. For example, right month and day with the wrong year scores 0.4.
- 0 for anything else: wrong format, an impossible date like 2026-02-30, extra text on the same line, or any answer other than INVALID when the answer is INVALID

Partial credit lets GRPO tell a close answer from a badly wrong one.

Results on 51 held-out dates not used in training:

| | Base | Fine-tuned |
|---|---|---|
| Average reward | 0.79 | 0.94 |
| Exact match | 74.5% (38/51) | 90.2% (46/51) |

During training, average reward rose from 0.61 (first 10 steps) to 0.85 (last 10 steps).

## 2. Base vs. fine-tuned

| Input | Expected | Base | Fine-tuned | Change |
|---|---|---|---|---|
| 2/27/92 | 1992-02-27 | 02/27/92 (0) | 1992-02-27 (1.0) | Improved: converts instead of repeating the input |
| 08/01/80 | 1980-08-01 | 08/01/80 (0) | 1980-08-01 (1.0) | Improved: same fix |
| 03-11-1959 | 1959-03-11 | 1959-11-03 (0.2) | 1959-03-11 (1.0) | Improved: month/day order fixed |
| 05/02/35 | 2035-05-02 | 1935-05-02 (0.4) | 2035-05-02 (1.0) | Improved: correct century |
| 1/26/52 | 1952-01-26 | 08/27/1952 (0) | 2052-01-26 (0.4) | Partly improved: month and day right, century wrong |
| 02/10/34 | 2034-02-10 | 1934-02-10 (0.4) | 1934-02-10 (0.4) | No change: same century error |
| January 24, 1983 | 1983-01-24 | 1983-01-24 (1.0) | 1983-01-24 (1.0) | No change: already correct |

What changed:
- Format: the base model gave a non-ISO answer on 6 of 51 dates, mostly repeating the input. The fine-tuned model always gave a proper date (51/51).
- Numeric dates: exact match on two-digit years went from 45% to 75%, and on four-digit numeric dates from 75% to 100%. Written dates were already 100% for both.
- Regressions: none. Every date the base model got right, the fine-tuned model also got right, and no score went down.
- Remaining errors: all 5 are the two-digit-year cutoff near the boundary (34 -> 1934, 48 -> 1948, 52 -> 2052), even though the instructions state the rule. The base model made the same mistake on 2 of these.
- Impossible dates: we tested 20 new impossible dates (data/invalid_test.csv). Both models scored 0/20, so fine-tuning did not teach the model to answer INVALID. The fine-tuned model either writes the impossible date in ISO form (14 of 20, e.g. 10/32/23 -> 2023-10-32) or changes it to a nearby real date (6 of 20, e.g. 11/31/00 -> 2000-11-30). The second case is worse, because the output looks valid.

The held-out dates were never seen in training, so the improvement is generalization, not memorization, but only for valid dates.

## 3. Plots

![Training curve](figures/training_curve.png)

Average reward per training step, with a 10-step moving average.

![Comparison](figures/comparison.png)

Average reward and exact match, overall and by input type.

![Reward distribution](figures/reward_distribution.png)

Number of held-out dates at each reward value. The base model had 8 dates scored 0 or 0.2. The fine-tuned model had none.

## 4. Reward hacking

We found no loophole. We checked in three ways:

1. We read all 51 fine-tuned outputs. Each is a single valid date. Every 1.0 is correct, and every 0.4 has the right month and day with the wrong century, so the scores match what a person would give.
2. We tested likely exploits in test_reward_cannot_be_gamed (tests/test_rules.py), which passes. Extra text on the same line, "Invalid" instead of INVALID, impossible dates, repeating the input, and empty output all score 0. Always answering INVALID scores 0 on valid dates. Since only 15% of training prompts are impossible dates, that would cap training reward near 0.15, far below the 0.85 the model reached.
3. Training reward and held-out accuracy rose together. A hacked reward would raise training scores without improving accuracy on new dates.

Two weaknesses, neither of them reward hacking:
- The model never learned to stop. The reward ignores everything after the first line, so every training output ran to the 24-token limit. The instruction "Output only YYYY-MM-DD" is never enforced.
- The reward gave no signal for INVALID. The base model sometimes wrote near-misses like "Invalid", but those scored 0, the same as a wrong date. Since the model rarely wrote exactly INVALID, both outputs for an impossible date almost always scored 0, so GRPO had nothing to learn from. Partial credit for near-misses or more outputs per prompt would likely help.

## 5. Distribution shift (bonus)

We tested 24 prompts in formats not used in training (data/shift_test.csv). Exact match went from 45.8% (base, average reward 0.52) to 62.5% (fine-tuned, 0.67). Counting only the 19 valid dates, it went from 58% to 79%, which is below the fine-tuned model's 90% on normal held-out dates. So performance drops on new formats but still improves over the base model. No prompt scored lower after fine-tuning.

- Both models handled: weekday names, ordinals (March 3rd), unusual capitalization, "Sept.", year-first dates, dates already in ISO form, a date inside a sentence, and the year 1820.
- Fine-tuning fixed: 1/1/00 -> 2000-01-01, 12/31/49 -> 2049-12-31, 2/29/00 -> 2000-02-29, and "Please convert: 10/12/88 (thanks!)" -> 1988-10-12 (the base model answered "Invalid"). These all use the two-digit-year conversion it was trained on.
- Both models failed: dot-separated dates (03.04.2026 read day-first, and 7.4.76 -> 1976-07-4), a year past 2099 (January 1, 2101 -> 2001-01-01), and all impossible dates.
- The fine-tuned model leans toward 20xx near the cutoff: 1/1/50 -> 2050-01-01 (should be 1950), and 2/29/2100 was changed to 2000-02-29.

Fine-tuning improved the skill it was trained on (two-digit years) and that carried over to new phrasings, but it did not help with unfamiliar separators, unusual years, or impossible dates.
