# Phase 2 Report

## Setup

- Data: 600 generated date prompts (data/dates.csv)
- Code: rule-based date parser and reward (src/), TRL's GRPOTrainer
- Hardware: Purdue Scholar, NVIDIA A30
- Final run: Qwen/Qwen2.5-0.5B-Instruct, 100 steps, learning rate 1e-6, 2 outputs per prompt
- Logs for all three runs are in logs/

## Training curve

![Training curve](figures/training_curve.png)

Convergence: most of the gain came early. The 10-step moving average rose from about 0.48 to 0.70 by step 12, then climbed slowly with dips to 0.85 at step 100. The curve never flattens out, so the run has not fully converged and more steps would likely help.

Improvement: yes. Average reward rose from 0.61 over the first 10 steps to 0.85 over the last 10. On 51 held-out dates not used in training, exact match went from 74.5% to 90.2%.

Monotonic or noisy: noisy. Each step scores only 4 prompts, so per-step reward swings between 0.25 and 1.0. The upward trend only shows in the moving average, which also dips around steps 50 and 91. The learning signal was thin: for 93% of prompts both outputs got the same reward, which gives GRPO nothing to learn from.

How we got here: with pythia-70m, reward was 0 at every step because the model never wrote a valid date. With Qwen at the generated code's learning rate of 1e-5 (ten times TRL's default), the model broke after its first update. Lowering the learning rate to TRL's default of 1e-6 gave the stable run above.

## Audit

See AUDIT.md. Unit tests: 5 passed.

## Reflection

What worked: using TRL and Hugging Face meant we didn't have to write GRPO ourselves, and their documentation let us check how the code should behave. The rule-based reward and date parser were easy to test.

What didn't: passing tests didn't mean training worked. The first two runs ended with near-zero reward for three reasons. The reward scored the model's entire output, so a correct date followed by extra text scored 0. Pythia-70m was too weak to write a valid date. The generated learning rate broke Qwen after one update. None of these showed up in unit tests, because the tests only used clean, hand-written strings.

How we checked correctness: unit tests, a review by a second AI model, and comparing the generated settings to TRL's documented defaults. When training still failed, we wrote small scripts that printed the model's actual outputs and rewards, which is how we found all three bugs. We confirmed the improvement on held-out dates instead of trusting the training curve alone.

Recommendations to a friend:
- Test the base model before training. A two-minute check would have caught the pythia problem right away.
- Test the reward with real model outputs, not just clean examples.
- Start from the library's default settings and have a reason for any change.
- Run a few training steps that print outputs and rewards before a full run.
- Watch disk space on shared clusters. Checkpoints fill it quickly.
