"""The 15 hyperparameter configurations tried for EVERY window.

The full grid is 54 combinations:   layers {2, 3}  x  width {32, 64, 128}  x  learning rate {0.001, 0.003, 0.008}
                                    x  regularization {none, dropout 0.1, weight decay 0.0001}
We try 15 of them. Three questions need an honest answer: why 15 and not 20, why these 15, and what this does NOT prove.

WHY 15 AND NOT 20 (or all 54)
  * Cost grows linearly: configs x 3 tuning seeds x 7 windows. 15 -> 315 tuning runs; 20 -> 420 (+33%); 54 -> 1,134.
  * More search is not automatically better. We choose the winner with 20 validation engines (3,524 correlated
    cutoffs). Differences between good configurations are often smaller than the noise in that score. The more
    configurations you compare, the more likely the "winner" is simply the luckiest ("winner's curse"), so the
    winning validation score looks better than it truly is. Past ~15 the extra configurations are mostly small
    variations of ones already tried, so they add noise faster than information.
  * The goal of the experiment is the window curve, not the best possible MLP. Every window gets the same
    modest budget, so differences between windows reflect window length, not who searched harder.
  * 15 (rather than 12) leaves room for 7 mixed configurations, which is what lets the search check combinations.

WHY THESE 15 AND NOT OTHER COMBINATIONS FROM THE 54
  Design rule: "one-at-a-time around a centre, plus mixed corners".
  1. Block A (configs 1-8) is a centre point (2 layers, 64 wide, lr 0.003, no regularization) plus every setting
     changed ONE at a time. This makes the results readable: comparing config 2 with config 1 isolates width,
     config 5 with config 1 isolates learning rate, and so on.
  2. Block B (configs 9-15) are mixed configurations chosen on purpose, not at random:
       - big networks (128 wide / 3 layers) are paired with a LOW learning rate and regularization, because large
         networks overfit and are unstable at high rates (configs 9, 11);
       - small networks (32 wide) are paired with HIGHER rates or none, since small networks underfit rather than
         overfit (configs 10, 14, 15);
       - one big network is paired with a HIGH learning rate and weight decay as a stress test (config 13);
       - config 12 checks a deep, mid-width network at a high learning rate with dropout.
  3. Balance: every level of every setting appears at least 4 times (layers 2/3: 9/6; width 32/64/128: 4/7/4;
     learning rate .001/.003/.008: 5/6/4; regularization none/dropout/weight decay: 7/4/4), so no level is
     untested and no level is favoured.
  4. The grid corners we skipped are mostly redundant (e.g. 32 wide + 3 layers + dropout is close to configs 10
     and 15). A hand-built design is easier to explain than a random sample and is just as informative at this size.

HONEST LIMITS
  * This is a judgment-based design, not proven optimal. A different 15 might crown a different winner. Random
    search is a standard alternative and is often as good.
  * Because all 7 windows share the identical list, any bias in the list affects all windows alike; it cannot
    manufacture a difference between windows.
  * Window size changes the input from 14 to 420 numbers, so the best configuration can differ by window. That is
    exactly why each window picks its own winner from the shared list.
  * Optimizer is Adam throughout. SGD was dropped after it stalled on 4 of 10 seeds in the earlier MLP.
"""

# id, hidden_layers, width, learning_rate, dropout, weight_decay, role
CONFIGS = [
    # ---- Block A: centre + one change at a time ----
    dict(id=1,  layers=2, width=64,  lr=0.003, dropout=0.0, wd=0.0,    role="centre"),
    dict(id=2,  layers=2, width=32,  lr=0.003, dropout=0.0, wd=0.0,    role="narrower"),
    dict(id=3,  layers=2, width=128, lr=0.003, dropout=0.0, wd=0.0,    role="wider"),
    dict(id=4,  layers=3, width=64,  lr=0.003, dropout=0.0, wd=0.0,    role="deeper"),
    dict(id=5,  layers=2, width=64,  lr=0.001, dropout=0.0, wd=0.0,    role="slower learning"),
    dict(id=6,  layers=2, width=64,  lr=0.008, dropout=0.0, wd=0.0,    role="faster learning"),
    dict(id=7,  layers=2, width=64,  lr=0.003, dropout=0.1, wd=0.0,    role="dropout"),
    dict(id=8,  layers=2, width=64,  lr=0.003, dropout=0.0, wd=0.0001, role="weight decay"),
    # ---- Block B: deliberate mixed configurations ----
    dict(id=9,  layers=3, width=128, lr=0.001, dropout=0.1, wd=0.0,    role="big + slow + dropout"),
    dict(id=10, layers=3, width=32,  lr=0.008, dropout=0.0, wd=0.0001, role="small deep + fast + decay"),
    dict(id=11, layers=2, width=128, lr=0.001, dropout=0.0, wd=0.0001, role="wide + slow + decay"),
    dict(id=12, layers=3, width=64,  lr=0.008, dropout=0.1, wd=0.0,    role="deep + fast + dropout"),
    dict(id=13, layers=3, width=128, lr=0.008, dropout=0.0, wd=0.0001, role="stress test: big + fast + decay"),
    dict(id=14, layers=2, width=32,  lr=0.001, dropout=0.1, wd=0.0,    role="small + slow + dropout"),
    dict(id=15, layers=3, width=32,  lr=0.001, dropout=0.0, wd=0.0,    role="small deep + slow"),
]
assert len(CONFIGS) == 15 and [c["id"] for c in CONFIGS] == list(range(1, 16))
