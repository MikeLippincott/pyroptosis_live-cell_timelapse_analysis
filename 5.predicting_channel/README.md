# 5. predicting_channel

Predict the HCI feature space (ChromaLIVE 488, ChromaLIVE 640, NucleoLive, shape) from the SYTOX features, and the reverse.

| Notebook | What it does |
|---|---|
| `0.cross_channel_prediction` | well-level ridge regression in both directions; whole-well and leave-one-condition-out hold-out; raw and time-adjusted; scored as gain over the training time-mean baseline. Writes `results/cross_channel_*` |
| `1.plot_cross_channel_prediction` (R) | gain distribution, gain by target channel, gain by third of the run and by condition |

The primary metric `gain_over_time` is 1 - SSE(model) / SSE(training mean at the same timepoint), so a model that only learns the shared time trend scores 0.
Run `0` before `1`.
