# AI Usage

This document records how AI tooling was used while building this project, in
the spirit of transparency the exercise asks for.

## Tools used

- **Claude (Anthropic), via the Claude Code CLI** — used as a coding assistant
  for boilerplate and as a sounding board, under my direction.

No other AI services were used. The dataset was analysed and all code was
executed locally; no data left the machine.

## What I owned vs. where AI assisted

The decisions that determine whether the system is *correct* were mine:

- The **problem framing** — recognising from the EDA that the data contains two
  distinct anomaly types (protocol faults with near-normal sensor readings vs.
  hidden sensor/metering anomalies), and that this forces a **hybrid** design.
- The **features** — the physics residuals (`power_kw − V·I/1000`,
  `energy − power·time`) and per-station robust z-scores came from reasoning
  about charging electronics, not from a model.
- The **evaluation design** — the independent vs. composite ground-truth split,
  the session-grouped train/test split, and the choice to report ML-only metrics
  to avoid circularity.

AI assisted mainly with **execution of those decisions**: turning the design
into vectorised pandas, writing repetitive boilerplate (argparse CLI, joblib
save/load, matplotlib helpers), and producing first drafts of prose that I then
edited against actual run output. I reviewed, ran, and corrected everything it
produced.

## Where AI struggled / needed correction

- **Evaluation rigour.** An early draft reported the hybrid detector's recall on
  the composite label (~1.0) as a headline result. That number is **circular** —
  the composite label is *defined* by the same rules the hybrid uses. I caught
  this and reframed evaluation around (a) the ML score's AUC and (b) **ML-only**
  subtype recall, which actually measure unsupervised separation. AI does not
  reliably notice this kind of label-leakage without being prompted.
- **Dead/confused code.** The first version of the rule-reason builder contained
  a tangled, partly unreachable masking loop. It worked by accident but was
  unreadable; I replaced it with a clean vectorised concatenation.
- **Over-claiming.** Draft prose tended to state results optimistically ("the
  model detects all anomaly types"). The data shows the opposite for protocol
  faults and temperature excursions — corrected to report those honestly.
- **Platform details.** A non-ASCII character (`≈`) in a print statement crashed
  on the Windows `cp1252` console; fixed to ASCII after seeing the traceback.

## How AI-generated code was validated

- **Everything was executed.** `eda.py`, `train.py`, and `predict.py` were all
  run end-to-end on the real 199k-row dataset; reported metrics come from actual
  output, not from AI assertion.
- **Sanity checks against domain physics.** Flagged rows were inspected by hand
  (negative power, 98 V readings, zero current with non-zero power) to confirm
  they are genuinely anomalous and the `anomaly_reason` is correct.
- **Leakage control.** Verified the train/test split is grouped by session and
  that the threshold is tuned only on training labels.
- **Independent cross-check.** The ML score was evaluated against the
  *independent* `error_code` label (not used in feature engineering), confirming
  the honest finding that sensor-based ML cannot see protocol faults.
- **Round-trip test.** Saved the model artifact, reloaded it in `predict.py`,
  and confirmed it scores a fresh CSV and emits a valid `is_anomaly` column.

## Summary

AI was a productivity tool for boilerplate and drafting; the engineering
judgement — the two-anomaly-type insight, the hybrid design, the physics
features, and the non-circular evaluation — was mine, and every AI-produced line
was reviewed, run, and corrected before it went in.
