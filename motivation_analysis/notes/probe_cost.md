# Probe cost: 5-function averages

Figure: `figures/fig_probe_cost.pdf` / `.png`
Data: `results/probe_cost.json`
Scripts: `scripts/build_probe_cost.py`, `scripts/plot_probe_cost.py`

## Protocol

- 5 functions: face, matmul, sebs, resnet, encrypt.
- 2 sessions x 8 windows, `sine`, 5-s windows (16 windows/function).
- history / residual / random from `ow_residual_best500k_s1_*_sine.json`.
- dense k=4: existing three functions from `m1_k_sweep_dense4r.jsonl`
  (sessions 0/1 only) plus face/sebs from
  `m1_k_sweep_dense4r5_missing.jsonl` (2 sessions). This keeps every policy
  on the same 2-session protocol; the third dense session is unused.
- Trajectory check: `n` and `arrivals` match the residual-protocol history
  for all 80 dense windows (0 mismatches in `build_probe_cost.py`).
- Averages are equal-weight across functions: each function's 16-window mean,
  then the mean over 5 functions. Error bars are 95% bootstrap CIs over
  functions (n=5), not over windows.

## Values

| policy | mean k | mean Δcold vs history | mean probe time / 5-s window |
|---|---:|---:|---:|
| history | 0.00 | 0.00 pp | 0.00 s |
| residual | **0.10** | **+1.44 pp** [-0.16, +3.17] | **0.53 s** [0.00, 1.45] |
| random | 1.00 | +10.44 pp [+4.46, +16.73] | 5.48 s [2.80, 8.16] |
| dense | 4.00 | +14.71 pp [+12.50, +17.01] | 23.50 s [12.44, 34.56] |

- Residual probes at k=0.25 on encrypt and sebs, and 0 on matmul, resnet,
  and face; its 5-function mean is k=0.10. The figure's x axis is this mean,
  not 0.25.
- Dense cold-start share is close to random (saturating); probe time is
  roughly 4.3x random (23.5 s vs 5.5 s per window).
- Probe time is the sum of probe invocation wall time per window. It is not
  wall-clock blocking: probes may overlap with user traffic. It is still a
  resource cost and a lower bound on the time the probe consumes.

## Fit

The black line is a 2-parameter fit through the four policy averages:

- cold: `A * (1 - exp(-k/tau))`
  - `A = 14.86`, `tau = 0.84`, `R^2 = 0.9996`
- time: `c * k^alpha`
  - `c = 5.49`, `alpha = 1.05`, `R^2 = 1.0000`

The fits are summaries of four policy points, not measured continuous
curves.  `R^2` is high partly because there are only four points and two
parameters; do not interpret the curve as evidence for the shape between
`k=0.10` and `k=1` or between `k=1` and `k=4`.  The fits do not prove a
saturating cold-start mechanism; they only summarize the observed points.

Do not use a cubic spline or a high-degree polynomial: with four points they
can overshoot/oscillate, especially near k=0.

## Caption draft

Probe cost on the real platform, averaged over five functions (2 sessions x 8
windows each; 5-s windows). (a) Increase in cold-start share relative to the
calibrated history policy. (b) Probe invocation wall time per 5-s window.
Markers are policy averages; bars are 95% bootstrap CIs over functions (n=5).
The black line is a 2-parameter fit (cold: A(1-e^{-k/tau}); time: c k^alpha)
through the four policy points; R^2 is shown in each panel.  The fits
summarize four policy points and are not measured continuous curves. The
residual policy probes at k=0.25 on encrypt and sebs (mean k=0.10).
Dense k=4 uses the same 2-session protocol, with face/sebs added to the
existing three-function run. Probe time is the sum of probe invocation wall
time per window, not wall-clock blocking. Quality effects are not shown here;
see Table 7 and Fig. 7. Source: `results/probe_cost.json`.
