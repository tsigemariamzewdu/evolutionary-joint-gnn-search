# CiteSeer Phase 7 Confirmation Results

## Outcome in plain language

The unchanged Phase 7 method produced a real positive predictive/resource result
under the frozen wide-retention condition, but it did not win the preregistered
primary Pareto-hypervolume comparison.

Across ten paired outer seeds, wide-retention evolution improved locked CiteSeer
test accuracy by 4.51 percentage points over matched random search, with a 95%
paired interval from +1.37 to +7.64 points. Macro-F1 improved by 4.20 points,
with an interval from +1.31 to +7.09 points. Evolution also reduced normalized
directed-message cost by 0.257, with an interval from −0.438 to −0.075, while the
edge-retention difference was essentially zero. These intervals exclude zero.

This supports the narrower statement that, for the frozen wide-retention
compromise rule on CiteSeer, evolution found final graph–architecture combinations
with better predictive performance and lower message cost than the matched random
control. It does not support a blanket claim that evolution dominated random
search: wide evolution had slightly lower mean Pareto hypervolume, and neither
constraint showed a reliable hypervolume advantage.

## Frozen protocol and audit

- Dataset: checksum-validated PyG Planetoid CiteSeer public split.
- Statistical units: ten paired outer seeds, 2001–2010.
- Search: 2 methods × 2 constraints × 10 seeds × 60 unique candidates = 2,400.
- Fidelity diagnostic: 12 candidates trained at 30 and 120 epochs = 24 fits.
- Locked evaluation: 40 frozen compromises × 3 retraining seeds = 120 records.
- Information boundary: zero test accesses during search or fidelity analysis;
  selections froze under pre-test SHA-256
  `4052320748aa6ebf21c92b762e667b074c3174d76bdf9d5dfb1512859e57c96c`.
- Execution: zero search/final failures, zero duplicate proposals, zero cache
  hits, and exactly 120 final test evaluations.
- Graph invariants: every candidate stayed within its constraint and retained
  exactly CiteSeer's 48 original isolated nodes without creating new isolates.

## Primary search outcome

Hypervolume was the preregistered primary comparison. Values below are means ±
sample standard deviations across the ten outer seeds.

| Constraint | Evolution | Random | Paired evolution − random (95% interval) | Evolution wins |
|---|---:|---:|---:|---:|
| High | 2.8975 ± 0.1163 | 2.8479 ± 0.0536 | +0.0497 [−0.0405, +0.1398] | 8/10 |
| Wide | 4.3967 ± 0.2137 | 4.4574 ± 0.1234 | −0.0607 [−0.2168, +0.0953] | 3/10 |

The high constraint has a small favorable mean but an interval crossing zero.
The wide constraint has an unfavorable mean and an interval crossing zero. The
primary result therefore does not establish better Pareto-front quality.

## Locked final outcomes

Each value is the mean ± sample standard deviation across ten outer seeds after
averaging the three final retrains within each outer seed.

| Constraint/method | Test accuracy | Macro-F1 | Retained edges | Normalized messages | Parameters |
|---|---:|---:|---:|---:|---:|
| High evolution | 0.6838 ± 0.0281 | 0.6551 ± 0.0253 | 0.8099 ± 0.0207 | 0.7723 ± 0.1910 | 279,728 ± 177,902 |
| High random | 0.6620 ± 0.0364 | 0.6308 ± 0.0331 | 0.8146 ± 0.0183 | 1.0773 ± 0.1962 | 157,031 ± 77,610 |
| Wide evolution | 0.6885 ± 0.0162 | 0.6571 ± 0.0173 | 0.7092 ± 0.0304 | 0.6927 ± 0.1661 | 284,890 ± 139,170 |
| Wide random | 0.6435 ± 0.0467 | 0.6151 ± 0.0430 | 0.7106 ± 0.0320 | 0.9493 ± 0.2307 | 179,270 ± 62,518 |

Paired evolution-minus-random effects:

| Constraint/metric | Mean difference | 95% paired interval | Positive-direction seeds |
|---|---:|---:|---:|
| High accuracy | +0.0219 | [−0.0159, +0.0596] | 6/10 |
| High macro-F1 | +0.0243 | [−0.0108, +0.0595] | 7/10 |
| High normalized messages | −0.3050 | [−0.4668, −0.1433] | 9/10 lower |
| High retained edges | −0.0047 | [−0.0160, +0.0067] | 6/10 lower |
| Wide accuracy | +0.0451 | [+0.0137, +0.0764] | 8/10 |
| Wide macro-F1 | +0.0420 | [+0.0131, +0.0709] | 9/10 |
| Wide normalized messages | −0.2566 | [−0.4385, −0.0748] | 9/10 lower |
| Wide retained edges | −0.0014 | [−0.0401, +0.0373] | 5/10 lower |

Evolution selected more parameters on average, but paired parameter-count
intervals included zero. Wide inference-latency and retention intervals also
included zero. Under high retention, measured inference latency was 59.42 ms
higher for evolution, with interval [+0.27, +118.57] ms, despite its lower message
proxy. The message-count result is therefore the supported resource-objective
gain; parameter, measured-latency, or wall-clock efficiency should not be claimed.

## Fidelity and cost

- Low/high-fidelity validation-loss rank agreement: Spearman ρ = 0.7692;
  descriptive p = 0.00345. Top-quartile overlap was 1/3, so global ranking was
  reasonably stable but top-candidate identification remained imperfect.
- Search: 134,409 actual epochs, 19,108.38 summed training seconds, and 19,730.50
  summed per-run wall seconds.
- Fidelity: 1,800 epochs and 254.24 summed training seconds.
- Final retraining: 18,789 epochs and 3,394.71 summed training seconds.
- End-to-end recorded wall time: 61,882.74 seconds (17 h 11 m). The process used
  only 38% CPU on average because it was repeatedly descheduled/interrupted; the
  6.32 hours of summed training time is the more informative compute measure.
- Peak RSS: 888,212 KiB (about 867 MiB); CPU only.
- Artifact: 165 files, approximately 457 MiB, under
  `results/resource_aware_confirmation/citeseer_resource_aware_joint_confirmation_20261206T140343Z`.

## Post-confirmation standard-GCN context

After D-016 was complete and all claims above were frozen, D-017 applied the
unchanged Phase 1 two-layer GCN to the full CiteSeer graph with ten new seeds. It
is contextual evidence, not part of the untouched confirmation.

| Method | Test accuracy | Macro-F1 | Retained edges | Normalized messages | Parameters | Inference ms |
|---|---:|---:|---:|---:|---:|---:|
| Wide evolution | 0.6885 ± 0.0162 | 0.6571 ± 0.0173 | 0.7092 | 0.6927 | 284,890 | 92.00 |
| Full-graph GCN | 0.7068 ± 0.0058 | 0.6758 ± 0.0065 | 1.0000 | 1.0000 | 59,366 | 6.68 |

Because the seed sets are independent, comparisons use Welch intervals rather
than fabricated pairing. Wide evolution minus the GCN was −0.0183 accuracy, 95%
interval [−0.0302, −0.0063], and −0.0187 Macro-F1 [−0.0315, −0.0060]. Evolution
reduced retained edges by 0.2908 [−0.3126, −0.2690] and normalized messages by
0.3073 [−0.4261, −0.1885], but used about 225,524 more parameters
[125,967, 325,080] and measured 85.32 ms slower [40.05, 130.58].

Therefore, Phase 7 beats its matched random-search control under the wide
condition but does not beat the standard full-graph GCN. Its remaining benefit is
an edge/message reduction obtained with an accuracy cost and a more complex,
slower selected neural architecture. This materially limits the publication
claim and motivates architecture-cost/latency control in later work.

## Interpretation and publication boundary

The most defensible positive claim is:

> Under the preregistered wide-retention CiteSeer protocol, topology-aware Pareto
> evolution selected compromises with higher final accuracy and Macro-F1 and
> lower directed-message cost than matched random search across ten paired outer
> seeds.

The paper must immediately qualify that claim: Pareto hypervolume did not improve,
the high-retention predictive intervals crossed zero, parameter count increased
numerically, the message proxy did not consistently translate to lower measured
latency, only one untouched confirmation dataset was used, and CiteSeer is a small
transductive citation graph rather than evidence of large-scale scalability.
The post-confirmation GCN reference also achieved higher accuracy with fewer
parameters and lower measured latency, so the claim is specifically evolution
versus matched random search—not superiority over a standard GCN.
Because accuracy and Macro-F1 were secondary trade-off outcomes, their unadjusted
intervals are strong confirmatory evidence for this frozen condition but should
not be presented as proof of universal GA superiority.

## Artifact checksums

- Resolved config: `f36123e4fbccfe15c0305bf8822f547c536d66ff7b9b5cbfb13b783b9f106634`
- Pre-test selection: `4052320748aa6ebf21c92b762e667b074c3174d76bdf9d5dfb1512859e57c96c`
- Manifest: `11c393a38d9bff8b79f3c97f5abea9e64dc270f2dac72582de8c40abbdf10a6b`
- Artifact set excluding `.run.lock`: `b69b9a43293d1b5054dcbd148fdc1a054bde10651ae7fe6c654388b377c3aa62`

The four frozen Phase 7 hashes remained exactly equal to D-016 after execution.
