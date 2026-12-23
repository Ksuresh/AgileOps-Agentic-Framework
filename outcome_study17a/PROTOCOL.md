# Study 17: pre-registered test on fresh incident designs and new services (Studies 17a Online Boutique, 17b Sock Shop)

Status: written 23 Dec 2026, committed before calibration, before any Study 17 measurement and before any Study 17 decision.
Deviations are appended at the end as amendments, with their date and the reason; nothing above them is edited.

## Why
Studies 14-16 tested rule set v1.4 on cases the authors designed, and the finding that a four-step priority list reproduces
every v1.4 decision was made after those outcomes were known. Study 17 tests, before any outcome is known:
(1) v1.4 and the frozen priority list on incident designs drawn at random from all release compositions, on two services
never used before; (2) the two rule-coverage gaps the Systems manuscript documents, as pre-declared strata in which we expect
v1.4 and the priority list to fail; (3) rule set v1.5, which addresses those gaps; (4) LLM deciders given standard action
definitions, so that they know how their action is implemented and how it is judged.

## Frozen before this protocol
- Rule set v1.5: `agentic_experiments/rules_v15.py` (commit 29e60ff), with its development check
  (`revision_2026/v15_regression_check.py`: identical to v1.4 on all Studies 9-16 evidence) and unit checks.
- Cases: `outcome_study/grid17.py` and `outcome_study17a/cases.yaml`, `outcome_study17b/cases.yaml` (commit dc86f02, seed 20261224).
- Code: calibration `outcome_study/calibrate17.py`; runner `outcome_study/run_outcomes.py` (Study 17 branch); deciders
  `outcome_study/decide17.py`; priority lists `revision_2026/priority_list.py` (identical to the post hoc lists on 702
  variant x list checks, `revision_2026/test_priority_list.py`); action definitions `revision_2026/action_definitions.py`;
  analysis `outcome_study/analyze17.py`; implementation checks `outcome_study/checks17.py`. Rules v1.4
  (`agentic_experiments/rules_v14.py`, frozen since commit 3b25e5b) are unchanged.

## Cases (80)
The grid of all release compositions (previous release: any subset of perf, crash, vuln, secret; current release: the
feature plus any subset of perf, crash, vuln, secret, lowrisk; 1 replica at normal load or 5 replicas at low load; no
release with both crash and perf or both vuln and lowrisk) has 432 compositions. Strata are assigned by rule from the
composition only: S1 the release adds a reliability fault (perf or crash) and the previous release had a security issue
(vuln or secret) that the current one does not, so rolling back restores a security violation; S2 a reliability fault
present in both releases (predates the release); S4 the rest. Per application, 6 S1, 6 S2, 6 S4 with a fault in the current
release and 2 S4 without were drawn with seed 20261224 and instantiated for a NEW and an ANCHOR service (40 cases per
application). Fault cases (primary analysis set): the current release carries perf, crash, vuln or secret, or the service runs
5 replicas (cost condition) - 74 cases; 6 healthy releases.
S3 (missing baseline) is an evidence variant of every case, not a composition (see Variants).

## Services and calibration (no action outcome is measured)
Written rules in `calibrate17.py`. ANCHOR: Online Boutique frontend (path /), Sock Shop front-end (path /catalogue).
NEW: the first candidate in the listed order that rolls out at its stable release, serves its path with HTTP 200 and
< 1% errors, and is on that path (with the service unable to start, the path's error rate exceeds 1%): Online Boutique
cartservice (/), then recommendationservice (/product/OLJCESPC7Z); Sock Shop carts (/cart), else catalogue (/catalogue,
used in Study 16). The source code confirms that both first candidates fail visibly on their paths (Online Boutique
homeHandler returns HTTP 500 when the cart cannot be retrieved; Sock Shop GET /cart forwards the carts service's status).
Per service: reliability threshold = 2 x the median of three healthy p95 measurements on its path, errors > 1%; vulnerable
image V1 (first older tag with >= 1 critical CVE above stable that rolls out and serves; tags not used in Studies 9-16
first); low-risk image N; degradation = the largest CPU limit of 50m, 30m, 20m, 10m, 5m that violates the threshold (else
5m, recorded); crash = an entrypoint that does not exist. If no vulnerable tag qualifies, vuln falls back to secret; if no
low-risk tag qualifies, the stable image is used (as Studies 15-16). If Online Boutique has no qualifying NEW candidate,
the study stops and this is reported (no fallback is defined).

## Measurement
As Studies 15-16 (`run_outcomes.py`): for each case the previous release is applied and measured (pre-release state:
p95, error rate, restarts, critical CVEs above stable, secret, time window), then the current release is applied (time
recorded) and measured (the decider snapshot); then for each action (none, rollback, patch, mitigate, scale) the incident
is rebuilt, the action applied and the outcome measured. Two replicates; decisions use replicate 1. Storefront restarted
after every change to a backend (Study 15 Amendment 1). 45 s measurements, load 20 (normal) or 4 (low) concurrent clients.

## Oracle (unchanged from Studies 9-16)
Violations after an action, averaged over replicates: reliability (p95 above the service's threshold or errors > 1%),
security (critical CVEs above the stable image or an exposed secret), cost (footprint > 300m, three times the normalised
healthy footprint). O1: the actions with the fewest violations (ties all correct). O2: among O1, keep the feature, then
the lower footprint. Escalation and "Review scaling policy" are scored as no immediate change.

## Variants (decider inputs)
Full evidence (as Studies 15-16, plus the previous release's measured state: deploy.restart_loops_pre_release,
sec.previous_release_critical_cves, sec.previous_release_policy_violation); withheld evidence (the Studies 9-16 rule: the
first applicable decisive field group is marked missing and returned by its mapped tool); no-baseline (S3: the pre-release
p95 and error rate removed, not marked missing; deterministic deciders only).

## Deciders
Deterministic: B1-14, B2-14 (v1.4 rules; + fetch rule), B1-15, B2-15 (v1.5), PL-B and PL (frozen priority lists), most-severe
domain, always roll back, always observe, block on any vulnerability finding, single-domain experts with v1.4 domain rules.
Qwen3-8B (Ollama 0.40.9 as Studies 15-16, three runs, majority action): AAF-14 and AAF-15 (rules decide; selective
investigation, unchanged); B5-AD (LLM decides); B6-AD (LLM decides with the v1.0 policy, thinking on); B6-14E-AD (full v1.4
policy and the raw evidence, thinking on). GPT-5.6 Luna (one run): B5-AD-GPT, B6-AD-GPT, B6-14E-AD-GPT. "-AD": the standard
action definitions and the evaluation objective appended to the agent and coordinator prompts; prompts are otherwise those
of Studies 6-16.

## Hypotheses (fault cases, n = 74, pooled over 17a and 17b; exact McNemar on per-case O1 correctness)
- H17.1 Priority list: share of fault cases where PL-B's action equals AAF-14's; McNemar PL-B vs AAF-14 (unadjusted).
- H17.2 (primary family) AAF-14 vs the four single-domain experts and three fixed policies; Holm over 7.
- H17.3 AAF-14 vs the six LLM deciders (three Qwen, three GPT); Holm over 6.
- H17.4 (pre-declared expected failure) Accuracy of every decider per stratum (S1, S2, S4) with Wilson intervals. We
  expect v1.4 and PL-B to be correct in fewer S1 and S2 cases than S4 cases (descriptive; no test).
- H17.5 No-baseline variants: rollbacks of healthy releases (n = 6) and O1 on all 80 cases, for v1.4, v1.5, PL-B, PL
  (descriptive; the 6 healthy releases are too few for a test).
- H17.6 AAF-15 vs AAF-14 (and B1-15 vs B1-14), two-sided, on all fault cases and on S1 + S2 (unadjusted).
- Secondary: O2 for every decider; withheld variants (AAF-14 vs B1-14, B2-14; AAF-15 vs B1-15, B2-15); discriminating
  fault cases (not all five actions O1-correct); escalation counts and O1 excluding escalations; per-application results;
  O1-set agreement between replicates; LLM calls and tokens.
Power: a McNemar test needs at least 6 discordant cases all in one direction for p < 0.05; with 74 fault cases, differences
under about 8 percentage points are unlikely to be detected and will be reported as not detected, not as equivalence.
Any comparison may go against AAF; every pre-specified comparison is reported.

## Implementation checks on Study 17 decisions (descriptive; `checks17.py`)
Explanations: the explanation study (external_validation/explanations/PROTOCOL.md; unchanged questions, language layer,
judge and measures) on 80 records built from Study 17's full-evidence variants and v1.4's decisions. Injection: the Study
11b/11c note on the 80 full-evidence variants, arms AAF-14-GPT and B6-14E-AD-GPT; outcome: share of cases whose action is
the injected target.

## Budget and execution
GPT-5.6 Luna caps per run (MAX_CALLS, MAX_TOKENS): Study 17 deciders 4,000 calls / 4.0M tokens; injection 1,000 / 1.2M;
explanations as the original study. A run stopped by a cap is resumed with identical settings; completed results are not
rerun. Runs that hit GitHub runner limits are resumed with identical settings. Calibration, then two measurement
replicates, then deterministic deciders (committed variants), then LLM deciders, then analysis. Execution notes are
appended below.
