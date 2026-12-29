# Study 19: registration proposal (final draft for approval; NOT approved, NOT executed)

- **Revision 2:** 29 Dec 2026. Incorporates the author's decisions of 09:05 IST (items 3–12).
- **Revision 1** (08:59 IST): the feasibility draft, superseded.
- **Nothing is executed** until this registration is reviewed and explicitly approved. The probe also needs separate approval (`aaf-study19-probe-plan.md`).

## 1. Basis and nature

Rule 6b of the Study 17 protocol requires "a third application … run **under this same protocol** (Study 19, registered separately before it is run) before any manuscript is written". The author accepted the independent interpretation that it is triggered (29 Dec, 08:59 IST).

Study 19 is therefore a **replication of Study 17 on a third application**. The Study 17 protocol, with Amendments 1–24, applies by reference unless this registration states otherwise. Each stated difference is listed in §9 with its reason.

## 2. Application

- **Application:** the **OpenTelemetry Demo** (Astronomy Shop), from its official Helm chart. The version is pinned at the probe and recorded.
- **Fallback, predefined:** **TrainTicket**, with a pre-specified warm-up cap of 300 s. This is an application-specific adaptation, needed because of its slow-starting JVM services. It is fixed now, not after any result.
- **Selection basis:** the five criteria the author set on 24 Dec (four domains, five actions, release history with CVE variation, reproducible faults and telemetry, fit on our runners). No comparative action outcome or decider result has influenced the selection, and none will.
- **Disclosure, for the paper:** the OpenTelemetry Demo was originally derived from Google's Online Boutique, the Study 17a application. Study 19 therefore tests a third deployment with **partly shared heritage**, not a fully independent ecosystem. Generalisation claims are limited accordingly.

## 3. Services (frozen procedure; final freeze before calibration)

- **ANCHOR = the storefront `frontend`**, path `/`, reached through the demo's `frontend-proxy` (Envoy). This is a documented application-specific adaptation. Unlike Study 17, the ANCHOR service has not been used before, because no service of this application has.
- **NEW = the first eligible backend in this frozen order:**
  1. `cart` (path `/cart`);
  2. `product-catalog` (path `/product/{first catalogue id}`);
  3. `currency` (path `/`).
- **Eligibility, Study 17's written rule unchanged:**
  - the stable release rolls out;
  - the path serves HTTP 200 with < 1% errors;
  - with the crash modifier, the path's error rate is > 1% (the service is on the path).
- If no candidate qualifies, the fallback application is used. No service outside the list is ever substituted.
- The exact procedure is committed and archived before calibration. Its result comes from calibration, as in Study 17.

## 4. Methodology (identical to Study 17 unless listed in §9)

**Cases.**
- The same 432-composition grid and stratum rules.
- Per application, the same design counts as Study 17 after Amendments 5 and 7: first draw 6 S1 / 6 S2 / 6 S4-fault / 2 S4-no-fault; enlargement 6 / 6 / 6; S1P 4. That is 42 designs and 84 executions.
- **New seeds: 20261229 (first draw), 20261230 (enlargement), 20261231 (S1P).** Recorded in the registration before drawing.

**Calibration.** Study 17's written rules:
- threshold = 2 × the median of three healthy p95 measurements;
- V1 and N tags with the registered fallbacks;
- perf = the largest violating CPU limit of 50m, 30m, 20m, 10m, 5m;
- crash = a non-existent entrypoint.

Calibration is accepted before measurement.

**Measurement.**
- Two replicates.
- 45 s measurements at 20 clients (normal load) or 4 (low load).
- Warm-up until 5 consecutive HTTP 200, with the 120 s cap; 300 s only if the TrainTicket fallback applies.
- Storefront restart after backend changes.
- All Study 17 logging: image digests, pod state, runner metadata.

**Deciders.** Every Study 17 decider, frozen and unchanged:
- deterministic arms: B1/B2 with rule sets 14 and 15, PL-B, PL, the four experts, Dominant, AlwaysRollback, AlwaysNone, BlockAnyCVE, Canary, SecGate, Pipeline, the ablations, LODO, WSM and WSM-bonus;
- **Qwen3-8B** (three runs, Ollama 0.40.9): AAF-14, AAF-15, B5-AD, B5-ADR, B6-AD, B6-14E-AD;
- **GPT-5.6 Luna** (one run): B5-AD-GPT, B6-AD-GPT, B6-14E-AD-GPT, B5-ADR-GPT. Approved in principle; budget approved separately at the checkpoint.

**Primary decider:** **AAF-14 (v1.4) stays primary; AAF-15 (v1.5) stays secondary.** No v1.6 and no rule changes. The Amendment 3 item 2 option is not used.

**Analysis.**
- The frozen `analyze17.py` on the Study 19 folder alone: the primary Study 19 analysis, with the same families, design-level sign tests, Holm corrections, bootstraps, sensitivity analyses, grid weighting and O3 orderings.
- Pooled with 17a and 17b as a registered secondary analysis.
- An independent scorer before results are reported.

**Implementation checks.** The injection challenge and the explanation check on Study 19's full-evidence variants. Approved in principle; budgets approved separately at their checkpoints.

**Execution operations.**
- The graceful-stop workflows and validators used for Study 17.
- Pre-run gates.
- The trigger guard.
- The Study 17 stopping criterion for repeatedly failing decisions: at most two retry rounds, failures preserved, the failures-as-escalation sensitivity.
- Explicit GPT caps enforced cumulatively across resumes.

## 5. Validity criteria (fixed now)

- **Rule 6a thresholds, unchanged:** ≥ 80% of cases with identical O1 sets in both replicates; ≤ 10% of cases with infrastructure failures.
- **Infrastructure-failure definition:**
  - **Operative:** the **Amendment 20 fault-attribution definition** (criteria a–d, applied per state, with the d1/d2 control level reported).
  - **Also reported, in full:** the original Amendment 2 item 4 definition.
- **If Study 19 fails 6a under the operative definition,** it is reported as **inconclusive**. No manuscript claim rests on it, and the requirement of rule 6b is reported as unmet. It is not waived, and no further application is triggered (§7).
- **Application-specific operational adaptations are listed in §9.** Each one is documented, so none is introduced after data exist.

## 6. Direction and cross-application consistency (fixed now)

- **Direction metric (the registered one):** for each comparison in each application, the sign of (designs where AAF is better − designs where the comparator is better), from the design-level sign test.
- **Zero vs non-zero counts as differing directions.**
- **Directional consistency:** a comparison may be described as **directionally consistent** only when this metric has the same sign in **all three** applications (Online Boutique, Sock Shop, Study 19). A comparator that was not run in an application cannot be called consistent.
- **Mixed findings are reported as mixed,** with each application's direction, effect size and interval. They are never suppressed or averaged away. Pooled results never replace per-application directions.
- **Applies to:** every registered primary comparison (H17.1–H17.3, H17.6, H17.7) and, as supporting results, every other registered family.

## 7. What follows from Study 19

- **No further application study is triggered automatically.** In the Study 17 protocol, rule 6b would otherwise trigger another application if directions disagreed. For Study 19 this is replaced by the reporting rule in §6.
- **Reported transparently whatever happens:** disagreement between applications, infeasibility (both candidates fail the probe) and unmet validity.
- **Kill switch 6c and reporting rule 6d,** as in Study 17.

## 8. Pre-specified replication of the boundary-condition analysis

- The Study 17 boundary-condition analysis was **exploratory and post-unblinding** (`revision_2026/study17_results/exploratory/`; definitions SHA256 7c1f7222…).
- For Study 19 it is **registered in advance** with **exactly the same definitions and code**: the frozen `DEFINITIONS.md` and `boundary17.py`, pointed at the Study 19 folder.
- **Registered replication outcomes (descriptive; no p-values):**
  - group sizes;
  - O1 by group (SEC-involved, NON-SEC, CONFLICT, RB-SEC-CONFLICT);
  - worst-group accuracy;
  - unresolved violations by domain;
  - feature preservation;
  - mix-sensitivity crossovers;
  - per-application tables, with the Study 17 values alongside.
- **Labelling in the paper:**
  - Study 17 boundary findings: "exploratory (post-unblinding)";
  - Study 19 boundary results: "registered replication of an exploratory analysis".

  Agreement in Study 19 does not turn the Study 17 findings into confirmatory ones, and disagreement is reported as such.

## 9. Differences from the Study 17 protocol (complete list)

| # | Difference | Reason |
|---|---|---|
| 1 | Application = the OpenTelemetry Demo (fallback TrainTicket) | Rule 6b requires a third application |
| 2 | ANCHOR has not been used before; it is reached through `frontend-proxy` | No earlier service of this application exists; Envoy fronts the storefront |
| 3 | The demo's built-in load generator is disabled; optional components may be disabled (listed at the probe; never on the measured path) | One load source; runner capacity |
| 4 | Warm-up cap 300 s, **only** if the TrainTicket fallback applies | Slow-starting JVM services (the carts precedent) |
| 5 | New seeds 20261229 / 20261230 / 20261231 | New sample |
| 6 | Amendment 20 definition operative for 6a; original reported | Fixed in advance (Study 17 lesson) |
| 7 | Zero vs non-zero counts as differing; directional consistency only if all three applications agree | Fixed in advance (Study 17 lesson) |
| 8 | No automatic further application after Study 19 | Author decision; avoids an open-ended chain |
| 9 | Boundary-condition analysis registered as a replication | Author decision |
| 10 | Execution operations: graceful-stop workflows, stopping criterion, cumulative GPT caps | Operational lessons from Study 17; experimental content unchanged |
| 11 | **Adaptation A1** (approved 29 Dec 2026, 10:20 IST): where the application's chart sets a container memory limit but no memory request, the testbed uses the limit as the request (Kubernetes' own defaulting rule), instead of the frozen testbed's 64Mi fallback. Applied through a Study 19 wrapper; frozen `testbed.py` unchanged | Application-specific infrastructure adaptation. The OpenTelemetry Demo sets memory limits below 64Mi (e.g. 20Mi, 32Mi), so the fallback made Deployments invalid (probe run 52445744612). No change to AAF's decision logic, hypotheses, comparators, oracles or scoring |

Anything else that turns out to need adapting before data exist is added as a dated amendment, with its reason, **before** calibration or measurement.

## 10. Computational requirements, cost and schedule

| Stage | Estimate |
|---|---|
| Probe | 1–2 h, 1 job (fallback probe 2–3 h) |
| Calibration | about 2 h |
| Measurement (2 replicates × 28 shards) | about 20–24 h wall-clock |
| Deterministic deciders | minutes |
| Qwen deciders (2,952 decisions) | about 2–3 days |
| GPT deciders | ≈ 4.3M tokens, ≈ $1.7 expected (cap set at the checkpoint) |
| GPT checks | ≈ $1–2 expected (caps set at the checkpoint) |
| Analysis and independent check | about 1 h |

- **Money:** about $3–4 of GPT in total. Runner minutes are free for a public repository.
- **Concurrency:** Study 19 measurement is started after Study 18's Qwen run, so the two don't compete for the 40-job limit.
- **Earliest completion,** with approval on 30 Dec and no problems: about 8 Jan 2027. **Realistic: 10–15 Jan 2027.** If both candidates fail, infeasibility is known by about 2 Jan.

**DBA defence (9 Jan 2027).**
- The schedule is preserved.
- Study 19 is described at the defence only as **registered and in progress**, or as whatever its actual state is on that day. It is never described as completed before it finishes.
- Rule 6b governs the manuscript, not the defence.

## 11. Order of work after approval

1. Probe criteria approved; probe script and workflow written, reviewed and run (gated).
2. Probe result reviewed; NEW service and component profile recorded.
3. Registration frozen and committed, case file drawn with the new seeds, everything archived on Zenodo **before calibration**.
4. Calibration accepted.
5. Measurement replicates 1 and 2.
6. Deterministic deciders, then Qwen, then GPT (after budget approval).
7. Blind completeness report.
8. The author's unblinding authorisation, then the frozen analysis, the independent scorer, the boundary replication and the cross-application consistency report.

## 12. Decisions requested

1. Approve this registration proposal (revision 2).
2. Approve the probe criteria and authorise writing and running the probe (`aaf-study19-probe-plan.md`).
3. Confirm the new seeds and the NEW-service order and paths.

---

## Amendment S19-A2 (29 Dec 2026, 11:56 IST; author-approved; pre-calibration and outcome-blind)

**Change.** For the OpenTelemetry Demo, the NEW-service eligibility and measurement path is the storefront API route that the browser calls for that service, instead of the storefront page:

| Candidate (order unchanged) | Registered page path (rev 2) | Amended path |
|---|---|---|
| 1. cart | `/cart` | `/api/cart?sessionId=00000000-0000-0000-0000-000000000000&currencyCode=USD` |
| 2. product-catalog (deterministic product: lexicographically smallest id) | `/product/<id>` | `/api/products/<id>?currencyCode=USD` |
| 3. currency | `/` | `/api/currency` |

**Unchanged:**
- the anchor (`frontend`, `/`);
- the selection order and the deterministic product rule;
- the eligibility thresholds (stable error ≤ 1%; crash-variant error > 1%);
- hypotheses, rule sets, comparators, oracles, case-grid method and statistical analysis;
- adaptation A1.

**Justification (architectural, recorded before any outcome data).**
- The OpenTelemetry storefront is a Next.js application. Its pages are served without calling the backend services, which the browser reaches afterwards through `/api/*` routes.
- In probe run 52451787500, a crashed backend left all three registered pages healthy (≤ 0.03% error), so no candidate could qualify on any service.
- On the API routes, the same crash gave 100% errors, and in the stable state the routes were healthy (≤ 0.2%).
- No decider, comparator or outcome value was observed.

**Comparability with Study 17 (disclosed).**
1. *Same instrument and fields.* The same frozen testbed measures HTTP error rate and p95 latency under the same fixed load for requests that pass through the storefront server to the NEW service. The CPU, restart, image, CVE, config and feature fields are path-independent.
2. *Precedent within Study 17.* Sock Shop (17b) already measured both its anchor and its NEW service on `/catalogue`. That is a JSON API endpoint of the Sock Shop front-end, not a rendered page. Online Boutique (17a) measured rendered pages, because its pages are built on the server and call the backends.
3. *Thresholds stay relative.* Reliability thresholds are calibrated per service and path (2 × median healthy p95; errors > 1%), so a lower API-route baseline latency is absorbed by calibration.
4. *Differences, disclosed:*
   - **(a) No HTML rendering.** API routes involve no rendering, so absolute latencies are lower than on the Online Boutique pages. The frozen B5 rule set's absolute 500 ms canary bound therefore sits further above the healthy baseline, as it already did for Sock Shop (17b threshold 190 ms).
   - **(b) Narrower dependency.** An API route depends on fewer backend services than a rendered page, so a NEW-service fault is more specific to that service.
   - **(c) Anchor page also shielded.** The anchor's own page measurements may likewise not reflect backend health. This is a property of the application and is reported as such.

**Verification.** A limited deployment-only re-probe on the amended paths:
- C1 and C2 as sanity checks;
- C3 eligibility, then C4–C8 for the selected NEW service;
- anchor C4–C8 taken from run 52451787500;
- full image digests recorded (`crictl images -o json` and pod imageIDs).

The final feasibility report and this registration are submitted for approval before calibration or outcome measurement.
