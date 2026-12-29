# Study 19: feasibility and registration proposal (for review; NOT approved, NOT executed)

Prepared 29 Dec 2026 at the author's request (08:59 IST), after the author accepted the independent interpretation that Study 19 is required under rule 6b. **Nothing here is run until this registration is reviewed and explicitly approved.** Builds on `claude/aaf-study19-feasibility.md` (24 Dec).

## 1. What Study 19 must be (from the protocol)

Rule 6b: "a third application is run **under this same protocol** (Study 19, registered separately before it is run) before any manuscript is written."

So Study 19 is a **replication**, not a new design:
- the same oracle (O1, O2, the O3 orderings);
- the same rule sets (frozen v1.4 primary, v1.5 secondary);
- the same decider set, prompts, models and settings;
- the same case grid and strata;
- the same measurement procedure, validity rules, analysis code and statistics;
- a new application, new services and a new seed.

Amendment 3 item 2 allows a refined rule set (v1.6) to be tested on Study 19. **That is not proposed**, because no new rules are authorised. Study 19 tests v1.4 and v1.5 exactly as frozen.

## 2. Third application: selection and justification

Criteria (set by the author on 24 Dec):
1. All four domains.
2. The five actions.
3. Release versions with a CVE spread.
4. Reproducible faults and telemetry.
5. Fits our GitHub-runner setup.

| Candidate | Fit | Main risk |
|---|---|---|
| **OpenTelemetry Demo (Astronomy Shop)** | **Best.** Polyglot microservices on Kubernetes (Helm); feature flags give a natural "feature delivered" dimension; full metrics and traces; versioned image tags | Memory footprint on a standard runner (about 6 GB quoted for the app plus telemetry); CVE spread across older tags unverified |
| TrainTicket | Strong external validity | Many slow-starting JVM services, the same failure that disqualified Sock Shop carts; heavy RAM |
| DeathStarBench | Widely used in AIOps | Weak security and release history |
| AIOpsLab | Not an application (an evaluation framework) | Related work only |

**Proposed: the OpenTelemetry Demo.** It is a different code base, language mix and team from Online Boutique and Sock Shop. It does share Online Boutique's lineage (the demo was originally derived from Online Boutique), and the paper must say so: Study 19 tests a third deployment with partly shared heritage, not a fully independent ecosystem.

**Fallback, specified now (not after results):** if the OpenTelemetry Demo fails the deployment probe (§4), TrainTicket with a pre-specified longer warm-up cap (300 s). If both fail, Study 19 is reported as infeasible on this infrastructure, and that is stated in the paper. Rule 6b's requirement is then unmet and is reported as unmet. It is not waived.

## 3. Methodology (unchanged from Study 17 unless stated)

| Element | Study 19 |
|---|---|
| Cases | The same 432-composition grid and stratum rules (S1, S2, S4; S1P supplementary). The same per-application design counts as Study 17 after Amendments 5 and 7: first draw 6 S1 / 6 S2 / 6 S4-fault / 2 S4-no-fault, enlargement 6 / 6 / 6, S1P 4, so 42 designs and 84 executions. **New seeds** (proposed 20261229 and 20261230), recorded before drawing |
| Services | **Needs an adaptation decision.** Study 17 instantiates each design for a NEW and an ANCHOR service, where ANCHOR is a service used in earlier studies. A third application has no earlier service. Proposal: ANCHOR = the storefront entry service (`frontend`, path `/`), as in both Study 17 applications; NEW = the first backend candidate, in a listed order, that meets Study 17's written rule (rolls out, serves its path with HTTP 200 and < 1% errors, fails visibly on the path when it cannot start). Proposed order: `cart`, then `product-catalog`, then `currency`. This must be registered before calibration |
| Calibration | Study 17 rules, unchanged: threshold = 2 × the median of three healthy p95 measurements; V1 = the first older tag with ≥ 1 critical CVE above stable; N = a low-risk tag, with the registered fallbacks; perf = the largest CPU limit that violates; crash = a non-existent entrypoint |
| Measurement | Two replicates; 45 s measurements; warm-up until 5 consecutive HTTP 200 (cap 120 s); storefront restart after backend changes; every Study 17 logging requirement |
| Deciders | Every Study 17 decider: deterministic (B1/B2 for 14 and 15, PL-B, PL, experts, fixed policies, industry defaults, ablations, LODO, WSM, WSM-bonus); Qwen3-8B AAF-14, AAF-15, B5-AD, B5-ADR, B6-AD, B6-14E-AD (3 runs); GPT-5.6 Luna B5-AD-GPT, B6-AD-GPT, B6-14E-AD-GPT, B5-ADR-GPT (1 run) |
| Analysis | Frozen `analyze17.py` run on the Study 19 folder alone, and pooled with 17a and 17b as a secondary, registered analysis. The same families, design-level sign tests, Holm corrections, bootstraps, sensitivity analyses, O3 orderings and Safeguard-B-type subsets |
| Implementation checks | Injection and explanation checks on Study 19's full-evidence variants, as for Study 17, subject to GPT approval |

## 4. Steps and approvals

1. **Deployment-only probe** (separate approval; no outcome measured). One GitHub runner with a kind cluster, the OpenTelemetry Demo via Helm. It records:
   - fit and memory;
   - warm-up times;
   - per-service rollout;
   - the critical-CVE spread across release tags;
   - whether all five actions apply.

   Pass/fail criteria are fixed in the probe plan before it runs.
2. **Registration:** Study 19 protocol = Study 17 protocol plus Amendments 1–24 by reference, with the Study 19 specifics (§3 and §5), a new seed and the case file. Frozen, committed and archived on Zenodo before calibration.
3. **Calibration** by the written rules; accepted before measurement.
4. **Measurement:** replicate 1, then replicate 2.
5. **Deciders:** deterministic, then Qwen (graceful-stop workflow), then GPT (explicit caps, gated).
6. **Blind completeness report, then the author's unblinding authorisation, then the frozen analysis and an independent scorer.**

## 5. Validity and decision criteria (to be fixed at registration, before any data)

These close the ambiguities found in Study 17:
- **Rule 6a (validity):** unchanged: ≥ 80% replicate O1 agreement and ≤ 10% infrastructure failures.
  - Both infrastructure definitions are pre-specified: the original (Amendment 2 item 4) and the fault-attributed one (Amendment 20 criteria a–d).
  - **To decide at registration:** which definition is operative for 6a, and for any cross-application rule. Recommendation: name one definition as operative, and still report both.
- **Direction rule:** the direction of a comparison in an application is the sign of (designs where AAF is better − designs where the comparator is better). **To decide at registration:** whether zero counts as differing from non-zero. Study 17's ambiguity must not recur.
- **What Study 19's result means for the manuscript:** to be fixed before data. Options for the author:
  - (A) Study 19 is reported alongside 17a/17b, whatever it shows, with every claim limited to what holds in all applications.
  - (B) Pre-specified generalisation statements for each outcome pattern: for example, a comparison is called "consistent" only if its sign is the same in all three applications.

  No further application is triggered automatically, to avoid an open-ended chain. Any disagreement is reported as a limitation.
- **Kill switch 6c and reporting rule 6d:** as in Study 17.

## 6. Computational requirements, cost and time

Basis: actual Study 17 run times on the same GitHub Pro setup (40 concurrent jobs). Estimates.

| Stage | Study 17 reference (per application) | Study 19 estimate |
|---|---|---|
| Probe | — | about 1–2 h runner time, 1 job |
| Calibration | about 1–2 h | about 2 h |
| Measurement, 2 replicates (28 shards each) | about 10 h per replicate | about 20–24 h wall-clock |
| Deterministic deciders | minutes | minutes |
| Qwen deciders (2,952 decisions) | about 3.5 days for two applications in parallel, including failed-call retries | about 2–3 days |
| GPT deciders (4 arms × 164 variants) | expected ≈ 4.3M tokens | ≈ $1.7 expected |
| GPT checks (injection, explanations) | — | ≈ $1–2 expected |
| Analysis and independent check | about 1 h | about 1 h |

- **Money:** GPT about $3–4 expected for Study 19 in total. Runner minutes are free for a public repository; the existing GitHub Pro plan supplies the concurrency.
- **Earliest completion,** assuming approval on 30 Dec, a passing probe and no infrastructure problems:
  - probe and registration by 1 Jan 2027;
  - calibration and measurement by 3 Jan;
  - Qwen deciders by 6–7 Jan;
  - GPT and analysis by 8 Jan.

  **Realistic estimate: 10–15 Jan 2027**, allowing for runner queueing, retries and a possible fallback to TrainTicket. If both candidates fail, it will be known by about 2 Jan.
- **Overlap with Study 18:** Study 18's Qwen run uses up to 20 of the 40 concurrent jobs, and Study 19's measurement uses 20. Running them together slows both, so Study 19 measurement is best started after Study 18 Qwen finishes.
- **The DBA defence (9 Jan)** comes before Study 19's realistic completion. Rule 6b governs the manuscript, not the defence.

## 7. Decisions needed before anything runs

1. Approve the candidate (OpenTelemetry Demo) and the pre-specified fallback (TrainTicket, 300 s warm-up), or choose otherwise.
2. Approve the deployment-only probe and its pass/fail criteria (to be drafted next).
3. Decide the service adaptation: ANCHOR = storefront `frontend`; NEW by the written rule and listed order.
4. Decide the three registration choices in §5: the operative infrastructure definition, zero-direction handling, and how Study 19 results bear on the manuscript.
5. Confirm the GPT arms and checks for Study 19 in principle (caps set at their checkpoint).
