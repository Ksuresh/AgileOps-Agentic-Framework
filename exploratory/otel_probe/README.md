# OpenTelemetry Demo — deployment-only feasibility probe (exploratory; not Study 19)

Approved by the author on 24 Dec 2026 as a limited feasibility probe, subject to runner capacity; it must not delay
Studies 17-18. It answers only:
1. Can the OpenTelemetry Demo run reliably within a GitHub-hosted runner (one kind cluster)?
2. Startup times and healthy storefront response times.
3. Are suitable historical container images available (release tags per service)?
4. Is there variation in critical CVEs between releases?
5. Can feature delivery and the five candidate actions be represented (static checks only: per-service deployments,
   image fields, replicas, resource limits, feature flags)?
6. Can telemetry be collected (Prometheus metrics and traces reachable)?

It does NOT apply any candidate action, measure action outcomes, run AAF or any decider, or tune any rule. If Study 19
is later chosen, its protocol is frozen and publicly archived before formal outcome measurement begins.
Workflow: .github/workflows/otel-probe.yml (workflow_dispatch only; never starts on push). Output: probe.json here.
