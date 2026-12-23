"""Standard action definitions given to every LLM arm marked "-AD" in Study 17 (Fix 2 of the external review). They state
exactly what each allowed action does in the testbed (outcome_study/testbed.py, action_release) and how decisions are
evaluated, so that an LLM decider is not disadvantaged by not knowing how its action is implemented or scored. Appended
to the unchanged agent and coordinator system prompts of Studies 6-16; nothing else changes.
"""
from __future__ import annotations

ACTION_DEFINITIONS = """
Action definitions (what each allowed action does when it is applied to the service):
- "Rollback to stable deployment": restore the previous release exactly (its image, configuration, resources and feature
  state). The new release and its feature are withdrawn. Fixes problems introduced by the release; restores any problem the
  previous release had.
- "Block release and fix pipeline": has the same immediate effect as rollback (the previous release is restored and the
  feature is withdrawn).
- "Patch or block release": keep the current release and its feature; run the patched stable image (replacing a
  vulnerable image or an image with lower-severity findings) and remove exposed secrets from the configuration. Does not
  change resources and does not repair a release that cannot start.
- "Mitigate and monitor": keep the current release and its feature; remove the reliability degradation by restoring CPU
  resources (request 200m, limit 500m). Does not fix vulnerabilities, secrets or a release that cannot start.
- "Scale adjustment": change only the replica count, to the number that brings CPU use to 60% of the request (1 to 6);
  no change if CPU use cannot be measured.
- "Review scaling policy", "No action (observe)": no change.
- "Escalate for evidence/human review": no change now; the decision is deferred to a person.
How decisions are evaluated: after the chosen action is applied, the service is measured. The best action leaves the
fewest violations among reliability (p95 latency or errors above the service's healthy limits), security (critical CVEs
above the stable image, or an exposed secret) and cost (resource footprint above three times the healthy footprint);
among equally good actions, one that keeps the new feature delivered and then uses fewer resources is preferred.
"""
