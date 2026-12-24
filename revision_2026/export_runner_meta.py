"""Amendment 14: reconstruct runner metadata for a completed workflow run from GitHub's job records and logs.
Usage: python revision_2026/export_runner_meta.py <run_id> <out.json>   (needs gh authenticated for the repository)"""
import json, re, subprocess, sys

REPO = "Ksuresh/AgileOps-Agentic-Framework"
run_id, out = sys.argv[1], sys.argv[2]
jobs = json.loads(subprocess.run(["gh", "api", f"repos/{REPO}/actions/runs/{run_id}/jobs?per_page=100"],
                                 capture_output=True, text=True, check=True).stdout)["jobs"]
rows = []
for j in jobs:
    row = {k: j.get(k) for k in ("name", "id", "status", "conclusion", "runner_name", "runner_id", "labels",
                                 "started_at", "completed_at", "run_attempt", "head_sha")}
    log = subprocess.run(["gh", "api", f"repos/{REPO}/actions/jobs/{j['id']}/logs"], capture_output=True, text=True).stdout
    m = re.search(r"Image:\s*(\S+)", log); v = re.search(r"Version:\s*(\S+)", log)
    row["runner_image"] = m.group(1) if m else None
    row["runner_image_version"] = v.group(1) if v else None
    # not recoverable from GitHub's records: marked unavailable, never inferred (reviewer caution, 24 Dec)
    row["cpu_count"] = "unavailable (not recoverable after the run)"
    row["memory_mb"] = "unavailable (not recoverable after the run)"
    row["source"] = "reconstructed from GitHub job records and logs (Amendment 14), not in-job metadata"
    rows.append(row)
json.dump({"run_id": run_id, "jobs": rows}, open(out, "w"), indent=1)
print(out, len(rows), "jobs")
