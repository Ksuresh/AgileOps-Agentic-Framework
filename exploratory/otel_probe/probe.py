"""Deployment-only feasibility probe of the OpenTelemetry Demo (see README.md). Writes exploratory/otel_probe/probe.json.
Runs on a GitHub runner after the workflow has created a kind cluster and installed the demo's Helm chart."""
import json, os, re, statistics, subprocess, time, urllib.request
from pathlib import Path

OUT = Path(__file__).with_name("probe.json")
res = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "questions": {}}

def sh(cmd, timeout=900):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.stdout.strip(), p.returncode

# Q1/Q2: install timing and readiness recorded by the workflow
res["install"] = json.loads(Path("/tmp/install.json").read_text()) if Path("/tmp/install.json").exists() else None
pods, _ = sh("kubectl get pods -o json")
pj = json.loads(pods or '{"items":[]}')
res["pods"] = [{"name": p["metadata"]["name"], "phase": p["status"].get("phase"),
                "restarts": sum(c.get("restartCount", 0) for c in p["status"].get("containerStatuses", []) or []),
                "ready": all(c.get("ready") for c in p["status"].get("containerStatuses", []) or [])} for p in pj["items"]]
res["node_resources"], _ = sh("kubectl top nodes 2>/dev/null; free -m; nproc")

# Q2: healthy storefront response times (3 x 45 s, sequential GETs on /), like Study 17 calibration
def window(url, secs=45):
    lat, err, n = [], 0, 0
    end = time.time() + secs
    while time.time() < end:
        t = time.time(); n += 1
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                ok = r.status == 200
        except Exception:
            ok = False
        lat.append((time.time() - t) * 1000)
        err += (not ok)
    lat.sort()
    return {"n": n, "p95_ms": round(lat[int(0.95 * (len(lat) - 1))], 1) if lat else None, "error_pct": round(100 * err / max(1, n), 2)}
res["healthy_windows"] = [window("http://127.0.0.1:8080/") for _ in range(3)]

# Q5: static representability of delivery and the five actions (nothing is applied)
dep, _ = sh("kubectl get deploy -o json")
dj = json.loads(dep or '{"items":[]}')
svcs = []
for d in dj["items"]:
    c = d["spec"]["template"]["spec"]["containers"][0]
    svcs.append({"deployment": d["metadata"]["name"], "image": c.get("image"), "replicas": d["spec"].get("replicas"),
                 "limits": (c.get("resources") or {}).get("limits"), "requests": (c.get("resources") or {}).get("requests")})
res["deployments"] = svcs
flags, _ = sh("kubectl get configmap -o json | python3 -c \"import json,sys;d=json.load(sys.stdin);"
              "print(json.dumps([k for i in d['items'] if 'flagd' in i['metadata']['name'] for k in (i.get('data') or {})]))\"")
fc, _ = sh("kubectl get configmap -o json")
flag_names = sorted(set(re.findall(r'"([A-Za-z][A-Za-z0-9]+)"\s*:\s*\{\s*"description"', fc)))
res["feature_flags"] = flag_names
res["action_mapping"] = {
    "rollback / patch": "per-service Deployment image field (" + str(sum(1 for s in svcs if s["image"])) + " deployments with images)",
    "scale": "Deployment replicas field present on all" if all(s["replicas"] is not None for s in svcs) else "replicas missing on some",
    "mitigate (resource limits)": f"{sum(1 for s in svcs if s['limits'])} of {len(svcs)} deployments set limits",
    "none": "trivially representable",
    "feature delivery": f"{len(flag_names)} flagd flags found",
}

# Q3/Q4: historical images and critical-CVE variation (scans only; nothing deployed)
tags_out, _ = sh("crane ls ghcr.io/open-telemetry/demo", timeout=300)
tags = tags_out.splitlines()
vers = sorted({t.split("-")[0] for t in tags if re.match(r"^\d+\.\d+\.\d+-", t)},
              key=lambda v: tuple(int(x) for x in v.split(".")))
res["release_versions_found"] = len(vers)
probe_services = ["frontend", "cart", "checkout", "product-catalog"]
recent = vers[-6:]
scans = []
for svc in probe_services:
    for v in recent:
        tag = f"{v}-{svc}"
        if tag not in tags:
            scans.append({"image": tag, "present": False}); continue
        o, rc = sh(f"trivy image --quiet --scanners vuln --severity CRITICAL --format json ghcr.io/open-telemetry/demo:{tag}", timeout=600)
        try:
            n = sum(len(r.get("Vulnerabilities") or []) for r in json.loads(o).get("Results", []))
        except Exception:
            n = None
        scans.append({"image": tag, "present": True, "critical_cves": n, "rc": rc})
res["cve_scans"] = scans

# Q6: telemetry reachability
def get(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, r.read(2000).decode(errors="replace")
    except Exception as e:
        return None, str(e)[:200]
res["telemetry"] = {"prometheus_up_query": get("http://127.0.0.1:9090/api/v1/query?query=up"),
                    "jaeger_services": get("http://127.0.0.1:16686/jaeger/ui/api/services")}
res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
OUT.write_text(json.dumps(res, indent=1))
print("probe written", OUT)
