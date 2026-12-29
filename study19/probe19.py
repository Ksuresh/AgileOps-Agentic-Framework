"""Study 19 deployment-only feasibility probe (claude/aaf-study19-probe-plan.md; author-approved 29 Dec 2026, 09:11 IST).

Checks C1-C9 of the approved plan on one GitHub runner with a kind cluster running the OpenTelemetry Demo. Uses the
frozen Study 17 testbed (outcome_study/testbed.py) unchanged, through environment settings only.

NOT done here (by design): no Study 17 grid composition, no oracle, no decider, no comparison between actions or deciders.
For action states (C7) only completeness is recorded (rolled out, warm-up ready, every measurement field present); the
measured latency/error values of action states are NOT written. Healthy-state latency/error are kept only as instrument
checks for C2 (error < 1%, p95 present) and never used to set a study parameter (calibration is done later, after
registration, by the frozen rules).

PROBE_MOCK=1 runs the control flow against stubs (no cluster) for validation.
Writes study19/probe/probe_result_<run>.json."""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MOCK = bool(os.environ.get("PROBE_MOCK"))
RUN = os.environ.get("GITHUB_RUN_ID", "local")
OUT = ROOT / "study19" / "probe"
BASE = "http://127.0.0.1:8080"
LOAD = 20
REG = "ghcr.io/open-telemetry/demo"
# Frozen NEW-service order and paths (registration rev 2, section 3). product-catalog's path is resolved
# deterministically: the lexicographically smallest product id returned by the storefront's product API.
CANDIDATES = [("cart", "/cart"), ("product-catalog", None), ("currency", "/")]
ANCHOR = ("frontend", "/")
STEADY_MIN = float(os.environ.get("STEADY_MIN") or "30")
# Diagnostic only (recorded next to the approved page paths, never used for qualification): the storefront API routes the
# browser calls for the same data. The OpenTelemetry storefront is a Next.js app whose page HTML may not depend on these
# backends, so the approved page paths might not exercise them; this records whether that is the case.
API_PATHS = {"cart": "/api/cart?sessionId=00000000-0000-0000-0000-000000000000&currencyCode=USD",
             "product-catalog": "/api/products?currencyCode=USD", "currency": "/api/currency"}
# Amendment S19-A2 (author-approved 29 Dec 2026, 11:56 IST; pre-calibration, outcome-blind): the OpenTelemetry storefront is a
# Next.js app whose page HTML does not call the backends (probe run 52451787500), so the NEW-service eligibility path is the
# storefront API route the browser calls for that service. Selection order, the deterministic product rule and the
# thresholds are unchanged. Anchor (frontend, "/") unchanged.
PATH_MODE = os.environ.get("S19_PATH_MODE") or "page"
if PATH_MODE == "api":
    CANDIDATES = [("cart", API_PATHS["cart"]), ("product-catalog", None), ("currency", API_PATHS["currency"])]
ANCHOR_DONE = os.environ.get("S19_ANCHOR_DONE") or ""
MAX_TAGS = 12
R: dict = {"run": RUN, "mock": MOCK, "criteria": {}, "notes": []}


def sh(cmd: list[str], timeout: int = 300, check: bool = False) -> str:
    if MOCK:
        return _mock_sh(cmd)
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and cp.returncode:
        raise RuntimeError(f"{cmd[:3]} failed: {cp.stderr[:200]}")
    return cp.stdout


def save():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"probe_result_{RUN}.json").write_text(json.dumps(R, indent=1, default=str))


def crit(name: str, passed: bool | None, **detail):
    R["criteria"][name] = {"pass": passed, **detail}
    print(name, "PASS" if passed else ("RECORDED" if passed is None else "FAIL"), json.dumps(detail, default=str)[:400], flush=True)
    save()


# ---------- discovery ----------
def deployments() -> dict:
    d = json.loads(sh(["kubectl", "get", "deployments", "-o", "json"]) or '{"items":[]}')
    return {x["metadata"]["name"]: x for x in d["items"]}


def find_dep(deps: dict, svc: str) -> str | None:
    for name in deps:  # chart names are either "<svc>" or "<release>-<svc>"
        if name == svc or name.endswith("-" + svc):
            if svc == "frontend" and name.endswith("frontend-proxy"):
                continue
            return name
    return None


def label_key(dep: dict) -> tuple[str, str]:
    ml = dep["spec"]["selector"].get("matchLabels", {})
    for k in ("app.kubernetes.io/name", "opentelemetry.io/name", "app", "name"):
        if k in ml:
            return k, ml[k]
    k = sorted(ml)[0]
    return k, ml[k]


def testbed(dep_name: str, url_path: str, front: str, lkey: str):
    os.environ.update({"TARGET_SERVICE": dep_name, "SERVICE_URLS": json.dumps({dep_name: BASE + url_path}),
                       "FRONT_DEPLOY": front, "LABEL_KEY": lkey})
    if MOCK:
        return _MockTB(dep_name, url_path)
    from outcome_study import testbed as T
    importlib.reload(T)
    if os.environ.get("S19_MEMREQ_FROM_LIMIT"):
        # Proposed Study 19 adaptation A1 (pending author approval; frozen testbed.py unchanged): where the chart sets a
        # memory limit but no memory request, use the limit as the request - Kubernetes' own defaulting rule - instead of
        # the testbed's 64Mi fallback, which exceeds the OpenTelemetry Demo's small limits (e.g. 20Mi, 32Mi) and makes the
        # Deployment invalid.
        T._mem = lambda res: ((res.get("requests") or {}).get("memory") or (res.get("limits") or {}).get("memory", "64Mi"),
                              (res.get("limits") or {}).get("memory", "128Mi"))
    return T


def safe_apply(T, dep, reps) -> tuple[bool, str | None]:
    """T.apply, but a rejected manifest is recorded (with the API server's reason) instead of crashing the probe."""
    try:
        return T.apply(dep, reps), None
    except subprocess.CalledProcessError:
        if MOCK:
            return False, "mock rejection"
        d = dict(dep); d = json.loads(json.dumps(d)); d["spec"]["replicas"] = int(reps)
        cp = subprocess.run(["kubectl", "replace", "--dry-run=server", "-f", "-"], input=json.dumps(d), text=True, capture_output=True)
        return False, (cp.stderr or cp.stdout or "rejected")[:400]


def serves(url: str) -> bool:
    if MOCK:
        return True
    ok = 0
    for _ in range(5):
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                ok += r.status == 200
        except Exception:
            pass
    return ok >= 4


def product_path() -> tuple[str | None, list]:
    """Deterministic product: lexicographically smallest id from the storefront product API."""
    if MOCK:
        return "/product/AAAA", ["AAAA", "BBBB"]
    for api in ("/api/products", "/api/products?currencyCode=USD"):
        try:
            with urllib.request.urlopen(BASE + api, timeout=10) as r:
                ids = sorted({p.get("id") for p in json.loads(r.read().decode()) if isinstance(p, dict) and p.get("id")})
                if ids:
                    if PATH_MODE == "api":
                        return f"/api/products/{ids[0]}?currencyCode=USD", ids
                    return f"/product/{ids[0]}", ids
        except Exception as exc:
            R["notes"].append(f"product API {api}: {str(exc)[:120]}")
    return None, []


# ---------- C1 ----------
def node_mem() -> tuple[float, float]:
    if MOCK:
        return 6000.0, 15000.0
    node = json.loads(sh(["kubectl", "get", "nodes", "-o", "json"]))["items"][0]
    alloc = node["status"]["allocatable"]["memory"]
    alloc_mi = float(alloc[:-2]) / 1024 if alloc.endswith("Ki") else float(alloc[:-2]) if alloc.endswith("Mi") else float(alloc) / 2**20
    top = sh(["kubectl", "top", "node", "--no-headers"]).split()
    used = float(top[3][:-2]) if len(top) > 3 and top[3].endswith("Mi") else float("nan")
    return used, alloc_mi


def bad_pods() -> list[str]:
    if MOCK:
        return []
    pods = json.loads(sh(["kubectl", "get", "pods", "-A", "-o", "json"]))["items"]
    out = []
    for p in pods:
        if p["status"].get("reason") == "Evicted":
            out.append(f"{p['metadata']['name']}:Evicted")
        for cs in p["status"].get("containerStatuses") or []:
            lt = (cs.get("lastState") or {}).get("terminated") or {}
            if lt.get("reason") == "OOMKilled":
                out.append(f"{p['metadata']['name']}:OOMKilled")
    return out


def disk_pct() -> float:
    if MOCK:
        return 50.0
    line = sh(["df", "-P", "/"]).splitlines()[-1].split()
    return float(line[4].rstrip("%"))


def c1():
    from runtime_validation.run_online_boutique_case import measure_http  # frozen HTTP instrument used by testbed.py
    ready_s = float(os.environ.get("ALL_READY_S") or "nan")
    peak, alloc, t0 = 0.0, None, time.time()
    while time.time() - t0 < STEADY_MIN * 60:
        if not MOCK:
            measure_http(BASE + "/", 45, LOAD)
        used, alloc = node_mem()
        peak = max(peak, used)
        if MOCK:
            break
    bad = bad_pods()
    d = disk_pct()
    crit("C1_runner_capacity", bool(ready_s <= 900 and alloc and peak / alloc <= 0.85 and not bad and d <= 80),
         all_pods_ready_s=ready_s, steady_state_min=STEADY_MIN, node_mem_peak_mi=peak, node_alloc_mi=alloc,
         peak_fraction=round(peak / alloc, 3) if alloc else None, oom_or_evicted=bad, disk_pct=d)


# ---------- C2 ----------
def c2(front: str, lkey: str):
    trials = []
    for _ in range(3):
        sh(["kubectl", "rollout", "restart", f"deployment/{front}"])
        sh(["kubectl", "rollout", "status", f"deployment/{front}", "--timeout=300s"], timeout=320)
        t0, streak = time.time(), 0
        while not MOCK and time.time() - t0 < 120 and streak < 5:
            try:
                with urllib.request.urlopen(BASE + "/", timeout=3) as r:
                    streak = streak + 1 if r.status == 200 else 0
            except Exception:
                streak = 0
                time.sleep(2)
        trials.append({"ready": MOCK or streak >= 5, "seconds": round(time.time() - t0, 1)})
    T = testbed(front, "/", front, lkey)
    m = T.measure(LOAD)["http"] if MOCK else _measure_http_only("/")
    crit("C2_storefront_readiness", all(t["ready"] for t in trials) and m["error_rate_pct"] < 1.0 and m["latency_p95_ms"] is not None,
         warmup_trials=trials, healthy_error_pct=m["error_rate_pct"], healthy_p95_present=m["latency_p95_ms"] is not None,
         note="healthy values are an instrument check only; not a study parameter")


def _measure_http_only(path: str) -> dict:
    from runtime_validation.run_online_boutique_case import measure_http
    return measure_http(BASE + path, 45, LOAD)


# ---------- C3 ----------
def c3(deps: dict, front: str, lkey: str) -> tuple[str | None, str | None, str | None]:
    checks, chosen = [], None
    for svc, path in CANDIDATES:
        rec = {"service": svc}
        if svc == "product-catalog":
            path, ids = product_path()
            rec["product_ids_seen"] = ids[:50]
        rec["path"] = path
        name = find_dep(deps, svc)
        rec["deployment"] = name
        if not name or not path:
            rec["qualifies"] = False
            rec["reason"] = "deployment or path not found"
            checks.append(rec)
            continue
        T = testbed(name, path, front, lkey)
        try:
            T.save_base()
            ok, err = safe_apply(T, T.template([], {}, {}), 1)
            rec["stable_rollout_ok"], rec["stable_apply_error"] = ok, err
            rec["stable_serves"] = serves(BASE + path) if ok else False
            rec["stable_error_pct"] = T.measure(LOAD)["http"]["error_rate_pct"] if ok else None
            if ok and API_PATHS.get(svc):  # diagnostic only, never used for qualification
                rec["diag_api_path"] = API_PATHS[svc]
                rec["diag_api_stable_error_pct"] = _measure_http_only(API_PATHS[svc])["error_rate_pct"] if not MOCK else 0.0
            ok2, err2 = safe_apply(T, T.template(["crash"], {}, {}), 1) if ok else (False, "not attempted")
            rec["crash_rollout_ok"], rec["crash_apply_error"] = ok2, err2
            rec["crash_error_pct"] = T.measure(LOAD)["http"]["error_rate_pct"] if ok else None
            if ok and API_PATHS.get(svc):
                rec["diag_api_crash_error_pct"] = _measure_http_only(API_PATHS[svc])["error_rate_pct"] if not MOCK else 100.0
            safe_apply(T, T.template([], {}, {}), 1)
            rec["qualifies"] = bool(ok and rec["stable_serves"] and rec["stable_error_pct"] is not None and rec["stable_error_pct"] <= 1.0
                                    and rec["crash_error_pct"] is not None and rec["crash_error_pct"] > 1.0)
        except Exception as exc:
            rec["qualifies"], rec["exception"] = False, f"{type(exc).__name__}: {str(exc)[:300]}"
        print("candidate", json.dumps(rec, default=str)[:1500], flush=True)
        checks.append(rec)
        if rec["qualifies"]:
            chosen = (svc, name, path)
            break  # first eligible in the frozen order
    crit("C3_new_service", chosen is not None, candidates=checks, new_service=chosen[0] if chosen else None,
         new_path=chosen[2] if chosen else None)
    return chosen if chosen else (None, None, None)


# ---------- C4 / C5 ----------
def release_versions() -> list[str]:
    if MOCK:
        return ["2.1.0", "2.0.2", "2.0.1", "2.0.0", "1.12.0"]
    out = sh(["gh", "api", "repos/open-telemetry/opentelemetry-demo/releases", "--paginate", "-q",
              '.[] | select(.prerelease==false and .draft==false) | .tag_name'], timeout=120)
    return [t.lstrip("v") for t in out.split()]


def image_variants(ver: str, svc: str) -> list[str]:
    base = svc.replace("-", "")
    return [f"{REG}:{ver}-{svc}", f"{REG}:{ver}-{base}service", f"{REG}:{ver}-{base}"]


def c4_c5(svc: str, dep_name: str, path: str, front: str, lkey: str):
    T = testbed(dep_name, path, front, lkey)
    T.save_base()
    stable = T.base()["stable_image"]
    rec = {"service": svc, "stable_image": stable, "tags": []}
    try:
        rec["stable_critical"] = T.critical_cves(stable)
        rec["stable_highmed"] = T.noncritical_cves(stable)
        scan_ok = True
    except Exception as exc:
        rec["stable_scan_error"], scan_ok = str(exc)[:200], False
    stable_ver = stable.split(":")[-1].split("-")[0]
    vers = [v for v in release_versions() if v != stable_ver]
    working = 0
    for ver in vers[:MAX_TAGS]:
        t = {"version": ver}
        for img in image_variants(ver, svc):
            try:
                t["critical"], t["highmed"], t["image"] = T.critical_cves(img), T.noncritical_cves(img), img
                break
            except Exception as exc:
                t.setdefault("scan_errors", []).append(f"{img}: {str(exc)[:80]}")
        if "image" in t:
            t["rollout_ok"], t["apply_error"] = safe_apply(T, T.template(["vuln"], {"vuln": "X"}, {"X": t["image"]}), 1)
            t["serves"] = serves(BASE + path)
            safe_apply(T, T.template([], {}, {}), 1)
            working += bool(t["rollout_ok"] and t["serves"])
        rec["tags"].append(t)
        save()
    v1 = next((t["image"] for t in rec["tags"] if t.get("rollout_ok") and t.get("serves") and scan_ok and t["critical"] > rec["stable_critical"]), None)
    n = next((t["image"] for t in rec["tags"] if t.get("rollout_ok") and t.get("serves") and scan_ok
              and t["critical"] <= rec["stable_critical"] and t["highmed"] > rec["stable_highmed"]), None)
    crit(f"C4_release_tags_{svc}", working >= 3, working_older_tags=working, versions_considered=vers[:MAX_TAGS])
    crit(f"C5_cve_variation_{svc}", scan_ok, trivy_scan_ok=scan_ok, V1_candidate=v1, N_candidate=n,
         fallback_needed={"vuln->secret": v1 is None, "lowrisk->stable": n is None}, detail=rec)


# ---------- C6 / C7 / C8 ----------
FIELDS = ["replicas", "cpu_request_m", "footprint_cpu_m", "restarts", "image", "critical_cves_total", "critical_cves_new",
          "secret_in_config", "feature_delivered"]


def complete(m: dict) -> dict:
    http = m.get("http") or {}
    miss = [f for f in FIELDS if m.get(f) is None] + [f"http.{k}" for k in ("error_rate_pct", "requests") if http.get(k) is None]
    return {"complete": not miss, "missing": miss, "p95_field_present": "latency_p95_ms" in http}


def c6_c7(svc: str, dep_name: str, path: str, front: str, lkey: str):
    T = testbed(dep_name, path, front, lkey)
    T.save_base()
    safe_apply(T, T.template(["feature"], {}, {}), 1)
    m = T.measure(LOAD)
    c = complete(m)
    crit(f"C6_measurement_fields_{svc}", c["complete"] and m.get("feature_delivered") is True, **c,
         feature_marker_detected=m.get("feature_delivered"))
    case = {"current": ["feature", "perf"], "previous": ["feature"], "replicas": 1, "perf_cpu": "50m"}  # probe-only state
    t0 = time.time()
    states = {}
    ok_snap, err_snap = safe_apply(T, T.template(case["current"], case, {}), case["replicas"])
    snap = T.measure(LOAD)
    states["snapshot"] = {"rollout_ok": ok_snap, "apply_error": err_snap, "warmup": dict(getattr(T, "LAST_WARMUP", {})), **complete(snap)}
    for action in T.ACTION_STATES:
        mods, reps = T.action_release(action, case, snap)
        ok, err = safe_apply(T, T.template(mods, case, {}), reps)
        mm = T.measure(LOAD)
        states[action] = {"rollout_ok": ok, "apply_error": err, "warmup": dict(getattr(T, "LAST_WARMUP", {})), **complete(mm)}
    safe_apply(T, T.template([], {}, {}), 1)
    wall = round((time.time() - t0) / 60, 1)
    crit(f"C7_five_actions_{svc}", all(s["rollout_ok"] and s["complete"] for s in states.values()), states=states,
         note="completeness only; no action outcome values recorded or compared")
    crit(f"C8_case_time_{svc}", wall <= 100, minutes=wall, within_target_25=wall <= 25)


def c9():
    deps = deployments()
    col = next((n for n in deps if "otel-collector" in n or n.endswith("otelcol")), None)
    ready = bool(col and (deps[col].get("status", {}).get("availableReplicas") or 0) >= 1) if not MOCK else True
    crit("C9_telemetry", None, collector_deployment=col, collector_ready=ready, note="recorded only; not a pass/fail criterion")


def main():
    R["chart_version"] = os.environ.get("CHART_VERSION")
    R["components_disabled"] = os.environ.get("DISABLED_COMPONENTS")
    deps = deployments()
    front = find_dep(deps, "frontend")
    R["deployments"] = sorted(deps)
    if not front:
        crit("C2_storefront_readiness", False, reason="frontend deployment not found")
        return finish()
    lkey, _ = label_key(deps[front])
    R["label_key"], R["anchor_deployment"] = lkey, front
    R["adaptations"] = {"A1_memory_request_from_limit": bool(os.environ.get("S19_MEMREQ_FROM_LIMIT")),
                        "A2_path_mode": PATH_MODE, "anchor_c4_c8_from_run": ANCHOR_DONE or None}
    c1()
    c2(front, lkey)
    new, new_dep, new_path = c3(deps, front, lkey)
    services = ([] if ANCHOR_DONE else [("frontend", front, "/")]) + ([(new, new_dep, new_path)] if new else [])
    for svc, dn, p in services:
        for fn, tag in ((c4_c5, "C4_C5"), (c6_c7, "C6_C7")):
            try:
                fn(svc, dn, p, front, lkey)
            except Exception as exc:
                crit(f"{tag}_{svc}_exception", False, exception=f"{type(exc).__name__}: {str(exc)[:300]}")
    c9()
    finish()


def finish():
    cr = R["criteria"]
    req = [k for k in cr if k.split("_")[0] in ("C1", "C2", "C3", "C4", "C6", "C7", "C8")]
    need = {"C1", "C2", "C3", "C4", "C6", "C7", "C8"}
    present = {k.split("_")[0] for k in req}
    c5_ok = all(v["pass"] for k, v in cr.items() if k.startswith("C5"))
    R["overall"] = "PASS" if need <= present and all(cr[k]["pass"] for k in req) and c5_ok else "FAIL"
    R["overall_rule"] = "PASS = C1, C2, C3, C4, C6, C7 pass, C8 <= 100 min per case, and trivy scans succeed (C5); C5 CVE variation and C9 recorded only"
    save()
    print("OVERALL", R["overall"], flush=True)


# ---------- mocks (validation only) ----------
def _mock_sh(cmd):
    if cmd[:3] == ["kubectl", "get", "deployments"]:
        mk = lambda n: {"metadata": {"name": n}, "spec": {"selector": {"matchLabels": {"app.kubernetes.io/name": n.split("otel-demo-")[-1]}}},
                        "status": {"availableReplicas": 1}}
        return json.dumps({"items": [mk(n) for n in ("otel-demo-frontend", "otel-demo-frontend-proxy", "otel-demo-cart",
                                                      "otel-demo-product-catalog", "otel-demo-currency", "otel-demo-otelcol")]})
    return ""


class _MockTB:
    ACTION_STATES = ("none", "rollback", "patch", "mitigate", "scale")
    LAST_WARMUP = {"s": 3.0, "ready": True}

    def __init__(self, name, path):
        self.name, self.path, self.crash = name, path, False

    def save_base(self):
        pass

    def base(self):
        return {"stable_image": f"{REG}:2.1.0-{self.name.split('otel-demo-')[-1]}"}

    def template(self, mods, case, images):
        self.crash = "crash" in mods
        return {"mods": mods}

    def apply(self, dep, reps):
        return not self.crash

    def measure(self, load):
        return {"http": {"error_rate_pct": 100.0 if self.crash else 0.1, "requests": 1000, "latency_p95_ms": 120.0},
                "replicas": 1, "cpu_request_m": 100.0, "footprint_cpu_m": 100.0, "restarts": 0, "image": "x",
                "critical_cves_total": 2, "critical_cves_new": 0, "secret_in_config": False, "feature_delivered": True}

    def critical_cves(self, img):
        if "1.12.0" in img and "service" not in img:
            raise RuntimeError("manifest unknown")
        return 3 if "2.0.0" in img else 1

    def noncritical_cves(self, img):
        return 10

    def action_release(self, action, case, snap):
        return (case["previous"] if action == "rollback" else case["current"]), 1


if __name__ == "__main__":
    main()
