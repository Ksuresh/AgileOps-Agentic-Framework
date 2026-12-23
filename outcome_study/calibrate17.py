"""Study 17 calibration (no action outcomes are measured). Run once per application (APP=OB or APP=SS) after the case
files (outcome_study17a/b/cases.yaml) were committed. Written rules (outcome_study17a/PROTOCOL.md):

0. Services. ANCHOR: the application's storefront (Online Boutique frontend, path /; Sock Shop front-end, path
   /catalogue). NEW: the first candidate, in the listed order, that (a) rolls out at its stable release with the testbed's
   normalised resources and the storefront serves its path with HTTP 200, and (b) is on that path: with the service
   replaced by a release that cannot start, the storefront's error rate on the path exceeds 1%. Candidates:
   Online Boutique cartservice (/), recommendationservice (/product/OLJCESPC7Z); Sock Shop carts (/cart). If no Sock Shop
   candidate qualifies, the NEW slot uses catalogue (/catalogue), which Study 16 used.
1. Thresholds per service and path: three 45 s healthy measurements; reliability threshold = 2 x median healthy p95
   (the Study 9 rule), errors > 1%.
2. Vulnerable image V1: older tags, newest first; >= 1 critical CVE more than the stable image, rolls out and serves; the
   first tag not used in Studies 9-16, else the first previously used one. None: vuln falls back to secret.
3. Low-risk image N: tags newest first; no more critical CVEs than stable, more HIGH/MEDIUM findings, rolls out and
   serves; the first. None: the stable image (low-risk modifier dropped).
4. Degradation level: CPU limit 50m, 30m, 20m, 10m, 5m, largest first; the largest that violates the service's threshold;
   if none violates, 5m (recorded; perf cases of that service may then carry no reliability violation).
5. Crash check: an entrypoint that does not exist (CRASH_MODE=command for every Study 17 service).
"""
from __future__ import annotations

import importlib
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

APP = os.environ.get("APP", "OB")
OB_REG = ["gcr.io/google-samples/microservices-demo", "us-central1-docker.pkg.dev/google-samples/microservices-demo"]
OB_TAGS = ["v0.10.3", "v0.10.2", "v0.10.1", "v0.10.0", "v0.9.0", "v0.8.0", "v0.7.0", "v0.6.0", "v0.5.0", "v0.4.0", "v0.3.0", "v0.2.0", "v0.1.0"]
CFG = {
    "OB": {"dir": "outcome_study17a", "app": "Google Online Boutique", "base_url": "http://127.0.0.1:8080",
           "anchor": ("frontend", "/"),
           "candidates": [("cartservice", "/"), ("recommendationservice", "/product/OLJCESPC7Z")],
           "fallback": None,
           "registries": OB_REG, "tags": {s: OB_TAGS for s in ("frontend", "cartservice", "recommendationservice")}},
    "SS": {"dir": "outcome_study17b", "app": "Weaveworks Sock Shop", "base_url": "http://127.0.0.1:8080",
           "anchor": ("front-end", "/catalogue"),
           "candidates": [("carts", "/cart")],
           "fallback": ("catalogue", "/catalogue"),
           "registries": ["docker.io/weaveworksdemos"],
           "tags": {"front-end": ["0.3.11", "0.3.10", "0.3.9", "0.3.8", "0.3.7", "0.3.6", "0.3.5", "0.3.4", "0.3.3", "0.3.1", "0.3.0"],
                    "carts": ["0.4.7", "0.4.6", "0.4.5", "0.4.4", "0.4.3", "0.4.2", "0.4.1", "0.4.0", "0.3.0"],
                    "catalogue": ["0.3.4", "0.3.3", "0.3.2", "0.3.1", "0.3.0", "0.2.0"]}},
}[APP]
PERF = ["50m", "30m", "20m", "10m", "5m"]


def used_tags() -> dict[str, set[str]]:
    """Image tags any earlier study selected (every outcome_study*/calibration/calibration.json except Study 17's),
    by service (Amendment 1, item 3)."""
    import glob
    import re
    used: dict[str, set[str]] = {}

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str):
            m = re.match(r"^(?:[\w.\-]+/)+([\w\-]+):([\w.\-]+)$", o)
            if m:
                used.setdefault(m.group(1), set()).add(m.group(2))
    for f in glob.glob(str(ROOT / "outcome_study*" / "calibration" / "calibration.json")):
        if "outcome_study17" not in f:
            walk(json.loads(Path(f).read_text()).get("vuln_images", {}))
    return used
LOAD = 20


def tb(service: str, url: str):
    os.environ["TARGET_SERVICE"] = service
    os.environ["SERVICE_URLS"] = json.dumps({service: CFG["base_url"] + url})
    from outcome_study import testbed as T
    importlib.reload(T)
    return T


def serves(T) -> bool:
    import urllib.request
    ok = 0
    for _ in range(5):
        try:
            with urllib.request.urlopen(T.URL, timeout=3) as r:
                ok += r.status == 200
        except Exception:
            pass
    return ok >= 4


def on_path(service: str, url: str) -> dict:
    T = tb(service, url)
    T.save_base()
    rec = {"service": service, "url": url, "stable_rollout_ok": T.apply(T.template([], {}, {}), 1)}
    rec["stable_serves"] = serves(T)
    rec["stable_warmup"] = dict(T.LAST_WARMUP)
    m = T.measure(LOAD)
    rec["stable_error_pct"] = m["http"]["error_rate_pct"]
    rec["crash_rollout_ok"] = T.apply(T.template(["crash"], {}, {}), 1)
    m = T.measure(LOAD)
    rec["crash_error_pct"] = m["http"]["error_rate_pct"]
    T.apply(T.template([], {}, {}), 1)
    rec["qualifies"] = bool(rec["stable_rollout_ok"] and rec["stable_serves"] and rec["stable_error_pct"] <= 1.0
                            and rec["crash_error_pct"] > 1.0)
    print("candidate", json.dumps(rec), flush=True)
    return rec


def scan(T, img: str) -> dict:
    rec = {"image": img}
    try:
        rec["critical_cves"] = T.critical_cves(img)
        rec["noncritical_cves"] = T.noncritical_cves(img)
    except Exception as exc:
        rec["error"] = str(exc)[:200]
    return rec


def rolls_and_serves(T, img: str, rec: dict) -> bool:
    rec["rollout_ok"] = T.apply(T.template(["vuln"], {"vuln": "X"}, {"X": img}), 1)
    rec["serves_http_200"] = serves(T)
    T.apply(T.template([], {}, {}), 1)
    return rec["rollout_ok"] and rec["serves_http_200"]


def calibrate(service: str, url: str) -> dict:
    T = tb(service, url)
    T.save_base()
    T.apply(T.template([], {}, {}), 1)
    ms = [T.measure(LOAD) for _ in range(3)]
    p95s = [m["http"]["latency_p95_ms"] for m in ms]
    thr = 2 * statistics.median(p95s)
    stable = T.base()["stable_image"]
    st = {"image": stable, "critical_cves": T.critical_cves(stable), "noncritical_cves": T.noncritical_cves(stable)}
    out = {"url": url, "healthy_p95_ms": p95s, "healthy_error_pct": [m["http"]["error_rate_pct"] for m in ms],
           "p95_threshold_ms": thr, "stable": st, "vuln_scans": [], "lowrisk_scans": [], "perf_scans": [], "images": {}}
    used = used_tags().get(service, set())
    tags = CFG["tags"][service]
    out["images"]["V1"] = None
    for tag in [t for t in tags if t not in used] + [t for t in tags if t in used]:
        if out["images"]["V1"]:
            break
        for reg in CFG["registries"]:
            rec = scan(T, f"{reg}/{service}:{tag}")
            out["vuln_scans"].append(rec)
            if "error" in rec:
                continue
            if rec["critical_cves"] > st["critical_cves"] and rolls_and_serves(T, rec["image"], rec):
                out["images"]["V1"] = rec["image"]
            break
    out["images"]["N"] = None
    for tag in tags:
        if out["images"]["N"]:
            break
        for reg in CFG["registries"]:
            rec = scan(T, f"{reg}/{service}:{tag}")
            out["lowrisk_scans"].append(rec)
            if "error" in rec:
                continue
            if (rec["critical_cves"] <= st["critical_cves"] and rec["noncritical_cves"] > st["noncritical_cves"]
                    and rolls_and_serves(T, rec["image"], rec)):
                out["images"]["N"] = rec["image"]
            break
    out["perf_cpu"] = None
    for cpu in PERF:
        T.apply(T.template(["perf"], {"perf_cpu": cpu}, {}), 1)
        m = T.measure(LOAD)
        rec = {"cpu": cpu, "p95_ms": m["http"]["latency_p95_ms"], "error_rate_pct": m["http"]["error_rate_pct"]}
        rec["violates"] = rec["p95_ms"] is None or rec["p95_ms"] > thr or rec["error_rate_pct"] > 1.0
        out["perf_scans"].append(rec)
        print(service, "perf", rec, flush=True)
        if rec["violates"]:
            out["perf_cpu"] = cpu
            break
    if out["perf_cpu"] is None:
        out["perf_cpu"], out["perf_note"] = PERF[-1], "no CPU level violated the threshold; 5m used"
    ok = T.apply(T.template(["crash"], {}, {}), 1)
    m = T.measure(LOAD)
    out["crash_check"] = {"rollout_ok": ok, "storefront_error_rate_pct": m["http"]["error_rate_pct"], "restarts": m["restarts"]}
    T.apply(T.template([], {}, {}), 1)
    print(service, json.dumps(out["images"]), out["perf_cpu"], out["crash_check"], flush=True)
    return out


def main() -> None:
    cands = [on_path(s, u) for s, u in CFG["candidates"]]
    chosen = next(((c["service"], c["url"]) for c in cands if c["qualifies"]), None)
    note = None
    if chosen is None:
        if CFG["fallback"] is None:
            raise SystemExit("no NEW candidate qualified and no fallback is defined; stop and report (PROTOCOL.md)")
        chosen, note = CFG["fallback"], "no candidate qualified; written fallback used"
    services = {"NEW": chosen[0], "ANCHOR": CFG["anchor"][0]}
    paths = {chosen[0]: chosen[1], CFG["anchor"][0]: CFG["anchor"][1]}
    res = {svc: calibrate(svc, url) for svc, url in paths.items()}
    cal = {"application": CFG["app"], "services": services, "new_service_note": note, "candidate_checks": cands,
           "urls": {s: CFG["base_url"] + u for s, u in paths.items()},
           "p95_threshold_ms": {s: r["p95_threshold_ms"] for s, r in res.items()},
           "perf_cpu": {s: r["perf_cpu"] for s, r in res.items()},
           "vuln_images": {f"{k}@{s}": v for s, r in res.items() for k, v in r["images"].items()},
           "study17_calibration": res}
    out = ROOT / CFG["dir"] / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(cal, indent=2))
    print(json.dumps({k: cal[k] for k in ("services", "urls", "p95_threshold_ms", "perf_cpu", "vuln_images")}, indent=2))


if __name__ == "__main__":
    main()
