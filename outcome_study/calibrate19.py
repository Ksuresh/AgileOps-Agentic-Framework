"""Study 19 calibration (OpenTelemetry Demo). No action outcome is measured.

Registered methodology: the frozen Study 17 calibration (outcome_study/calibrate17.py, imported and run UNCHANGED: NEW-service
rule, three 45 s healthy measurements, reliability threshold = 2 x median healthy p95 and errors > 1%, V1 and N image rules,
degradation levels 50m/30m/20m/10m/5m, crash check). Only the application configuration is supplied here, as for the two
Study 17 applications, plus the approved Study 19 adaptations:

  * application config (registration rev 2 section 3): anchor frontend "/", NEW candidates in the registered order
    cart, product-catalog (lexicographically smallest product id), currency; no written fallback (TrainTicket is the
    application-level fallback, not a service fallback);
  * Amendment S19-A2 (11:56 IST): NEW-service paths are the storefront API routes;
  * adaptation A1 (10:20 IST): memory request = memory limit where the chart sets only a limit;
  * image naming: the OpenTelemetry Demo publishes every service in one repository with "<version>-<service>" tags, so the
    frozen "<registry>/<service>:<tag>" image string is translated to "ghcr.io/open-telemetry/demo:<tag>-<service>" before
    scanning; tag lists are the 12 releases verified in the probe (3.1.0 ... 1.11.1), newest first;
  * storefront deployment and label key as recorded by the probe (frontend; opentelemetry.io/name).

Output: outcome_study19/calibration/calibration.json (same schema as Study 17).
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("APP", "OB")  # only to let the frozen module import; its CFG is replaced below
from outcome_study import calibrate17 as C17  # noqa: E402  (frozen; not edited)

BASE = "http://127.0.0.1:8080"
REPO = "ghcr.io/open-telemetry/demo"
TAGS = ["3.1.0", "3.0.0", "2.2.0", "2.1.3", "2.1.2", "2.1.1", "2.1.0", "2.0.2", "2.0.1", "2.0.0", "1.12.0", "1.11.1"]
API = {"cart": "/api/cart?sessionId=00000000-0000-0000-0000-000000000000&currencyCode=USD",
       "currency": "/api/currency"}
FRONT, LABEL_KEY = "frontend", "opentelemetry.io/name"


def product_api_path() -> str:
    """Deterministic product (registration rev 2): the lexicographically smallest id from the storefront product API."""
    with urllib.request.urlopen(BASE + "/api/products?currencyCode=USD", timeout=15) as r:
        ids = sorted({p["id"] for p in json.loads(r.read().decode()) if isinstance(p, dict) and p.get("id")})
    return f"/api/products/{ids[0]}?currencyCode=USD"


def config() -> dict:
    return {"dir": "outcome_study19", "app": "OpenTelemetry Demo", "base_url": BASE,
            "anchor": ("frontend", "/"),
            "candidates": [("cart", API["cart"]), ("product-catalog", product_api_path()), ("currency", API["currency"])],
            "fallback": None,
            "registries": ["OTEL"],
            "tags": {s: TAGS for s in ("frontend", "cart", "product-catalog", "currency")}}


def tb(service: str, url: str):
    os.environ.update({"TARGET_SERVICE": service, "SERVICE_URLS": json.dumps({service: C17.CFG["base_url"] + url}),
                       "FRONT_DEPLOY": FRONT, "LABEL_KEY": LABEL_KEY})
    from outcome_study import testbed as T
    importlib.reload(T)
    if os.environ.get("S19_MEMREQ_FROM_LIMIT"):  # adaptation A1
        T._mem = lambda res: ((res.get("requests") or {}).get("memory") or (res.get("limits") or {}).get("memory", "64Mi"),
                              (res.get("limits") or {}).get("memory", "128Mi"))
    return T


_frozen_scan = C17.scan


def scan(T, img: str) -> dict:
    """Translate the frozen '<registry>/<service>:<tag>' string to the OpenTelemetry Demo image name, then scan unchanged."""
    if img.startswith("OTEL/"):
        svc, tag = img[len("OTEL/"):].split(":", 1)
        img = f"{REPO}:{tag}-{svc}"
    return _frozen_scan(T, img)


def main() -> None:
    if not os.environ.get("S19_MEMREQ_FROM_LIMIT"):
        raise SystemExit("adaptation A1 is part of the approved Study 19 registration: set S19_MEMREQ_FROM_LIMIT=1")
    C17.CFG = config()
    C17.tb, C17.scan = tb, scan
    print("Study 19 calibration config:", json.dumps(C17.CFG), flush=True)
    C17.main()


if __name__ == "__main__":
    main()
