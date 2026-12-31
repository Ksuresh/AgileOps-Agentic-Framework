"""Registered Study 19 boundary-condition replication (REGISTRATION.md §8): runs the frozen Study 17
boundary17.py (sha256 a912994f...) and residuals17.py (sha256 e06fd268...) unchanged except for the single
registered substitution of the data folder (DIRS -> outcome_study19/measure). Definitions: DEFINITIONS.md
sha256 7c1f7222... (unchanged). Outputs boundary19.json and residuals19.txt next to this file."""
import hashlib, io, sys, contextlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / "study17_results" / "exploratory"
B = (EXP / "boundary17.py").read_bytes(); R = (EXP / "residuals17.py").read_bytes()
D = (EXP / "DEFINITIONS.md").read_bytes()
assert hashlib.sha256(B).hexdigest().startswith("a912994f"), "boundary17.py changed"
assert hashlib.sha256(R).hexdigest().startswith("e06fd268"), "residuals17.py changed"
assert hashlib.sha256(D).hexdigest().startswith("7c1f7222"), "DEFINITIONS.md changed"
OLD = 'DIRS = ["outcome_study17a", "outcome_study17b"]'; NEW = 'DIRS = ["outcome_study19/measure"]'
src = B.decode(); assert src.count(OLD) == 1; src = src.replace(OLD, NEW)
g = {"__file__": str(HERE / "boundary19.py"), "__name__": "__main__"}
exec(compile(src, "boundary17.py[DIRS=outcome_study19/measure]", "exec"), g)
# residuals: same procedure (it re-execs the boundary source up to 'res = {')
rsrc = R.decode().replace("(Path(__file__).resolve().parent / 'boundary17.py').read_text()", "SRC19")
g2 = {"__file__": str(HERE / "residuals19.py"), "__name__": "__main__", "SRC19": src}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(rsrc, "residuals17.py[DIRS=outcome_study19/measure]", "exec"), g2)
(HERE / "residuals19.txt").write_text(buf.getvalue())
print("ok")
