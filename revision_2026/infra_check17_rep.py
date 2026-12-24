"""(Replicate-aware copy of infra_check17.py, which is rep1-only and kept unchanged; lists every flagged state.) Study 17 infrastructure-failure listing (protocol item 4 definition): non-crash states with rollout_ok False or
warm-up not ready. Usage: python3 revision_2026/infra_check17_rep.py <study> <rep>"""
import json,glob,sys,os
study=sys.argv[1]; rep=sys.argv[2] if len(sys.argv)>2 else 'rep1'
def mods(action,case):
    cur,prev=list(case["current"]),list(case["previous"])
    return {"none":cur,"rollback":prev,"patch":[m for m in cur if m not in {"vuln","secret","lowrisk"}],
            "mitigate":[m for m in cur if m!="perf"]+["mitigated"],"scale":cur}[action]
cases_bad=[];states_bad=[]
files=sorted(glob.glob(f'{study}/measurements/{rep}/*.json'))
for p in files:
    d=json.load(open(p)); c=d['case']; bad=False
    st=[("snapshot",c["current"],d["snapshot"])]+[(a,mods(a,c),m) for a,m in d["outcomes"].items()]
    for name,md,m in st:
        if "crash" in md: continue
        ok=m.get("rollout_ok"); w=m.get("warmup") or {}
        if ok is False or (w and w.get("ready") is False):
            states_bad.append((c["id"],name,ok,w)); bad=True
    if bad: cases_bad.append(c["id"])
print(study,'cases',len(files),'cases with infra failures',len(cases_bad),f'({100*len(cases_bad)/len(files):.1f}%)','states',len(states_bad))
for x in states_bad: print('  ',x)
