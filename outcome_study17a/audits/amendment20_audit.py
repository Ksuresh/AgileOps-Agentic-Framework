import json, glob, re, collections, os, sys
R = '/home/claude/agileops-agentic-framework/outcome_study17a'
cal = json.load(open(f'{R}/calibration/calibration.json'))

def mcores(v):
    v = str(v)
    return float(v[:-1]) if v.endswith('m') else float(v) * 1000

shard = {}
for f in glob.glob(f'{R}/ci_logs/outcomes_rep1_shard*.txt'):
    s = int(re.search(r'shard(\d+)', f).group(1))
    for cid in set(re.findall(r'OB[AN]-\d+', open(f).read())):
        assert cid not in shard, cid
        shard[cid] = s

def comp(action, case):
    cur, prev = list(case['current']), list(case['previous'])
    if action in ('none', 'scale', 'snapshot'): return cur
    if action == 'rollback': return prev
    if action == 'patch': return [m for m in cur if m not in {'vuln', 'secret', 'lowrisk'}]
    if action == 'mitigate': return [m for m in cur if m != 'perf'] + ['mitigated']

cases = {}
states = []  # dicts
mismatch = []
for f in sorted(glob.glob(f'{R}/measurements/rep1/*.json')):
    d = json.load(open(f)); c = d['case']; cases[c['id']] = c
    allst = [('snapshot', d['snapshot'])] + list(d['outcomes'].items())
    for a, s in allst:
        m = comp(a, c)
        rel = s.get('release')
        relset = set(rel.split(',')) if rel and rel != 'stable' else set()
        if relset != set(m): mismatch.append((c['id'], a, m, rel))
        w = s.get('warmup') or {}
        passed = bool(s['rollout_ok']) and w.get('ready') is True
        noncrash = 'crash' not in m
        fail = noncrash and ((not s['rollout_ok']) or w.get('ready') is False)
        states.append(dict(cid=c['id'], svc=c['service'], a=a, m=m, s=s, passed=passed, noncrash=noncrash, fail=fail, shard=shard[c['id']]))

print('cases', len(cases), 'states incl snapshot', len(states))
print('composition/release-field mismatches:', mismatch)
# odd: rollout ok but warmup empty, rollout fail but warmup present
odd = [(x['cid'], x['a'], x['s']['rollout_ok'], x['s']['warmup']) for x in states if (x['s']['rollout_ok'] and not x['s']['warmup']) or (not x['s']['rollout_ok'] and x['s']['warmup'])]
print('rollout/warmup inconsistencies:', odd)

out = [x for x in states if x['a'] != 'snapshot']
for label, pool in (('outcomes only', out), ('outcomes+snapshot', states)):
    fl = [x for x in pool if x['fail']]
    fc = sorted({x['cid'] for x in fl})
    print(f'[{label}] flagged states {len(fl)}; cases {len(fc)}/84 = {100*len(fc)/84:.1f}%')
    print('  by type: rollout-fail', sum(not x['s']['rollout_ok'] for x in fl), ' warmup ready=False', sum(x['s']['rollout_ok'] and x['s']['warmup'].get('ready') is False for x in fl))
fl = [x for x in out if x['fail']]
flc = sorted({x['cid'] for x in fl})
print('flagged cases:', flc)
print('by service:', collections.Counter(x['svc'] for x in fl), 'perf in comp:', sum('perf' in x['m'] for x in fl))
snapfl = [x['cid'] for x in states if x['a']=='snapshot' and x['fail']]
print('flagged snapshots:', len(snapfl), 'cases not already flagged via outcomes:', sorted(set(snapfl)-set(flc)))

# criteria
print('\n=== criteria a-d on', len(fl), 'flagged outcome states ===')
res = collections.Counter(); fails = []
for x in fl:
    svc = x['svc']; s = x['s']
    pscans = cal['study17_calibration'][svc].get('perf_scans', [])
    a = 'perf' in x['m'] and any(p.get('violates') for p in pscans)
    pc = mcores(cal['perf_cpu'][svc])
    b = s['cpu_request_m'] == pc and s['cpu_limit_m'] == pc
    h = s['http']
    c = h['requests'] > 0 and h['successes'] + h['failures'] == h['requests']
    same = [y for y in out if y['cid'] == x['cid'] and y is not x and y['passed']]
    same_snap = [y for y in states if y['cid'] == x['cid'] and y is not x and y['passed']]
    other = [y for y in out if y['shard'] == x['shard'] and y['cid'] != x['cid'] and y['passed']]
    d1, d1s, d2 = bool(same), bool(same_snap), bool(other)
    res['a'] += a; res['b'] += b; res['c'] += c; res['d1'] += d1; res['d1_incl_snapshot'] += d1s; res['d2only'] += (not d1 and d2); res['d_any'] += (d1 or d2)
    x.update(A=a, B=b, C=c, D1=d1, D2=d2)
    if not (a and b and c and (d1 or d2)): fails.append((x['cid'], x['a'], a, b, c, d1, d2))
print(dict(res)); print('failing a criterion:', fails)
pc_cases = collections.defaultdict(set)
for x in fl: pc_cases[x['cid']].add('d1' if x['D1'] else 'd2')
print('case-level d: d1 cases', sum('d1' in v and 'd2' not in v for v in pc_cases.values()), 'mixed', [k for k,v in pc_cases.items() if len(v)>1], 'd2-only', [k for k,v in pc_cases.items() if v=={'d2'}])
for k, v in pc_cases.items():
    if 'd2' in v:
        mates = sorted({y['cid'] for y in out if y['shard']==shard[k] and y['cid']!=k and y['passed']})
        print('  d2 case', k, 'shard', shard[k], 'passing shard-mates', mates, 'states of case:', [(y['a'], y['m']) for y in states if y['cid']==k])

# symptoms
print('\n=== cartservice perf states (non-crash, outcomes) ===')
cp = [x for x in out if x['svc']=='cartservice' and 'perf' in x['m'] and x['noncrash']]
def summ(g, name):
    if not g: print(name, 0); return
    er = [x['s']['http']['error_rate_pct'] for x in g]; rq = [x['s']['http']['requests'] for x in g]
    p95 = [x['s']['http']['latency_p95_ms'] for x in g]; rs = [x['s']['restarts'] for x in g]
    print(f"{name}: n={len(g)} restarts>0={sum(r>0 for r in rs)} restarts[{min(rs)},{max(rs)}] err[{min(er):.3f},{max(er):.3f}] req[{min(rq)},{max(rq)}] p95[{min(p95):.0f},{max(p95):.0f}]")
summ(cp, 'all')
summ([x for x in cp if x['fail']], 'flagged'); summ([x for x in cp if not x['fail']], 'unflagged')
full = [x for x in cp if x['s']['http']['error_rate_pct'] >= 99.5]
summ(full, '~100% errors (>=99.5)')
summ([x for x in full if x['fail']], '  ~100% & flagged'); summ([x for x in full if not x['fail']], '  ~100% & unflagged')
part = [x for x in cp if x['s']['http']['error_rate_pct'] < 99.5 and not x['passed']]
summ(part, 'partial, failed warm-up/rollout')
summ([x for x in cp if x['passed']], 'passed warm-up')
other = [x for x in cp if x not in full and x not in part and not x['passed']]
print('unclassified:', len(other))
print('flagged-state warm-up types:', collections.Counter((x['s']['rollout_ok'], x['s']['warmup'].get('ready')) for x in cp if x['fail']))
print('error rate of each ~100% state min:', min(x['s']['http']['error_rate_pct'] for x in full))
print('error dist of cp:', sorted(round(x['s']['http']['error_rate_pct'],2) for x in cp))
# snapshots too
cps = [x for x in states if x['a']=='snapshot' and x['svc']=='cartservice' and 'perf' in x['m'] and x['noncrash']]
summ(cps, 'snapshots carrying perf (cart)')
print('\n=== controls ===')
for name, g in (('cart nonperf noncrash', [x for x in out if x['svc']=='cartservice' and 'perf' not in x['m'] and x['noncrash']]),
                ('frontend noncrash', [x for x in out if x['svc']=='frontend' and x['noncrash']]),
                ('frontend perf noncrash', [x for x in out if x['svc']=='frontend' and 'perf' in x['m'] and x['noncrash']]),
                ('crash states', [x for x in out if not x['noncrash']])):
    print(name, 'total', len(g), 'flagged', sum(x['fail'] for x in g), 'rollout fail', sum(not x['s']['rollout_ok'] for x in g), 'ready False', sum(x['s']['warmup'].get('ready') is False for x in g))
# frontend perf cpu
print('frontend perf states cpu:', collections.Counter((x['s']['cpu_request_m'], x['s']['cpu_limit_m']) for x in out if x['svc']=='frontend' and 'perf' in x['m']))
print('cart perf states cpu:', collections.Counter((x['s']['cpu_request_m'], x['s']['cpu_limit_m']) for x in cp))
print('non-perf states with 50/50 cpu:', [(x['cid'],x['a']) for x in out if 'perf' not in x['m'] and x['s']['cpu_limit_m']==50])

# Safeguard B
print('\n=== Safeguard B: subset CP ===')
CP = sorted({x['cid'] for x in out if x['svc']=='cartservice' and 'perf' in x['m'] and x['noncrash']})
print('CP via measured outcome states:', len(CP))
CPdesign = sorted(cid for cid, c in cases.items() if c['service']=='cartservice' and any(('perf' in comp(a,c)) and 'crash' not in comp(a,c) for a in ('none','rollback','patch','mitigate','scale')))
print('CP via derived compositions (same):', len(CPdesign), CP==CPdesign)
alt1 = sorted(cid for cid,c in cases.items() if c['service']=='cartservice' and ('perf' in c['current'] or 'perf' in c['previous']))
print('alt: cart cases with perf in current or previous (any crash):', len(alt1))
alt2 = sorted(cid for cid,c in cases.items() if c['service']=='cartservice' and 'perf' in c['current'] and 'crash' not in c['current'])
print('alt: cart cases with perf in current & no crash in current:', len(alt2))
print('cart cases total', sum(c['service']=='cartservice' for c in cases.values()))
print('CP list', CP)
print('CP cases with any flagged state', len(set(CP)&set(flc)), 'flagged cases outside CP', sorted(set(flc)-set(CP)))
json.dump({'flagged': [(x['cid'], x['a']) for x in fl], 'CP': CP}, open('/tmp/audit20/mine.json','w'), indent=0)
