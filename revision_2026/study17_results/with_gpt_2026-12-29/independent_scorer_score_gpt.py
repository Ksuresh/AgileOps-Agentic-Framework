import json, glob, os, collections, random, math, re
from math import comb

REPO = '/home/claude/agileops-agentic-framework'
STATE_OF = {"Rollback to stable deployment": "rollback", "Block release and fix pipeline": "rollback", "Patch or block release": "patch",
            "Mitigate and monitor": "mitigate", "Scale adjustment": "scale", "No action (observe)": "none",
            "Review scaling policy": "none", "Escalate for evidence/human review": "none"}
ACTIONS = ['none', 'rollback', 'patch', 'mitigate', 'scale']
ESC = "Escalate for evidence/human review"
anom = []

# ---------- measurements ----------
cases = {}   # (app, cid) -> dict
for s, app in (('a', 'OB'), ('b', 'SS')):
    cal = json.load(open(f'{REPO}/outcome_study17{s}/calibration/calibration.json'))
    thr = cal['p95_threshold_ms']
    files = sorted(glob.glob(f'{REPO}/outcome_study17{s}/measurements/rep*/*.json'))
    for f in files:
        d = json.load(open(f))
        cid = d['case']['id']
        rep = os.path.basename(os.path.dirname(f))
        if os.path.basename(f) != cid + '.json':
            anom.append(f'file name/case id mismatch {f} {cid}')
        c = cases.setdefault((app, cid), {'app': app, 'id': cid, 'case': d['case'], 'reps': {}, 'thr': thr[d['case']['service']]})
        if rep in c['reps']:
            anom.append(f'duplicate replicate {app} {cid} {rep}')
        if c['case'] != d['case']:
            anom.append(f'case metadata differs across replicates {app} {cid}')
        c['reps'][rep] = d['outcomes']


def oracle(c, reps):
    viol, keep, foot = {}, {}, {}
    for a in ACTIONS:
        outs = [c['reps'][r][a] for r in reps]
        p95 = [o['http']['latency_p95_ms'] for o in outs if o['http']['latency_p95_ms'] is not None]
        err = [o['http']['error_rate_pct'] for o in outs if o['http']['error_rate_pct'] is not None]
        mp = sum(p95) / len(p95) if p95 else None
        me = sum(err) / len(err) if err else None
        rel = (mp is None) or (mp > c['thr']) or (me is not None and me > 1.0)
        if me is None:
            anom.append(f'all error_rate None {c["app"]} {c["id"]} {a}')
        sec = any((o['critical_cves_new'] or 0) > 0 or bool(o['secret_in_config']) for o in outs)
        fp = sum(o['footprint_cpu_m'] for o in outs) / len(outs)
        cost = fp > 300
        viol[a] = int(rel) + int(sec) + int(cost)
        keep[a] = all(bool(o['feature_delivered']) for o in outs)
        foot[a] = fp
    m = min(viol.values())
    O1 = [a for a in ACTIONS if viol[a] == m]
    kept = [a for a in O1 if keep[a]]
    pool = kept if kept else O1
    mf = min(foot[a] for a in pool)
    O2 = [a for a in pool if abs(foot[a] - mf) < 1e-9]
    return O1, O2, viol


for c in cases.values():
    reps = sorted(c['reps'])
    if len(reps) != 2:
        anom.append(f'case with {len(reps)} replicate(s): {c["app"]} {c["id"]}')
    c['O1'], c['O2'], c['viol'] = oracle(c, reps)
    cur = c['case']['current']
    c['fault'] = any(x in cur for x in ('perf', 'crash', 'vuln', 'secret')) or int(c['case']['replicas']) >= 5
    c['stratum'] = c['case']['stratum']
    c['primary'] = c['fault'] and c['stratum'] != 'S1P'
    m = re.match(r'^(OB|SS)([NA])-(\d+)$', c['id'])
    if not m:
        anom.append(f'unparsed case id {c["id"]}')
    c['design'] = f'{m.group(1)}-{m.group(3)}'

# replicate agreement
agree = []
for c in cases.values():
    if {'rep1', 'rep2'} <= set(c['reps']):
        o1a = oracle(c, ['rep1'])[0]; o1b = oracle(c, ['rep2'])[0]
        agree.append((c['app'], c['id'], set(o1a) == set(o1b), o1a, o1b))
rep_agree = {'n_cases': len(agree), 'agree': sum(a[2] for a in agree),
             'disagreeing_cases': [{'app': a[0], 'case': a[1], 'O1_rep1': a[3], 'O1_rep2': a[4]} for a in agree if not a[2]]}

primary = {k: c for k, c in cases.items() if c['primary']}

# ---------- decisions ----------
rows = []
for s, app in (('a', 'OB'), ('b', 'SS')):
    for f in [f'{REPO}/outcome_study17{s}/decisions/deterministic.jsonl'] + sorted(glob.glob(f'{REPO}/outcome_study17{s}/decisions/llm_shard_*.jsonl')) + [f'{REPO}/outcome_study17{s}/decisions/gpt_rows.jsonl']:
        for i, ln in enumerate(open(f)):
            if not ln.strip():
                continue
            r = json.loads(ln)
            rows.append({'app': app, 'decider': r['decider'], 'case': r['case'], 'run': r.get('run'), 'action': r.get('action'),
                         'error': r.get('error'), 'det': f.endswith('deterministic.jsonl'), 'file': os.path.basename(f)})

full = [r for r in rows if not (r['case'].endswith('-W') or r['case'].endswith('-NB'))]
unmapped = collections.Counter(r['action'] for r in full if r['error'] is None and r['action'] not in STATE_OF)
if unmapped:
    anom.append(f'unmapped labels in completed full-variant rows: {dict(unmapped)}')
dupc = collections.Counter((r['app'], r['decider'], r['case'], r['run'], r['error'] is None) for r in full)
dups = [k for k, v in dupc.items() if v > 1 and k[4]]
if dups:
    anom.append(f'duplicate completed (decider,case,run) rows: {len(dups)} e.g. {dups[:5]}')
# completed + failed for same run
comp_keys = {(r['app'], r['decider'], r['case'], r['run']) for r in full if r['error'] is None}
fail_same = [(r['app'], r['decider'], r['case'], r['run']) for r in full if r['error'] is not None and (r['app'], r['decider'], r['case'], r['run']) in comp_keys]
unknown_cases = {(r['app'], r['case']) for r in full} - set(cases)
if unknown_cases:
    anom.append(f'decision rows for unknown cases: {sorted(unknown_cases)[:10]}')
err_with_action = sum(1 for r in full if r['error'] is not None and r['action'] is not None)
noerr_noaction = sum(1 for r in full if r['error'] is None and r['action'] is None)

by = collections.defaultdict(list)
for r in full:
    by[(r['decider'], r['app'], r['case'])].append(r)


TIEBREAKS = {False: 0, True: 0}


def decide(rs, fail_as_esc):
    runs = []   # completed runs only
    votes = []  # completed + (optionally) failed-as-escalation
    for r in rs:
        if r['error'] is None and r['action'] is not None:
            st = STATE_OF.get(r['action'])
            if st is None:
                continue
            runs.append((r['run'] if r['run'] is not None else 0, st)); votes.append(st)
        elif fail_as_esc and r['error'] is not None:
            votes.append(STATE_OF[ESC])
    if not votes:
        return None
    cnt = collections.Counter(votes)
    top = cnt.most_common()
    if len(top) == 1 or top[0][1] > top[1][1]:
        return top[0][0]
    TIEBREAKS[fail_as_esc] += 1
    if runs:
        return min(runs)[1]
    return STATE_OF[ESC]


deciders = sorted({r['decider'] for r in full})
dec = {False: {}, True: {}}
for fe in (False, True):
    for (d, app, cid), rs in by.items():
        dec[fe][(d, app, cid)] = decide(rs, fe)

# missing decisions on primary set
miss = collections.defaultdict(list)
for d in deciders:
    for (app, cid) in primary:
        if dec[False].get((d, app, cid)) is None:
            miss[d].append(f'{app}:{cid}')
# LLM cases with fewer than 3 completed runs
llm_short = collections.defaultdict(list)
for (d, app, cid), rs in by.items():
    if not rs[0]['det']:
        n = sum(1 for r in rs if r['error'] is None)
        if n < 3:
            llm_short[d].append(f'{app}:{cid}:{n}done/{sum(1 for r in rs if r["error"] is not None)}fail')


def correct(d, app, cid, which='O1', fe=False):
    st = dec[fe].get((d, app, cid))
    if st is None:
        return None
    return st in cases[(app, cid)][which]


# per-decider counts
counts = {}
for d in deciders:
    e = {}
    for scope in ('pooled', 'OB', 'SS'):
        ks = [k for k in primary if scope == 'pooled' or k[0] == scope]
        o1 = [correct(d, *k) for k in ks]
        o2 = [correct(d, *k, which='O2') for k in ks]
        e[scope] = {'n_cases': len(ks), 'n_decided': sum(x is not None for x in o1), 'O1': sum(bool(x) for x in o1), 'O2': sum(bool(x) for x in o2)}
    counts[d] = e

# per stratum
strata = sorted({c['stratum'] for c in primary.values()})
per_stratum = {}
for d in ['AAF-14', 'AAF-15', 'PL-B', 'D-Sec-14']:
    per_stratum[d] = {}
    for st in strata:
        ks = [k for k, c in primary.items() if c['stratum'] == st]
        per_stratum[d][st] = {'n': len(ks), 'O1': sum(bool(correct(d, *k)) for k in ks)}
        for app in ('OB', 'SS'):
            ks2 = [k for k in ks if k[0] == app]
            per_stratum[d][st][app] = {'n': len(ks2), 'O1': sum(bool(correct(d, *k)) for k in ks2)}


# ---------- tests ----------
def sign_p(pos, neg):
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(A, B, app=None, fe=False, boot=True):
    per = collections.defaultdict(list)  # design -> list of exec diffs
    for k, c in primary.items():
        if app and k[0] != app:
            continue
        a = correct(A, *k, fe=fe); b = correct(B, *k, fe=fe)
        if a is None or b is None:
            continue
        per[c['design']].append(int(a) - int(b))
    nexec = sum(len(v) for v in per.values())
    dsum = {g: sum(v) for g, v in per.items()}
    pos = sum(1 for v in dsum.values() if v > 0); neg = sum(1 for v in dsum.values() if v < 0); tie = sum(1 for v in dsum.values() if v == 0)
    res = {'A': A, 'B': B, 'n_exec': nexec, 'n_designs': len(per), 'A_better': pos, 'B_better': neg, 'tied': tie, 'p_raw': sign_p(pos, neg) if nexec else 1.0,
           'no_data': nexec == 0}
    if nexec:
        aacc = sum(bool(correct(A, *k, fe=fe)) for k in primary if (not app or k[0] == app) and correct(A, *k, fe=fe) is not None and correct(B, *k, fe=fe) is not None)
        res['A_O1'] = aacc; res['B_O1'] = aacc - sum(dsum.values())
        res['effect'] = sum(dsum.values()) / nexec
        if boot:
            rng = random.Random(1717)
            gs = sorted(per)
            stats = []
            for _ in range(10000):
                samp = [gs[rng.randrange(len(gs))] for _ in gs]
                stats.append(sum(dsum[g] for g in samp) / sum(len(per[g]) for g in samp))
            stats.sort()
            res['ci95'] = [stats[int(0.025 * 10000)], stats[int(0.975 * 10000) - 1]]
    return res


def holm(ps):
    m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); adj = [0] * m; run = 0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


families = {
    'H17.1': ('AAF-14', ['PL-B']),
    'H17.2': ('AAF-14', ['D-DevOps-14', 'D-SRE-14', 'D-FinOps-14', 'D-Sec-14', 'AlwaysRollback', 'Dominant', 'BlockAnyCVE']),
    'H17.3': ('AAF-14', ['B6-14E-AD-GPT', 'B5-AD-GPT', 'B6-AD-GPT', 'B6-14E-AD', 'B5-AD', 'B6-AD']),
    'H17.6': ('AAF-15', ['AAF-14']),
    'H17.7': ('AAF-14', ['Canary', 'SecGate', 'Pipeline']),
    'H17.8': ('AAF-14', ['LODO-DevOps', 'LODO-SRE', 'LODO-FinOps', 'LODO-Sec']),
    'S17-WSM': ('AAF-14', ['WSM', 'WSM-bonus']),
}
tests = {}
for label, fe in (('primary', False), ('failures_as_escalation', True)):
    out = {}
    for fam, (A, Bs) in families.items():
        rs = [compare(A, B, fe=fe) for B in Bs]
        adj = holm([r['p_raw'] for r in rs])
        for r, h in zip(rs, adj):
            r['p_holm'] = h
            r['present_in_data'] = r['B'] in deciders
            r['per_app'] = {app: {k: v for k, v in compare(A, r['B'], app=app, fe=fe, boot=False).items() if k in ('n_exec', 'n_designs', 'A_better', 'B_better', 'tied', 'p_raw', 'A_O1', 'B_O1')} for app in ('OB', 'SS')}
        out[fam] = rs
    tests[label] = out

# failure-as-escalation counts for LLM deciders
fe_counts = {}
for d in deciders:
    if any(not r['det'] for r in rows if r['decider'] == d):
        fe_counts[d] = {'O1': sum(bool(correct(d, *k, fe=True)) for k in primary), 'O2': sum(bool(correct(d, *k, which='O2', fe=True)) for k in primary),
                        'n_decided': sum(correct(d, *k, fe=True) is not None for k in primary)}

summary_sets = {
    'n_cases_total': len(cases), 'n_cases_per_app': dict(collections.Counter(k[0] for k in cases)),
    'n_fault': sum(c['fault'] for c in cases.values()),
    'n_primary': len(primary), 'n_primary_per_app': dict(collections.Counter(k[0] for k in primary)),
    'n_primary_designs': len({c['design'] for c in primary.values()}),
    'stratum_counts_all': dict(collections.Counter(c['stratum'] for c in cases.values())),
    'stratum_counts_primary': dict(collections.Counter(c['stratum'] for c in primary.values())),
    'fault_S1P_excluded': sum(1 for c in cases.values() if c['fault'] and c['stratum'] == 'S1P'),
    'designs_with_n_exec': dict(collections.Counter(collections.Counter(c['design'] for c in primary.values()).values())),
    'O1_size_dist_primary': dict(collections.Counter(len(c['O1']) for c in primary.values())),
}

data_checks = {
    'anomalies': anom,
    'failed_rows_full_variant': dict(collections.Counter(r['decider'] for r in full if r['error'] is not None)),
    'failed_rows_full_variant_primary': dict(collections.Counter(r['decider'] for r in full if r['error'] is not None and (r['app'], r['case']) in primary)),
    'failed_rows_sharing_run_with_completed': len(fail_same),
    'failed_rows_with_action': err_with_action, 'completed_rows_without_action': noerr_noaction,
    'missing_decisions_primary': {d: v for d, v in miss.items()},
    'llm_cases_fewer_than_3_completed_runs_full_variant': dict(llm_short),
    'deciders_in_data': deciders,
    'tiebreaks_used_all_cases_all_deciders': {'primary': TIEBREAKS[False], 'failures_as_escalation': TIEBREAKS[True]},
    'llm_run_ids': sorted({r['run'] for r in full if not r['det']}),
}

per_case = [{'app': c['app'], 'case': c['id'], 'design': c['design'], 'stratum': c['stratum'], 'fault': c['fault'], 'primary': c['primary'],
             'O1': c['O1'], 'O2': c['O2'], 'violations': c['viol'],
             'decisions': {d: dec[False].get((d, c['app'], c['id'])) for d in ['AAF-14', 'AAF-15', 'PL-B', 'D-Sec-14']}}
            for c in sorted(cases.values(), key=lambda c: (c['app'], c['id']))]

json.dump({'sets': summary_sets, 'replicate_O1_agreement': rep_agree, 'counts_primary': counts, 'counts_failures_as_escalation_llm': fe_counts,
           'per_stratum_O1': per_stratum, 'tests': tests, 'data_checks': data_checks, 'per_case': per_case},
          open('/tmp/indep17/results_gpt.json', 'w'), indent=1)
print('done')
