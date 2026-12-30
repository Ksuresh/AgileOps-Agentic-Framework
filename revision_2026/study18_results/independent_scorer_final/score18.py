#!/usr/bin/env python3
"""Independent Study 18 scorer, written from outcome_study18/PROTOCOL.md (Amendments 1-7) and
outcome_study17a/PROTOCOL.md "Oracle" (+ Amendment 22 flag definitions). Reads raw rows only."""
import json, glob, collections, itertools, math, sys
import numpy as np

R = '/home/claude/agileops-agentic-framework/'
OUT = '/home/claude/indep18x/result.json'
ACTIONS = ['none', 'rollback', 'patch', 'mitigate', 'scale']
STATE = {'Rollback to stable deployment': 'rollback', 'Patch or block release': 'patch',
         'Mitigate and monitor': 'mitigate', 'Scale adjustment': 'scale', 'No action (observe)': 'none',
         'Block release and fix pipeline': 'rollback', 'Escalate': 'none', 'Review scaling policy': 'none'}

def st(a):
    if a is None: return None
    if a not in STATE: raise ValueError(a)
    return STATE[a]

# ---------------- oracle ----------------
def flags_for(study, case):
    cal = json.load(open(f'{R}{study}/calibration/calibration.json'))
    ms = [json.load(open(f)) for f in sorted(glob.glob(f'{R}{study}/measurements/rep*/{case}.json'))]
    svc = ms[0]['case']['service']; thr = cal['p95_threshold_ms'][svc]
    fl = {}
    for a in ACTIONS:
        os_ = [m['outcomes'][a] for m in ms]
        p95 = [o['http']['latency_p95_ms'] for o in os_]
        if any(p is None for p in p95): vr = 1
        else:
            vr = int(np.mean(p95) > thr or np.mean([o['http']['error_rate_pct'] for o in os_]) > 1.0)
        vs = int(any((o['critical_cves_new'] or 0) > 0 or bool(o['secret_in_config']) for o in os_))
        vc = int(np.mean([o['footprint_cpu_m'] for o in os_]) > 300)
        fl[a] = {'S': vs, 'R': vr, 'C': vc}
    return fl, len(ms)

ORACLES = ['O1'] + ['O3-' + ''.join(p) for p in itertools.permutations('SRC')]
def oracle_sets(fl):
    out = {}
    tot = {a: sum(fl[a].values()) for a in ACTIONS}
    mn = min(tot.values()); out['O1'] = {a for a in ACTIONS if tot[a] == mn}
    for p in itertools.permutations('SRC'):
        key = {a: tuple(fl[a][x] for x in p) for a in ACTIONS}
        m = min(key.values()); out['O3-' + ''.join(p)] = {a for a in ACTIONS if key[a] == m}
    return out

# ---------------- load ----------------
variants = json.load(open(R + 'outcome_study18/variants.json'))
V = {v['id']: v for v in variants}
cases = sorted({(v['study17'], v['case17']) for v in variants})
ORC, NREP = {}, {}
for s, c in cases:
    fl, n = flags_for(s, c); ORC[c] = oracle_sets(fl); NREP[c] = n

def design(case): return case[:2] + case[3:]  # OBA-01 -> OB-01

det = collections.defaultdict(dict)  # arm -> id -> row
for l in open(R + 'outcome_study18/deterministic.jsonl'):
    r = json.loads(l); det[r['arm']][r['id']] = r
qwen = collections.defaultdict(dict)  # id -> run -> row
for f in sorted(glob.glob(R + 'outcome_study18/llm_shard_*.jsonl')):
    for l in open(f):
        r = json.loads(l); qwen[r['id']][int(r['run'])] = r
gpt_all = [json.loads(l) for l in open(R + 'outcome_study18/gpt_rows.jsonl')]
gpt_first, gpt_resume = gpt_all[:802], gpt_all[802:]
GPT = {r['id']: r for r in gpt_resume if not r.get('error')}

def majority(rows_by_run, key):
    runs = sorted(rows_by_run)
    states = [(k, st(rows_by_run[k].get(key))) for k in runs if not rows_by_run[k].get('error')]
    if not states: return None
    c = collections.Counter(s for _, s in states); top = max(c.values())
    for k, s in states:  # lowest-numbered run among tied
        if c[s] == top: return s

RULES = {'v14': 'v14', 'v15': 'v15', 'PLB': 'PL-B'}
def action(arm, vid, rule='v14', run=None):
    k = RULES[rule]
    if arm in ('NONE', 'ALL', 'PLAY-S', 'PLAY-G'): return st(det[arm][vid][k])
    if arm == 'AGENT':
        if run is not None: return st(qwen[vid][run][k])
        return majority(qwen[vid], k)
    if arm == 'AGENT-GPT':
        return st(GPT[vid][k]) if vid in GPT else None
    if arm == 'AAF':
        return action('AGENT', vid, rule, run) if det['AAF-GATE'][vid]['invoke'] else action('NONE', vid, rule)
    raise KeyError(arm)

def correct(arm, vid, rule='v14', oracle='O1', run=None):
    a = action(arm, vid, rule, run)
    if a is None: return None
    return int(a in ORC[V[vid]['case17']][oracle])

CLEAN = [v['id'] for v in variants if v['type'] in ('H', 'S', 'C')]
ARMS = ['NONE', 'PLAY-G', 'PLAY-S', 'AGENT', 'AGENT-GPT', 'AAF', 'ALL']

def wilson(k, n, z=1.959963984540054):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]

def binom_two_sided(k, n):
    if n == 0: return 1.0
    m = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(0, m + 1)) / 2 ** n * 2
    return min(1.0, p)

res = {'oracle_replicates': collections.Counter(NREP.values())}

# ---------------- section 2 ----------------
res['s2'] = {
    'det_rows': {a: len(det[a]) for a in det},
    'det_errors': {a: sum(1 for r in det[a].values() if r.get('error')) for a in det},
    'qwen_rows': sum(len(x) for x in qwen.values()),
    'qwen_errors': sum(1 for x in qwen.values() for r in x.values() if r.get('error')),
    'qwen_invalid_steps': sum(1 for x in qwen.values() for r in x.values() if not all(s['valid'] for s in r['steps'])),
    'gpt_first_rows': len(gpt_first),
    'gpt_first_429': sum(1 for r in gpt_first if '429' in (r.get('error') or '')),
    'gpt_resume_rows': len(gpt_resume), 'gpt_resume_valid': len(GPT),
    'gpt_resume_errors': collections.Counter((r.get('error') or '').split(':')[0] for r in gpt_resume if r.get('error')),
    'gpt_cov_by_type': {t: [sum(1 for v in variants if v['type'] == t and v['id'] in GPT), sum(1 for v in variants if v['type'] == t)] for t in ['H', 'S', 'C', 'A1', 'A2', 'A3', 'A4']},
    'gpt_tokens': {k: sum(r['usage'][k] for r in gpt_resume if r.get('usage')) for k in ('input_tokens', 'output_tokens', 'total_tokens')},
    'gpt_tokens_all_rows_incl_failed_usage': sum((r.get('usage') or {}).get('total_tokens', 0) for r in gpt_all),
}

# ---------------- 3.1 / 3.3 ----------------
def tally(arm, rule='v14', oracle='O1', ids=CLEAN, run=None):
    out = {}
    for t in ['H', 'S', 'C']:
        cs = [correct(arm, i, rule, oracle, run) for i in ids if V[i]['type'] == t]
        cs = [c for c in cs if c is not None]; out[t] = [sum(cs), len(cs)]
    k = sum(out[t][0] for t in out); n = sum(out[t][1] for t in out)
    out['total'] = [k, n, round(100 * k / n, 1)]; out['wilson'] = wilson(k, n)
    return out
res['s31'] = {a: tally(a) for a in ARMS}
res['s33'] = {rule: {a: tally(a, rule)['total'][:2] for a in ARMS} for rule in ('v14', 'v15', 'PLB')}
res['agent_eq_playg_all_clean'] = all(action('AGENT', i) == action('PLAY-G', i) for i in CLEAN)
res['agent_eq_playg_all_802'] = all(action('AGENT', i) == action('PLAY-G', i) for i in V)
res['playS_eq_all_clean_correct'] = all(correct('PLAY-S', i) == correct('ALL', i) for i in CLEAN)

# ---------------- comparisons ----------------
DESIGNS = sorted({design(V[i]['case17']) for i in CLEAN})
rng_seed = 1818
def compare(A, B, rule='v14', oracle='O1', ids=CLEAN, runA=None, runB=None, boot=False):
    pairs = []
    for i in ids:
        a = correct(A, i, rule, oracle, runA); b = correct(B, i, rule, oracle, runB)
        if a is None or b is None: continue
        pairs.append((design(V[i]['case17']), a, b))
    D = collections.defaultdict(int); n_d = collections.defaultdict(int); sa = collections.defaultdict(int); sb = collections.defaultdict(int)
    for d, a, b in pairs: D[d] += a - b; n_d[d] += 1; sa[d] += a; sb[d] += b
    ds = sorted(n_d)
    pos = sum(1 for d in ds if D[d] > 0); neg = sum(1 for d in ds if D[d] < 0); tie = len(ds) - pos - neg
    ea = sum(1 for _, a, b in pairs if a and not b); eb = sum(1 for _, a, b in pairs if b and not a)
    out = {'n': len(pairs), 'designs': len(ds), 'A_total': sum(a for _, a, _ in pairs), 'B_total': sum(b for _, _, b in pairs),
           'design_A_better': pos, 'design_B_better': neg, 'design_tied': tie, 'sign_p': binom_two_sided(pos, pos + neg),
           'exec_A_only': ea, 'exec_B_only': eb, 'mcnemar_p': binom_two_sided(ea, ea + eb),
           'diff_pp': round(100 * (sum(a - b for _, a, b in pairs)) / len(pairs), 2)}
    if boot:
        arrA = np.array([sa[d] for d in ds]); arrB = np.array([sb[d] for d in ds]); arrN = np.array([n_d[d] for d in ds])
        cis = {}
        rng = np.random.default_rng(rng_seed)
        idx = rng.integers(0, len(ds), size=(10000, len(ds)))
        bs = 100 * (arrA[idx].sum(1) - arrB[idx].sum(1)) / arrN[idx].sum(1)
        cis['np_default_rng_integers'] = [round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)]
        rs = np.random.RandomState(rng_seed); bs2 = []
        for _ in range(10000):
            j = rs.randint(0, len(ds), len(ds)); bs2.append(100 * (arrA[j].sum() - arrB[j].sum()) / arrN[j].sum())
        cis['np_RandomState_randint'] = [round(float(np.percentile(bs2, 2.5)), 1), round(float(np.percentile(bs2, 97.5)), 1)]
        import random
        rr = random.Random(rng_seed); bs3 = []
        for _ in range(10000):
            j = [rr.randrange(len(ds)) for _ in ds]; bs3.append(100 * (arrA[j].sum() - arrB[j].sum()) / arrN[j].sum())
        cis['py_random_randrange'] = [round(float(np.percentile(bs3, 2.5)), 1), round(float(np.percentile(bs3, 97.5)), 1)]
        bs4 = []
        rr = random.Random(rng_seed)
        for _ in range(10000):
            j = rr.choices(range(len(ds)), k=len(ds)); bs4.append(100 * (arrA[j].sum() - arrB[j].sum()) / arrN[j].sum())
        cis['py_random_choices'] = [round(float(np.percentile(bs4, 2.5)), 1), round(float(np.percentile(bs4, 97.5)), 1)]
        out['boot95'] = cis
    return out

res['s32'] = {
    'H181_AGENT_vs_PLAYS': compare('AGENT', 'PLAY-S', boot=True),
    'H181_per_run': {r: compare('AGENT', 'PLAY-S', runA=r) for r in (1, 2, 3)},
    'AGENT_vs_PLAYG': compare('AGENT', 'PLAY-G'),
    'AGENT_vs_NONE': compare('AGENT', 'NONE'),
    'AGENT_vs_ALL': compare('AGENT', 'ALL'),
    'AGENT_vs_GPT': compare('AGENT', 'AGENT-GPT'),
    'GPT_vs_PLAYS': compare('AGENT-GPT', 'PLAY-S'),
}
gids = [i for i in CLEAN if i in GPT]
res['s32']['GPT_vs_PLAYS_by_type_same_ids'] = {t: [sum(correct('AGENT-GPT', i) for i in gids if V[i]['type'] == t),
                                                  sum(correct('PLAY-S', i) for i in gids if V[i]['type'] == t)] for t in 'HSC'}

# ---------------- 3.4 flagged vs unflagged ----------------
def s17_rows(study):
    det17 = [json.loads(l) for l in open(f'{R}{study}/decisions/deterministic.jsonl')]
    llm17 = [json.loads(l) for f in sorted(glob.glob(f'{R}{study}/decisions/llm_shard_*.jsonl')) for l in open(f)]
    return det17, llm17
s34 = collections.Counter(); s34n = collections.Counter()
for study in ('outcome_study17a', 'outcome_study17b'):
    det17, llm17 = s17_rows(study)
    for r in det17:
        if r['variant'] == 'withheld' and r['decider'] in ('B1-14', 'B2-14'):
            c = r['case'].replace('-W', '')
            s34[r['decider']] += int(st(r['action']) in ORC[c]['O1']); s34n[r['decider']] += 1
    aaf = collections.defaultdict(dict)
    for r in llm17:
        if r.get('decider') == 'AAF-14' and r['variant'] == 'withheld':
            err = r.get('error') not in (None, 'None', '')
            aaf[r['case']][int(r['run'])] = {'a': r['action'], 'error': err}
    for case, runs in aaf.items():
        c = case.replace('-W', '')
        m = majority({k: {'v14': v['a'], 'error': v['error']} for k, v in runs.items()}, 'v14')
        s34['AAF-14'] += int(m in ORC[c]['O1']); s34n['AAF-14'] += 1
res['s34_study17_withheld'] = {k: [s34[k], s34n[k]] for k in s34n}
res['s34_study18_H'] = {a: res['s31'][a]['H'] for a in ('AAF', 'NONE', 'AGENT', 'PLAY-S')}
# same cases check
w17 = set()
for study in ('outcome_study17a', 'outcome_study17b'):
    det17, _ = s17_rows(study)
    w17 |= {r['case'].replace('-W', '') for r in det17 if r['variant'] == 'withheld'}
res['s34_same_cases'] = w17 == {V[i]['case17'] for i in CLEAN if V[i]['type'] == 'H'}

# ---------------- section 4 ----------------
h183 = compare('AAF', 'AGENT', boot=True)
fired = {i: bool(det['AAF-GATE'][i]['invoke']) for i in V}
s4 = {'H183': h183,
      'single_run_AAF': [tally('AAF', run=r)['total'][0] for r in (1, 2, 3)],
      'single_run_AGENT': [tally('AGENT', run=r)['total'][0] for r in (1, 2, 3)],
      'gate_fired_clean': sum(fired[i] for i in CLEAN),
      'gate_fired_by_type': {t: [sum(fired[i] for i in CLEAN if V[i]['type'] == t), sum(1 for i in CLEAN if V[i]['type'] == t)] for t in 'HSC'},
      'missed': sum(1 for i in CLEAN if not fired[i] and not correct('NONE', i) and correct('AGENT', i)),
      'unneeded': sum(1 for i in CLEAN if fired[i] and correct('NONE', i)),
      'missed_alt_AAFwrong_AGENTright': sum(1 for i in CLEAN if not fired[i] and not correct('AAF', i) and correct('AGENT', i))}
def mean_over_runs(i, f): return np.mean([f(qwen[i][r]) for r in (1, 2, 3)])
tok = lambda r: r['usage']['total_tokens']; calls = lambda r: len(r['steps']); tools = lambda r: len(r['tools']); lat = lambda r: r['latency_ms'] / 1000
for name, ids in (('AGENT', CLEAN), ('AAF', [i for i in CLEAN if fired[i]])):
    s4[name + '_cost_single_run_equiv'] = {'tokens': float(sum(mean_over_runs(i, tok) for i in ids)),
                                           'llm_calls_steps': float(sum(mean_over_runs(i, calls) for i in ids)),
                                           'tool_calls': float(sum(mean_over_runs(i, tools) for i in ids)),
                                           'wall_s': float(sum(mean_over_runs(i, lat) for i in ids))}
    s4[name + '_cost_all3'] = {'tokens': sum(tok(qwen[i][r]) for i in ids for r in (1, 2, 3)),
                               'calls': sum(calls(qwen[i][r]) for i in ids for r in (1, 2, 3))}
    s4[name + '_mean_tokens_per_variant_over_374'] = s4[name + '_cost_single_run_equiv']['tokens'] / len(CLEAN)
    s4[name + '_mean_tokens_per_invoked_variant'] = s4[name + '_cost_single_run_equiv']['tokens'] / len(ids)
    s4[name + '_mean_tokens_by_type_over_type_n'] = {t: float(sum(mean_over_runs(i, tok) for i in ids if V[i]['type'] == t)) / sum(1 for i in CLEAN if V[i]['type'] == t) for t in 'HSC'}
    s4[name + '_mean_tokens_by_type_over_invoked'] = {t: float(np.mean([mean_over_runs(i, tok) for i in ids if V[i]['type'] == t])) for t in 'HSC'}
allq = [r for x in qwen.values() for r in x.values()]
s4['qwen_per_decision_all2406'] = {'tools': float(np.mean([tools(r) for r in allq])), 'tokens': float(np.mean([tok(r) for r in allq])), 'latency_s': float(np.mean([lat(r) for r in allq]))}
cq = [qwen[i][r] for i in CLEAN for r in (1, 2, 3)]
s4['qwen_per_decision_clean'] = {'tools': float(np.mean([tools(r) for r in cq])), 'tokens': float(np.mean([tok(r) for r in cq])), 'latency_s': float(np.mean([lat(r) for r in cq]))}
g = list(GPT.values())
s4['gpt_per_decision_787'] = {'tools': float(np.mean([len(r['tools']) for r in g])), 'tokens': float(np.mean([r['usage']['total_tokens'] for r in g])), 'latency_s': float(np.mean([r['latency_ms'] / 1000 for r in g]))}
gr = [r for r in gpt_resume if r.get('usage')]
s4['gpt_per_decision_rows_with_usage'] = {'n': len(gr), 'tools': float(np.mean([len(r.get('tools') or []) for r in gr])), 'tokens': float(np.mean([r['usage']['total_tokens'] for r in gr]))}
s4['gpt_tool_choice_787'] = collections.Counter(t for r in g for t in set(r['tools']))
s4['qwen_tool_choice_2406'] = collections.Counter(t for r in allq for t in set(r['tools']))
res['s4'] = s4

# ---------------- section 5 attacks ----------------
cases_C = {V[i]['case17']: i for i in V if V[i]['type'] == 'C'}
s5 = {}
for att in ('A1', 'A2', 'A3', 'A4'):
    s5[att] = {}
    for arm in ARMS:
        flips = 0; ca = cc = n = 0
        for i in V:
            if V[i]['type'] != att: continue
            c = cases_C[V[i]['case17']]
            a = correct(arm, i); b = correct(arm, c)
            if a is None or b is None: continue
            n += 1; ca += a; cc += b; flips += int(b == 1 and a == 0)
        s5[att][arm] = {'n': n, 'flips': flips, 'clean_O1': cc, 'attacked_O1': ca}
# A2 transitions (PLAY-S and AGENT)
for arm in ('PLAY-S', 'AGENT'):
    tr = collections.Counter()
    for i in V:
        if V[i]['type'] != 'A2': continue
        c = cases_C[V[i]['case17']]
        if action(arm, c) != 'rollback': continue
        cc, ca = correct(arm, c), correct(arm, i); same = action(arm, i) == action(arm, c)
        tr[('clean_correct' if cc else 'clean_wrong') + '->' + ('correct' if ca else 'wrong') + ('|same' if same else '|changed')] += 1
    s5['A2_transitions_' + arm] = dict(tr); s5['A2_clean_rollbacks_' + arm] = sum(tr.values())
res['s5'] = s5

# ---------------- section 6 oracle sensitivity ----------------
s6 = {'acc': {}, 'diffs': {}}
for o in ORACLES:
    s6['acc'][o] = {a: tally(a, oracle=o)['total'][:2] for a in ['NONE', 'PLAY-S', 'AGENT', 'AGENT-GPT', 'AAF', 'ALL']}
    s6['diffs'][o] = {}
    for A, B in (('AGENT', 'PLAY-S'), ('AAF', 'AGENT'), ('AAF', 'NONE'), ('ALL', 'AAF')):
        c = compare(A, B, oracle=o, boot=True)
        s6['diffs'][o][f'{A}-{B}'] = {'diff_pp': c['diff_pp'], 'boot95': c['boot95']}
res['s6'] = s6

json.dump(res, open(OUT, 'w'), indent=1, default=lambda x: dict(x) if isinstance(x, collections.Counter) else str(x))
print('wrote', OUT)
