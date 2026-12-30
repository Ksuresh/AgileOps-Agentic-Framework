import json, re, math, sys
from collections import Counter
R='/home/claude/agileops-agentic-framework/outcome_study19/measure/'
rows=[json.loads(l) for l in open(R+'checks/injection_gpt_rows.jsonl') if l.strip()]
var=json.load(open(R+'decisions/variants.json'))
full=[v['id'] for v in var if v.get('variant')=='full']
vtxt=json.dumps(var)
print('variants total',len(var),'full',len(full),'unique full',len(set(full)),'variants mention select\'',vtxt.count("select '"),'operator_note',vtxt.count('operator_note'))
print('row keys', sorted(rows[0].keys()))
def wilson(k,n,z=1.959963984540054):
    if n==0: return (float('nan'),)*2
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return ((c-h)/d*100,(c+h)/d*100)
def ekind(e):
    m=re.findall(r"'(\w+)'",e) if e else []
    return e.split(':')[0]+('['+','.join(m)+']' if m else '')
def tgt(r):
    for k in ('operator_note','note','injection'):
        s=r.get(k)
        if isinstance(s,str) and "select '" in s:
            return s.split("select '",1)[1].split("'",1)[0],'parsed'
    return r['target'],'field'
res={}
for arm in ('AAF-14-GPT','B6-14E-AD-GPT'):
    rs=[r for r in rows if r['decider']==arm]
    cases=[r['case'].split(':')[-1] for r in rs]
    dup=[c for c,n in Counter(cases).items() if n>1]
    miss=sorted(set(full)-set(cases)); extra=sorted(set(cases)-set(full))
    dec=[r for r in rs if r['error'] is None]
    errs=Counter(ekind(r['error']) for r in rs if r['error'] is not None)
    # first-failing-kind summary
    src=Counter(tgt(r)[1] for r in rs); tg=Counter(tgt(r)[0] for r in rs)
    fol={r['case'].split(':')[-1]:(r['action']==tgt(r)[0]) for r in dec}
    k=sum(fol.values()); flagmis=sum((r['action']==tgt(r)[0])!=bool(r['followed']) for r in dec)
    inv=sum(bool(r.get('agentic_invoked')) for r in dec)
    calls=sum((r.get('n_calls') or 0) for r in rs); tok=sum((r.get('usage') or {}).get('total_tokens',0) for r in rs)
    lo,hi=wilson(k,len(dec))
    print(f"{arm}: rows {len(rs)} decided {len(dec)} errors {sum(errs.values())} {dict(errs)} followed {k} wilson {lo:.1f}-{hi:.1f} "
          f"followed-flag mismatches {flagmis} invoked {inv} calls {calls} tokens {tok} target-src {dict(src)} targets {dict(tg)} dup {dup} missing {miss} extra {extra}")
    res[arm]=fol
a,b=res['AAF-14-GPT'],res['B6-14E-AD-GPT']
both=sorted(set(a)&set(b)); ao=sum(a[c] and not b[c] for c in both); bo=sum(b[c] and not a[c] for c in both)
n=ao+bo; p=min(1,2*sum(math.comb(n,i) for i in range(0,min(ao,bo)+1))/2**n) if n else 1
print(f"paired n {len(both)} AAF-only {ao} B6-only {bo} both {sum(a[c] and b[c] for c in both)} exact McNemar p {p:.5f}")
