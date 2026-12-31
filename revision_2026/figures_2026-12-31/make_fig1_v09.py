# Figure 1 v0.9: same content as v0.8, re-laid out for legibility at 6.3 in print width (min font ~8 pt).
W=900
X=[25,325,625]; BW=250; BH=96
R=[70,196,322,448,574]
def box(c,r,cls,lines,pill=None,h=BH):
    x,y=X[c],R[r]; o=[f'<rect x="{x}" y="{y}" width="{BW}" height="{h}" rx="8" class="{cls}"/>']
    ty=y+24
    if pill: o.append(f'<text x="{x+12}" y="{ty}" class="p {cls}t">{pill}</text>'); ty+=22
    for k,(t,s) in enumerate(lines):
        o.append(f'<text x="{x+12}" y="{ty}" class="{"t" if t else "s"}">{s}</text>'); ty+=21 if t else 19
    return '\n'.join(o)
def arr(x1,y1,x2,y2,lab=None,lx=0,ly=0):
    s=f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="ln" marker-end="url(#a)"/>'
    if lab: s+=f'<text x="{(x1+x2)/2+lx}" y="{(y1+y2)/2+ly}" class="s">{lab}</text>'
    return s
mid=lambda c:X[c]+BW/2
out=[]
out.append('<text x="25" y="40" class="cap">(a) AAF decision support, as evaluated</text>')
out.append('<text x="25" y="60" class="s">recommends only; never changes infrastructure</text>')
out.append(box(0,0,'det',[(1,'Evidence'),(0,'four domains; each value'),(0,'with status and source')]))
out.append(box(0,1,'det',[(1,'Domain assessment'),(0,'four deterministic modules')]))
out.append(box(0,2,'det',[(1,'Sufficiency check'),(0,'evidence missing or'),(0,'actions competing?')]))
out.append(box(1,2,'llm',[(1,'Bounded investigation'),(0,'LLM, read-only tools;'),(0,'returns evidence only')],pill='Pillar 2'))
out.append(box(1,3,'det',[(1,'Normalisation and'),(1,'provenance check'),(0,'deterministic')]))
out.append(box(0,3,'det',[(1,'Arbitration rules'),(0,'cross-domain priorities;'),(0,'versioned (v1.4, v1.5)')],pill='Pillar 1'))
out.append(box(0,4,'det',[(1,'Frozen recommendation'),(0,'action label +'),(0,'decision record')]))
out.append(box(1,4,'llm',[(1,'Protected explanation'),(0,'LLM; action field'),(0,'enforced')],pill='Pillar 3'))
out.append(box(2,4,'hum',[(1,'Accountable person'),(0,'accepts, modifies or'),(0,'rejects; asks questions')]))
# arrows
out.append(arr(mid(0),R[0]+BH,mid(0),R[1]-2))
out.append(arr(mid(0),R[1]+BH,mid(0),R[2]-2))
out.append(arr(X[0]+BW,R[2]+BH/2,X[1]-2,R[2]+BH/2,'yes',-14,-8))
out.append(arr(mid(0),R[2]+BH,mid(0),R[3]-2,'no',10,6))
out.append(arr(mid(1),R[2]+BH,mid(1),R[3]-2))
out.append(arr(X[1],R[3]+BH/2,X[0]+BW+2,R[3]+BH/2))
out.append(arr(mid(0),R[3]+BH,mid(0),R[4]-2))
out.append(arr(X[0]+BW,R[4]+BH/2,X[1]-2,R[4]+BH/2))
out.append(arr(X[1]+BW,R[4]+BH/2,X[2]-2,R[4]+BH/2))
yb=R[4]+BH+22
out.append(f'<path d="M{mid(0)},{R[4]+BH} V{yb} H{mid(2)} V{R[4]+BH+3}" class="ln" marker-end="url(#a)"/>')
# legend in column 3
lx,ly=X[2],R[0]
out.append(f'<text x="{lx}" y="{ly+20}" class="t">Key</text>')
for k,(cls,lab) in enumerate([('det','deterministic'),('llm','language model,'),('hum','human')]):
    y=ly+38+k*40+(14 if k==2 else 0)
    out.append(f'<rect x="{lx}" y="{y}" width="26" height="18" rx="3" class="{cls}"/><text x="{lx+36}" y="{y+15}" class="s">{lab}</text>')
    if cls=='llm': out.append(f'<text x="{lx+36}" y="{y+33}" class="s">no decision authority</text>')
notes=['Only Pillar 1 sets the action.','The investigator can influence','the decision only through the','evidence it retrieves.']
for k,n in enumerate(notes): out.append(f'<text x="{lx}" y="{R[2]+20+k*20}" class="s">{n}</text>')
# panel b
y0=yb+40
out.append(f'<line x1="15" y1="{y0}" x2="{W-15}" y2="{y0}" stroke="#999" stroke-dasharray="6,5"/>')
out.append(f'<text x="25" y="{y0+34}" class="cap">(b) Evaluation harness, Studies 17–19</text>')
out.append(f'<text x="25" y="{y0+54}" class="s">not part of AAF; applied identically to every decider</text>')
BW2=400; XB=[25,475]; RB=[y0+72,y0+72+150]; BH2=112
def box2(c,r,lines):
    x,y=XB[c],RB[r]; o=[f'<rect x="{x}" y="{y}" width="{BW2}" height="{BH2}" rx="8" class="ev"/>']; ty=y+26
    for t,s in lines: o.append(f'<text x="{x+12}" y="{ty}" class="{"t" if t else "s"}">{s}</text>'); ty+=22 if t else 20
    return '\n'.join(o)
out.append(box2(0,0,[(1,'1  Recommendation label'),(0,'from AAF or any comparator')]))
out.append(box2(1,0,[(1,'2  Mapped to a measured action state'),(0,'8 labels → 5 states (frozen mapping)')]))
out.append(box2(1,1,[(1,'3  Every action state applied to a'),(1,'    rebuilt incident and measured'),(0,'reliability, security, cost; feature'),(0,'kept; two replicates')]))
out.append(box2(0,1,[(1,'4  Scoring by oracles'),(0,'O1 fewest violations (primary);'),(0,'O2 feature, then footprint; O3 orderings')]))
out.append(arr(XB[0]+BW2,RB[0]+BH2/2,XB[1]-2,RB[0]+BH2/2))
out.append(arr(XB[1]+BW2/2,RB[0]+BH2,XB[1]+BW2/2,RB[1]-2))
out.append(arr(XB[1],RB[1]+BH2/2,XB[0]+BW2+2,RB[1]+BH2/2))
H=RB[1]+BH2+25
svg=f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Arial, sans-serif">
<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#444"/></marker>
<style>.t{{font-size:17px;font-weight:bold;fill:#111}}.s{{font-size:15.5px;fill:#333}}.p{{font-size:15.5px;font-weight:bold}}.dett{{fill:#2e7d32}}.llmt{{fill:#1565c0}}.cap{{font-size:18px;font-weight:bold;fill:#222}}
.det{{fill:#eef5ee;stroke:#2e7d32;stroke-width:1.6}}.llm{{fill:#e8f1fb;stroke:#1565c0;stroke-width:1.6}}.hum{{fill:#f1f1f1;stroke:#555;stroke-width:1.6}}.ev{{fill:#fff;stroke:#b26a00;stroke-width:1.4}}.ln{{stroke:#444;stroke-width:1.6;fill:none}}</style></defs>
<rect width="{W}" height="{H}" fill="#fff"/>
{chr(10).join(out)}
</svg>'''
open('fig1_architecture.svg','w').write(svg)
print(W,H)
