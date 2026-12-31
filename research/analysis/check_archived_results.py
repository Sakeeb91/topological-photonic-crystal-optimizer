"""Audit archived MPB and Meep JSONs. No solver execution or code import."""
import collections, hashlib, io, json, math, platform, urllib.request, zipfile
sha='e2cc84a1e6b6cdc41aa1b8d2ad6c8412600cbc85'
repo='topological-photonic-crystal-optimizer'
url=f'https://codeload.github.com/Sakeeb91/{repo}/zip/{sha}'
z=zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url,timeout=90).read()))
root=f'{repo}-{sha}/research/results/'
counts=collections.defaultdict(collections.Counter)
margins=collections.defaultdict(list)
records={}
def read(fn):
    raw=z.read(fn)
    records[fn[len(root):]]=hashlib.sha256(raw).hexdigest()
    return json.loads(raw)
for fn in sorted(z.namelist()):
    if not fn.startswith(root+'modal_volume_2026-11-05/E2/mpb_cell/') or not fn.endswith('.json'): continue
    v=read(fn)
    kind=v['platform']+'_'+str(v['res'])
    minimum={'si220':60,'sin400':120}[v['platform']]
    diameter=2000*v['r']
    web=1000*min(v['a'],v['b'])-diameter
    rail=(1000*v['w']-diameter)/2
    margin=min(web,diameter,rail)-minimum
    drc=margin>=-1e-9
    opt=v['lambda2_um']<=1.547<=v['lambda1_um'] and v['edge_f2']<v['f_lightline']
    assert drc==v['fab']['ok']
    assert opt==bool(v['gap_contains_target'] and v['below_lightline'])
    counts[kind].update(total=1,drc=int(drc),both=int(drc and opt),
                        margin10_radius50=int(drc and opt and margin>=10 and diameter>=100))
    if drc and opt: margins[kind].append(margin)
    if fn.endswith('a39fa2335d77508f5b1d.json'):
        print("E2b core",web,diameter,rail,margin,v['dlambda_nm'])
print('MPB',json.dumps(counts))
print('Combined pass margin ranges (nm)',{k:[min(d),max(d)] for k,d in margins.items()})
assert sum(v['total'] for v in counts.values())==200
for key in ['c352c5f5e61b8e24a948','9a18cee9d60558dec1d4','55e0d44bc0cdd4b3544a','2738077ef3f4b8198fdf','15b2f03fe054a7a15ff0']:
    fn,=[n for n in z.namelist() if n.startswith(root+'colab_') and n.endswith('/E3/nanobeam3d/'+key+'.json')]
    v=read(fn)
    flux=v['flux']
    q=v['Q_total']
    qrad=q*flux['P_total']/flux['P_rad']
    assert math.isclose(qrad,v['Q_rad'],rel_tol=1e-8)
    assert math.isclose(1/q,1/qrad+1/v['Q_axial'],rel_tol=1e-8)
    print('Meep',key,v['design']['kind'],v['res'],v['T_harm'],q,qrad,v['Q_axial'],v['fab_nominal']['min_web_nm'])
print(sha,platform.python_version(),len(records),hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest())
print("ARCHIVE_CHECK_COMPLETE")
