import csv, json, statistics as st, collections, os
def L(f): return list(csv.DictReader(open(f)))
T = lambda v: str(v).strip().lower() in ('true','1','1.0','yes')
N = {}

# ---------- SELFIES: 5-arm baseline (no guidance) ----------
sel_base = L('data/selfies/per_run.csv')
arms = ['baseline','noattn','film','attn','cma']
N['sel_baseline'] = {}
for a in arms:
    g = [r for r in sel_base if r['arm']==a]
    if not g: continue
    f = lambda k: [float(r[k]) for r in g if r.get(k)]
    N['sel_baseline'][a] = dict(
        n_seeds=len(g),
        crs_mean=st.mean(f('crs')), crs_sd=st.stdev(f('crs')),
        crs_ci_lo=min(f('crs_ci_lo')), crs_ci_hi=max(f('crs_ci_hi')),
        validity=st.mean(f('validity')), validity_sd=st.stdev(f('validity')),
        recon=st.mean(f('recon')), token_recon=st.mean(f('token_recon')),
        fcd_test=st.mean(f('fcd_test')), qed=st.mean(f('qed')),
        intdiv=st.mean(f('intdiv')), uniq=st.mean(f('uniqueness')),
        nov=st.mean(f('novelty')),
    )

# ---------- SELFIES: guided sweep ----------
E = L('data/selfies/guided_sweep.csv')
N['sel_guided'] = {}
for a in arms:
    N['sel_guided'][a] = {}
    for w in ['1.0','2.0','3.0','5.0','8.0']:
        g = [r for r in E if r['arm']==a and r['w']==w]
        if not g: continue
        crs = [float(r['crs']) for r in g if r['crs']]
        val = [float(r['validity']) for r in g]
        N['sel_guided'][a][w] = dict(
            n=len(crs), crs=st.mean(crs), crs_sd=(st.stdev(crs) if len(crs)>1 else None),
            ci_lo=min(float(r['crs_ci_lo']) for r in g), ci_hi=max(float(r['crs_ci_hi']) for r in g),
            validity=st.mean(val), validity_sd=(st.stdev(val) if len(val)>1 else None),
            perm_p_max=max(float(r['perm_p']) for r in g),
            qed=st.mean(float(r['qed']) for r in g),
            d_mw=st.mean(float(r['d_mw']) for r in g),
            intdiv=st.mean(float(r['intdiv']) for r in g),
        )

# ---------- SMILES: guided sweep ----------
S = L('data/smiles/guided_sweep.csv')
N['smi_guided'] = {}
for w in ['1.0','2.0','3.0','5.0','8.0']:
    g = [r for r in S if r['w']==w]
    crs = [float(r['crs']) for r in g if r['crs']]
    val = [float(r['validity']) for r in g]
    N['smi_guided'][w] = dict(
        n_seeds=len(g), n_crs=len(crs),
        crs=(st.mean(crs) if crs else None),
        crs_sd=(st.stdev(crs) if len(crs)>1 else None),
        validity=st.mean(val), validity_sd=st.stdev(val),
        qed=st.mean(float(r['qed']) for r in g),
        d_mw=st.mean(float(r['d_mw']) for r in g),
    )
sm = L('data/smiles/per_run.csv')
f = lambda k: [float(r[k]) for r in sm if r.get(k)]
N['smi_baseline'] = dict(n_seeds=len(sm), crs=st.mean(f('crs')), crs_sd=st.stdev(f('crs')),
    validity=st.mean(f('validity')), validity_sd=st.stdev(f('validity')),
    recon=st.mean(f('recon')), token_recon=st.mean(f('token_recon')),
    fcd_test=st.mean(f('fcd_test')), qed=st.mean(f('qed')), intdiv=st.mean(f('intdiv')))

# ---------- validity at extremes ----------
for tag, path in (('sel','data/selfies/validity_extremes.csv'), ('smi','data/smiles/validity_extremes.csv')):
    V = L(path); d = {}
    for w in ['1.0','2.0','3.0','5.0','8.0']:
        g = [r for r in V if r['w']==w]
        d[w] = dict(mean=st.mean(float(r['val_mean']) for r in g),
                    low=st.mean(float(r['val_low']) for r in g),
                    high=st.mean(float(r['val_high']) for r in g),
                    high_sd=st.stdev([float(r['val_high']) for r in g]))
    N['validity_'+tag] = d

# ---------- chemistry audit ----------
for tag, path, armsel in (('sel','data/selfies/chem_audit.csv','noattn'), ('smi','data/smiles/chem_audit.csv','noattn')):
    C = L(path); d = {}
    for w in ['1.0','2.0','3.0','5.0','8.0']:
        g = [r for r in C if r['w']==w and r.get('arm',armsel)==armsel]
        if not g: continue
        d[w] = dict(n=sum(int(r['n']) for r in g),
                    sa=st.mean(float(r['sa_mean']) for r in g),
                    sa_gt45=st.mean(float(r['sa_gt45']) for r in g),
                    radical=st.mean(float(r['frac_radical']) for r in g),
                    macro=st.mean(float(r['frac_macrocycle']) for r in g),
                    anyalert=st.mean(float(r['frac_any_alert']) for r in g),
                    heavy=st.mean(float(r['heavy_mean']) for r in g),
                    rings=st.mean(float(r['rings_mean']) for r in g))
    N['audit_'+tag] = d

# ---------- seeded analogues ----------
an = L('data/smiles/analogues.csv')
sc = L('data/smiles/scaffold_retention.csv')
sd_ = L('data/smiles/seed_compounds.csv')
md = L('data/smiles/medchem.csv')
fc = L('data/smiles/final_candidates.csv')
dk = L('data/smiles/docking_789795.csv')
mdA = [r for r in md if r['kind']!='seed']
mdS = [r for r in md if r['kind']=='seed']
mcs = [float(r['mcs_cov']) for r in sc]
N['analogues'] = dict(
    draws=len(an), unique=len(set(r['analogue'] for r in an)),
    n_seeds_total=len(mdS), n_seeds_productive=len(sd_),
    sigmas=sorted(set(r['sigma'] for r in an)),
    mcs_mean=st.mean(mcs), mcs_sd=st.stdev(mcs), mcs_median=st.median(mcs),
    mcs_ge06=sum(m>=0.6 for m in mcs), mcs_ge06_frac=sum(m>=0.6 for m in mcs)/len(mcs),
    exact=sum(T(r['exact_match']) for r in sc), generic=sum(T(r['generic_match']) for r in sc),
    sim_mean=st.mean(float(r['sim_to_seed']) for r in an),
    sim_min=min(float(r['sim_to_seed']) for r in an), sim_max=max(float(r['sim_to_seed']) for r in an),
    sa_mean=st.mean(float(r['sa']) for r in an), qed_mean=st.mean(float(r['qed']) for r in an),
    mw_mean=st.mean(float(r['mw']) for r in an),
    per_seed={r['seed_nsc']: int(r['n_analogues']) for r in sd_},
)
N['analogues']['by_sigma'] = {s: dict(
    n=sum(1 for r in sc if r['sigma']==s),
    mcs=st.mean(float(r['mcs_cov']) for r in sc if r['sigma']==s),
    sim=st.mean(float(r['sim']) for r in sc if r['sigma']==s)) for s in sorted(set(r['sigma'] for r in sc))}
N['medchem'] = dict(n_analogues=len(mdA), n_seeds=len(mdS), clean=sum(
        1 for r in mdA if (not T(r['pains'])) and (not T(r['nih'])) and T(r['lipinski_pass']) and T(r['veber_pass'])),
    **{k: dict(an=sum(T(r[k]) for r in mdA), an_frac=sum(T(r[k]) for r in mdA)/len(mdA),
               sd=sum(T(r[k]) for r in mdS), sd_frac=sum(T(r[k]) for r in mdS)/len(mdS))
       for k in ('lipinski_pass','veber_pass','pains','brenk','nih')})
N['final_candidates'] = dict(n=len(fc),
    per_seed=dict(collections.Counter(r['seed_nsc'] for r in fc)),
    qed_min=min(float(r['qed']) for r in fc), qed_max=max(float(r['qed']) for r in fc),
    sa_min=min(float(r['sa']) for r in fc), sa_max=max(float(r['sa']) for r in fc),
    sim_min=min(float(r['sim_to_seed']) for r in fc), sim_max=max(float(r['sim_to_seed']) for r in fc),
    mw_min=min(float(r['mw']) for r in fc), mw_max=max(float(r['mw']) for r in fc))
g = collections.defaultdict(list)
for r in dk: g[r['kind']].append(float(r['affinity']))
N['docking'] = {k: dict(n=len(v), mean=st.mean(v), sd=(st.stdev(v) if len(v)>1 else None),
                        best=min(v), worst=max(v)) for k,v in g.items()}
try:
    from scipy.stats import mannwhitneyu
    N['docking']['mwu_p_onesided'] = float(mannwhitneyu(g['candidate'], g['decoy'], alternative='less')[1])
    N['docking']['mwu_p_twosided'] = float(mannwhitneyu(g['candidate'], g['decoy'], alternative='two-sided')[1])
except Exception as e:
    N['docking']['mwu_error'] = str(e)
N['seeds'] = [dict(nsc=r['seed_nsc'], pGI50=float(r['seed_pGI50']), smiles=r['seed_smiles'],
                   n=int(r['n_analogues']), mean_sim=float(r['mean_sim']), best_qed=float(r['best_qed']))
              for r in sd_]

# ---------- tier1 / transfer nulls ----------
t1 = L('data/smiles/tier1_similarity.csv')
N['tier1'] = dict(n_rows=len(t1), p_min=min(float(r['mwu_p']) for r in t1),
                  p_max=max(float(r['mwu_p']) for r in t1),
                  sim_low=st.mean(float(r['sim_act_low']) for r in t1),
                  sim_high=st.mean(float(r['sim_act_high']) for r in t1))
tr = L('data/smiles/transfer.csv')
b = [r for r in tr if r['model']=='base']; t = [r for r in tr if r['model']=='transfer']
N['transfer'] = dict(n_pairs=len(b),
                     base_sim_held=st.mean(float(r['sim_held']) for r in b),
                     ft_sim_held=st.mean(float(r['sim_held']) for r in t),
                     delta=st.mean(float(r['sim_held']) for r in t)-st.mean(float(r['sim_held']) for r in b))
json.dump(N, open('NUMBERS.json','w'), indent=1, default=str)
print('wrote NUMBERS.json  keys:', ', '.join(N))
