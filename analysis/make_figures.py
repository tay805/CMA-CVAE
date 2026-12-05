import json, csv, statistics as st
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'serif',
    'font.serif': ['DejaVu Serif'], 'font.size': 8, 'axes.labelsize': 8,
    'axes.titlesize': 8.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 6.8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'lines.linewidth': 1.3, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.012, 'axes.spines.top': False, 'axes.spines.right': False,
})
N = json.load(open('/home/claude/NUMBERS.json'))
R = ''
def L(p): return list(csv.DictReader(open(R + p)))
BLUE, RED, GREY, GREEN, GOLD = '#1b6ca8', '#c0392b', '#7f8c8d', '#2d8659', '#b8860b'
W = ['1.0','2.0','3.0','5.0','8.0']; wx = [1,2,3,5,8]

# ============================================================
# FIG 1 — vertical architecture of CMA-CVAE + guided decoding
# ============================================================
fig, ax = plt.subplots(figsize=(3.4, 5.45))
ax.set_xlim(0, 110); ax.set_ylim(0, 164); ax.axis('off')

def box(x, y, w, h, t, fc='#ffffff', ec='#444444', fs=6.5, lw=0.7, ls='-', z=3, tc='#000000'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.5,rounding_size=1.2',
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    ax.text(x + w/2, y + h/2, t, ha='center', va='center', fontsize=fs,
            zorder=z+1, linespacing=1.3, color=tc)

def down(x, y1, y2, c='#444444', lw=0.8, ls='-'):
    ax.add_patch(FancyArrowPatch((x, y1), (x, y2), arrowstyle='-|>', mutation_scale=7,
                                 lw=lw, color=c, ls=ls, zorder=2, shrinkA=0, shrinkB=0))

MAIN, COND = 32, 78          # x-centres of the two spines
MW, CW = 50, 40

# ---- encoder spine ----
box(MAIN-MW/2, 151.5, MW, 9, 'molecular string  $x_{1:L}$\n(SMILES or SELFIES)', fc='#f2f5f8')
down(MAIN, 151.5, 145.0)
box(MAIN-MW/2, 135, MW, 9, 'token embedding  $d_e\\!=\\!64$', fc='#e9f0f7')
down(MAIN, 135, 129.5)
box(MAIN-MW/2, 120, MW, 9, 'GRU encoder  $d_h\\!=\\!256$', fc='#e9f0f7')
down(MAIN, 120, 114.5)
box(MAIN-MW/2, 103, MW, 11, '$\\mu,\\ \\log\\sigma^{2}$\n$z=\\mu+\\sigma\\epsilon\\in\\mathbb{R}^{64}$', fc='#e9f0f7')

# ---- condition spine ----
box(COND-CW/2, 151.5, CW, 9, 'activity  $c=\\mathrm{pGI}_{50}$', fc='#fdeeec')
down(COND, 151.5, 145.0)
box(COND-CW/2, 124, CW, 20,
    'condition dropout\n$c_{\\mathrm{eff}}=c_\\varnothing$ w.p. $p_{\\mathrm{drop}}$,\n'
    'else $c$\n($c_\\varnothing$ learned)',
    fc='#fdeeec', ls='--', fs=6.2)
down(COND, 124, 110.5)
box(COND-CW/2, 103, CW, 7.5, '$c_{\\mathrm{eff}}$', fc='#fdeeec')
ax.text(101.5, 134, 'training only', rotation=90, ha='center', va='center',
        fontsize=5.8, color='#b0564a', style='italic')

# ---- merge into the conditional memory (the contribution) ----
ax.plot([MAIN, MAIN], [103, 97], color='#444444', lw=0.8)
ax.plot([COND, COND], [103, 97], color='#444444', lw=0.8)
ax.plot([MAIN, COND], [97, 97], color='#444444', lw=0.8)
down(55, 97, 91.5)
box(10, 78.5, 90, 13.5,
    'conditional memory\n'
    '$M(z,c)=\\mathrm{reshape}\\,(W_m[z;c])$\n'
    '$M=[m_1,\\dots,m_{n_m}],\\quad n_m=8$',
    fc='#e3f0e8', ec=GREEN, lw=1.15, fs=6.2)
ax.text(15.5, 92.6, 'proposed', fontsize=5.9, color=GREEN, va='bottom', ha='left',
        style='italic')
down(55, 79, 73.5)
box(12, 63, 86, 10.5, 'decoder init   $h_0=\\tanh(W_h[z;c])$\nGRU decoder  $d_h\\!=\\!256$', fc='#e9f0f7', fs=6.4)
down(55, 63, 57.5)

# ---- evaluated variants ----
box(10, 45, 90, 13.5,
    'variants evaluated in Table I\n'
    'condition-shifted attention over $M$\n'
    'FiLM on output logits',
    fc='#f7f7f7', ec=GREY, ls='--', fs=5.8, tc='#555555')
down(55, 45, 40.0)
box(28, 31.5, 54, 8.5, 'token logits   $\\ell_t(c)$', fc='#e9f0f7')

# ---- inference-only guidance block ----
ax.add_patch(Rectangle((6, 3), 97, 27.0, fc='#fffaf0', ec=GOLD, lw=1.0,
                       ls=(0, (4, 2)), zorder=1))
ax.text(9.5, 26.0, 'guided decoding  (inference only)', fontsize=6.3, color='#8a6d1f',
        ha='left', va='center', style='italic', zorder=4)
down(55, 31.5, 22.6, c=GOLD)
box(11, 14.5, 40, 7.5, '$\\ell_t(c_\\varnothing)$', fc='#fff4de', ec=GOLD, fs=6.4)
box(55, 14.5, 40, 7.5, '$\\ell_t(c)$', fc='#fff4de', ec=GOLD, fs=6.4)
down(31, 14.5, 11.0, c=GOLD); down(75, 14.5, 11.0, c=GOLD)
box(11, 4.0, 84, 7.0,
    '$\\ell_t^{(w)}=\\ell_t(c_\\varnothing)+w\\,[\\,\\ell_t(c)-\\ell_t(c_\\varnothing)\\,]$',
    fc='#fff0cc', ec=GOLD, lw=1.0, fs=6.6)
fig.savefig('figures/fig1_architecture.pdf'); plt.close(fig)

# ============================================================
# FIG 2 — guided decoding: control rises, validity does not move
# ============================================================
fig, ax = plt.subplots(figsize=(3.4, 2.5))
order = [('baseline','plain CVAE','#8fa3b3','o'),
         ('film','+ FiLM','#9fb8c9','^'),
         ('cma','+ attn + FiLM','#a8b5c0','D'),
         ('attn','+ attention','#b9c6ce','v')]
for arm, lab, col, mk in order:
    ends = [w for w in ['1.0','8.0'] if w in N['sel_guided'][arm]]
    xe = [float(w) for w in ends]; ye = [N['sel_guided'][arm][w]['crs'] for w in ends]
    ax.plot(xe, ye, marker=mk, ms=2.8, color=col, lw=0.8, ls=(0,(2,1.6)),
            alpha=0.95, zorder=2, label=lab)
y = [N['sel_guided']['noattn'][w]['crs'] for w in W]
e = [N['sel_guided']['noattn'][w]['crs_sd'] for w in W]
ax.errorbar(wx, y, yerr=e, marker='o', ms=4.2, color=BLUE, lw=2.0, capsize=2.5,
            zorder=5, label='CMA-CVAE (proposed)')
ax.axhline(1.0, color=GREY, lw=0.7, ls=':')
ax.annotate('', xy=(8.0, 7.12), xytext=(8.0, 1.18),
            arrowprops=dict(arrowstyle='<->', lw=0.8, color=BLUE, shrinkA=2, shrinkB=2))
ax.text(7.80, 4.1, '$6.0\\times$', fontsize=8.0, color=BLUE, fontweight='bold',
        ha='right', va='center', rotation=90)
ax.set_xlabel('guidance scale $w$'); ax.set_ylabel('CRS')
ax.set_xticks(wx); ax.set_ylim(0.55, 8.9); ax.set_xlim(0.5, 8.7)
ax.legend(frameon=False, loc='lower right', handletextpad=0.4, labelspacing=0.22,
          borderpad=0.1, handlelength=1.7, fontsize=6.3,
          bbox_to_anchor=(1.005, -0.025))

axv = ax.twinx()
axv.spines['top'].set_visible(False); axv.spines['right'].set_visible(True)
axv.spines['right'].set_linewidth(0.6)
vv = [N['sel_guided']['noattn'][w]['validity'] for w in W]
axv.plot(wx, vv, color=GREEN, lw=1.1, ls=(0, (5, 2)), marker='s', ms=2.8, zorder=3)
axv.set_ylim(0, 1.12); axv.set_ylabel('validity', color=GREEN)
axv.tick_params(axis='y', colors=GREEN, width=0.6)
axv.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
axv.text(2.05, 0.905, 'validity: unchanged', fontsize=6.3, color=GREEN,
         ha='left', va='top')
fig.savefig('figures/fig2_guidance.pdf'); plt.close(fig)

# ============================================================
# FIG 3 — focused library: funnel, retention, property space
# ============================================================
fig = plt.figure(figsize=(7.0, 2.25))
gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 0.96, 1.08], wspace=0.42)
a = fig.add_subplot(gs[0]); a.axis('off')
an, md, fc = N['analogues'], N['medchem'], N['final_candidates']
stages = [('seeds', an['n_seeds_total']), ('draws', an['draws']),
          ('distinct', an['unique']), ('filtered', md['clean']), ('ranked', fc['n'])]
mx = max(v for _, v in stages)
a.set_xlim(-0.06, 1.14); a.set_ylim(-0.5, len(stages) - 0.4)
for i, (lab, v) in enumerate(stages):
    yy = len(stages) - 1 - i
    wdt = 0.08 + 0.74 * (v / mx) ** 0.42
    a.add_patch(Rectangle((0.0, yy - 0.3), wdt, 0.6, fc=BLUE, alpha=0.20 + 0.14*i, ec=BLUE, lw=0.6))
    a.text(-0.02, yy, lab, ha='right', va='center', fontsize=7.0)
    a.text(wdt + 0.02, yy, str(v), ha='left', va='center', fontsize=7.0, fontweight='bold')
a.set_title('(a) library funnel')

b = fig.add_subplot(gs[1])
sc = L('data/smiles/scaffold_retention.csv')
mcs = np.array([float(r['mcs_cov']) for r in sc])
b.hist(mcs, bins=16, color=BLUE, alpha=0.72, edgecolor='white', linewidth=0.4)
b.axvline(0.6, color=GREEN, lw=1.1, ls='--')
b.axvline(mcs.mean(), color=RED, lw=1.1)
top = b.get_ylim()[1]
b.text(0.625, top*0.97, 'criterion 0.60', fontsize=6.2, color=GREEN, va='top')
b.text(0.625, top*0.80, 'mean %.3f' % mcs.mean(), fontsize=6.2, color=RED, va='top')
b.set_xlabel('MCS coverage of seed'); b.set_ylabel('analogues')
b.set_title('(b) scaffold retention')

c = fig.add_subplot(gs[2])
A = [r for r in L('data/smiles/medchem.csv') if r['kind'] != 'seed']
S = [r for r in L('data/smiles/medchem.csv') if r['kind'] == 'seed']
F = L('data/smiles/final_candidates.csv')
c.scatter([float(r['sa']) for r in A], [float(r['qed']) for r in A], s=7,
          color=GREY, alpha=0.38, lw=0, label='analogues (%d)' % len(A))
c.scatter([float(r['sa']) for r in F], [float(r['qed']) for r in F], s=14,
          color=BLUE, lw=0, label='ranked (%d)' % len(F))
from rdkit import Chem, RDConfig
import os, sys
sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
import sascorer
sx, sy = [], []
for r in S:
    m = Chem.MolFromSmiles(r['smiles'])
    if m is None: continue
    sx.append(sascorer.calculateScore(m)); sy.append(float(r['qed']))
c.scatter(sx, sy, s=30, marker='*', color=RED, lw=0, label='seeds (%d)' % len(sx), zorder=4)
c.set_xlabel('SA score'); c.set_ylabel('QED'); c.set_title('(c) property space')
c.legend(frameon=False, loc='upper left', handletextpad=0.25, borderpad=0.1,
         labelspacing=0.25, fontsize=6.2)
fig.savefig('figures/fig3_library.pdf'); plt.close(fig)
print('figures written')
