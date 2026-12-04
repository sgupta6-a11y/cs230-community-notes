"""Figure 1 of the report: concentration calibration (a) and early-triage gains (b) on the large-dataset validation split.
Reads results_final.json, results_final_summary_val.json and preds/ ; writes fig_main.pdf."""
import json, glob, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.stats import spearmanr
R={r['tag']:r for r in json.load(open('results_final.json'))}
S=json.load(open('results_final_summary_val.json'))
def implied(C,p):
    N=C.sum(1);P=C/N[:,None];z=((P-p)**2).sum(1)/(1-(p**2).sum(1));zb=z.mean()
    f=lambda a:((N+a)/(N*(1+a))).mean()-zb
    try: return brentq(f,1e-3,1e4)
    except ValueError: return np.nan
def curve(C,A,nb=5):
    a0=A.sum(1);p=A/a0[:,None];q=np.quantile(a0,np.linspace(0,1,nb+1));b=np.clip(np.searchsorted(q,a0,side='right')-1,0,nb-1)
    xs,ys,lo,hi=[],[],[],[];rng=np.random.default_rng(0)
    for j in range(nb):
        m=np.where(b==j)[0];xs.append(np.median(a0[m]));ys.append(implied(C[m],p[m]))
        bs=[implied(C[mm],p[mm]) for mm in (rng.choice(m,len(m)) for _ in range(100))]
        lo.append(np.nanquantile(bs,.025));hi.append(np.nanquantile(bs,.975))
    return map(np.array,(xs,ys,lo,hi))
stats={}
fig,ax=plt.subplots(1,2,figsize=(9,3.1))
for obj,lab,mk in [('dirmult','DM','o'),('hybrid','Hybrid','s'),('triage','Triage','^')]:
    t=f'large_distilbert-base-uncased_{obj}_seed0_frac1.0'; d=np.load(f'preds/{t}_val.npz',allow_pickle=True)
    C=d['C'].astype(float);A=d['alpha'];sc=R[t]['alpha_scale']
    a0=A.sum(1);p=A/a0[:,None];N=C.sum(1);P=C/N[:,None];z=((P-p)**2).sum(1)/(1-(p**2).sum(1))
    stats[obj]={'rho_std_dev':float(spearmanr(a0,z).correlation),'scale':sc,'a0_median':float(np.median(a0))}
    if obj=='dirmult':
        x,y,l,h=curve(C,A); ax[0].errorbar(x,y,yerr=[y-l,h-y],marker='o',ls='--',c='C0',alpha=.6,capsize=2,label='DM, before recalibration')
    x,y,l,h=curve(C,A*sc); ax[0].errorbar(x,y,yerr=[y-l,h-y],marker=mk,capsize=2,label=f'{lab}, recalibrated')
mx=17; ax[0].plot([0,mx],[0,mx],c='gray',ls=':',lw=1,label='perfect calibration')
ax[0].set_xlim(0,mx);ax[0].set_ylim(0,10);ax[0].set_xlabel(r'Predicted concentration $\alpha_0$ (quintile median)');ax[0].set_ylabel(r'Observed $\alpha_0$')
ax[0].legend(fontsize=6.5);ax[0].set_title(r'(a) Concentration calibration (large val)',fontsize=9)
ks=[0,1,3,5]
for obj,lab,mk in [('dirmult','DM','o'),('hybrid','Hybrid','s'),('triage','Triage (end-to-end)','^'),('weighted_ce','Count-weighted CE','x')]:
    b=S['bootstrap'][f'large_distilbert-base-uncased_{obj}|1.0|vs_prop_ce']
    m=[b[f'triage_k{k}'][0]*1000 for k in ks];lo=[(b[f'triage_k{k}'][0]-b[f'triage_k{k}'][1])*1000 for k in ks];hi=[(b[f'triage_k{k}'][2]-b[f'triage_k{k}'][0])*1000 for k in ks]
    ax[1].errorbar(ks,m,yerr=[lo,hi],marker=mk,capsize=3,label=lab)
ax[1].axhline(0,c='gray',ls='--',lw=1,label='proportion CE')
ax[1].set_xticks(ks);ax[1].set_xlabel('Early ratings observed ($k$)');ax[1].set_ylabel(r'$\Delta$ triage LL ($10^{-3}$ nats/rating)')
ax[1].legend(fontsize=6.5);ax[1].set_title('(b) Early triage vs. proportion CE (large val)',fontsize=9)
plt.tight_layout();plt.savefig('fig_main.pdf')
json.dump(stats,open('calib_stats.json','w'),indent=1);print(stats)
