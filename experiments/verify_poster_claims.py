"""Re-checks every number on the poster and the research write-up against the saved results.
Run from the repo root:  python experiments/verify_poster_claims.py
"""
import pandas as pd, numpy as np
from scipy.stats import wilcoxon
O='outputs/'
r=pd.read_csv(O+'all_datasets/all_results.csv'); p=pd.read_csv(O+'probabilistic/results.csv'); m=pd.read_csv(O+'all_datasets/manifest.csv')
m=m[~m.name.str.contains('Tether')]
res=[]
def chk(claim, ok, detail): res.append(('PASS' if ok else 'FAIL', claim, detail))
def M(mo,me): return r[(r.model==mo)&(r.method==me)].set_index('name').mase.sort_index()
def P(mo,jb,c): return p[(p.model==mo)&(p.job==jb)].set_index('name')[c].sort_index()
z=M('Baseline','zero')
# setup
chk('72 series, 8 asset classes', len(m)==72 and m.category.nunique()==8, f'{len(m)} series, {m.category.nunique()} classes')
chk('60 test windows; 20-row gap after training', (m.test_rows==60).all() and ((m.test_start_row-m.train_rows_10pct)==20).all(), 'all datasets')
# panel 1
tsfm={'Chronos':'zero_shot','Timestral':'zero_shot','Toto':'zero_shot','Sundial':'zero_shot','Moirai':'zero_shot_standardized','TimesFM':'zero_shot','Lag-Llama':'zero_shot'}
exp_val={'Chronos':0.678,'Timestral':0.679,'Toto':0.681,'Sundial':0.682,'Moirai':0.682,'TimesFM':0.684,'Lag-Llama':0.723}
exp_beats={'Chronos':25,'Timestral':19,'Toto':20,'Sundial':19,'Moirai':17,'TimesFM':17,'Lag-Llama':0}
chk('Predict 0% = 0.675, naive = 1.000', round(z.mean(),3)==0.675 and round(M('Baseline','naive').mean(),3)==1.0, f'{z.mean():.4f}')
a=M('ARIMA','fit_newest5pct'); chk('ARIMA 0.679, beats 0% on 19/72', round(a.mean(),3)==0.679 and int((a<z).sum())==19, f'{a.mean():.4f}, {(a<z).sum()}')
ps=[];gaps=[]
for mo,me in tsfm.items():
    s=M(mo,me).reindex(z.index); pv=wilcoxon(s,z).pvalue; ps.append(pv)
    chk(f'{mo}: {exp_val[mo]}, beats 0% on {exp_beats[mo]}/72', round(s.mean(),3)==exp_val[mo] and int((s<z).sum())==exp_beats[mo], f'{s.mean():.4f}, {(s<z).sum()}')
    if mo!='Lag-Llama': gaps.append((s.mean()/z.mean()-1)*100)
chk('0 of 7 TSFMs beat 0%; each significantly worse (p < 0.02)', max(ps)<0.02 and all(M(mo,me).mean()>z.mean() for mo,me in tsfm.items()), f'max p = {max(ps):.3f}')
chk('All but Lag-Llama within 1.3% of predicting 0%', max(gaps)<=1.35, f'gaps {min(gaps):.2f}–{max(gaps):.2f}%')
# panel 2 / key finding
lf=pd.read_csv(O+'longer_finetune/results.csv'); ch=[]
for mo in ['Chronos','TimesFM']:
    g=lf[lf.model==mo].groupby('job').mase.mean(); c=[(g[j]/g['zero_shot']-1)*100 for j in ['lora_400','full_400','lora_1000','full_1000']]; ch.append((mo,min(c),max(c)))
    allw=all((lf[(lf.model==mo)&(lf.job==j)].set_index('name').mase > lf[(lf.model==mo)&(lf.job=='zero_shot')].set_index('name').mase).mean()>0.5 for j in ['lora_400','full_400','lora_1000','full_1000'])
chk('Long FT: Chronos +1 to +14%, TimesFM +19 to +28%; key finding +1–28%', round(ch[0][1])==1 and round(ch[0][2])==14 and round(ch[1][1])==19 and round(ch[1][2])==28, f'{ch}')
chk('Long FT: every run worse than zero-shot (on average)', all(c[1]>0 for c in ch), '')
short={mo:{me:(M(mo,me).mean()/M(mo,'zero_shot').mean()-1)*100 for me in ['lora_5pct','full_5pct','lora_10pct','full_10pct']} for mo in ['Chronos','TimesFM','Toto','Sundial','Lag-Llama']}
big=max(v for d in short.values() for v in d.values())
full_big=max(d[k] for d in short.values() for k in ('full_5pct','full_10pct') if True)
chk('Short FULL FT barely moves most models; LoRA can hurt (TimesFM +8% at 10%)', sorted(d['full_10pct'] for d in short.values())[-2] < 1 and round(short['TimesFM']['lora_10pct'])==8, f'largest short-FT change {big:.1f}% ' + str({k:{kk:round(vv,1) for kk,vv in d.items()} for k,d in short.items()}))
# panel 3
pss=P('Baseline','past_spread','scaled_crps'); c=P('Chronos','zero_shot','scaled_crps'); t=P('Timestral','zero_shot','scaled_crps')
chk('Chronos-2 0.988, better on 45/72, p < 0.005 (significant)', round(c.mean(),3)==0.988 and int((c<1).sum())==45 and wilcoxon(c-1).pvalue<0.005, f'{c.mean():.4f}, {(c<1).sum()}, p={wilcoxon(c-1).pvalue:.4f}')
chk('Timestral 0.989 (beats on average; not claimed significant)', round(t.mean(),3)==0.989, f'{t.mean():.4f}, p={wilcoxon(t-1).pvalue:.3f}')
chk('Sundial 58% inside its 80% range', round(P('Sundial','zero_shot','coverage_80').mean()*100)==58, f"{P('Sundial','zero_shot','coverage_80').mean():.3f}")
chk('ARIMA 93% inside, CRPS 1.109', round(P('ARIMA','fit_newest5pct','coverage_80').mean()*100)==93 and round(P('ARIMA','fit_newest5pct','scaled_crps').mean(),3)==1.109, '')
pt=wilcoxon(P('TimesFM','zero_shot','scaled_crps'),P('TimesFM','full_5pct','scaled_crps')).pvalue
pc=wilcoxon(P('Chronos','zero_shot','scaled_crps'),P('Chronos','full_5pct','scaled_crps')).pvalue
chk('FT helps TimesFM (p < 1e-8), ranges were too wide; FT narrows', pt<1e-8 and P('TimesFM','full_5pct','scaled_crps').mean()<P('TimesFM','zero_shot','scaled_crps').mean() and P('TimesFM','full_5pct','width_ratio').mean()<P('TimesFM','zero_shot','width_ratio').mean(), f'p={pt:.1e}, width {P("TimesFM","zero_shot","width_ratio").mean():.2f}->{P("TimesFM","full_5pct","width_ratio").mean():.2f}')
chk('FT hurts Chronos-2 (p = 0.03)', round(pc,2)==0.03 and P('Chronos','full_5pct','scaled_crps').mean()>c.mean(), f'p={pc:.3f}')
# fan chart
d=m.set_index('name').loc['S&P500 Historical Data']; Y=pd.read_csv(d.test_csv)[[f'Y_{i}' for i in range(20)]].values[55]
def q(f):
    df=pd.read_csv(f'{O}probabilistic/{f}/zero_shot/{d.category}/S&P500 Historical Data.csv'); df=df[df.window==55].sort_values('quantile'); return df[[f'Y_{i}' for i in range(20)]].values
ti=((Y>=q('timestral')[0])&(Y<=q('timestral')[-1])).sum(); si=((Y>=q('sundial')[0])&(Y<=q('sundial')[-1])).sum()
chk('Fan chart: Timestral 16/20, Sundial 8/20 inside', ti==16 and si==8, f'{ti}, {si}')
# panel 4
cv=p[p.model=='Timestral+covariates']
for col,n,pp in [('mase',11,0.022),('scaled_crps',10,0.018)]:
    tt=cv.pivot_table(index='name',columns='job',values=col); pv=wilcoxon(tt.peers,tt.no_cov).pvalue
    chk(f'Covariates {col}: better on {n}/15, p = {pp}', len(tt)==15 and int((tt.peers<tt.no_cov).sum())==n and round(pv,3)==pp, f'{(tt.peers<tt.no_cov).sum()}/{len(tt)}, p={pv:.4f}')
tt=cv.pivot_table(index='name',columns='job',values='mase'); chg=(tt.peers/tt.no_cov-1)*100
chk('Biggest gain −1.6%: USD/JPY point error', chg.idxmin().startswith('USD_JPY') and round(chg.min(),1)==-1.6, f'{chg.idxmin()} {chg.min():.2f}%')
grp={'G7':['AUD','EUR','GBP','NZD','USD_CAD','USD_CHF','USD_JPY']}
g7=[n for n in chg.index if any(n.startswith(k) for k in ['AUD_USD','EUR_USD','GBP_USD','NZD_USD','USD_CAD','USD_CHF','USD_JPY'])]
chk('Clearest for G7 currencies', chg[g7].mean()<chg.drop(g7).mean(), f'G7 mean {chg[g7].mean():.2f}% vs others {chg.drop(g7).mean():.2f}%')
us=[n for n in chg.index if n.startswith(('NASDAQ','S&P500'))]; tc=cv.pivot_table(index='name',columns='job',values='scaled_crps'); chc=(tc.peers/tc.no_cov-1)*100
chk('NASDAQ & S&P 500 gain little', chg[us].abs().max()<0.2 and chc[us].max()>0, f'MASE {chg[us].round(2).to_dict()}, CRPS {chc[us].round(2).to_dict()}')
# no look-ahead
ll=pd.read_csv(O+'probabilistic/timestral_cov/leakage_log.csv'); u=ll[ll.used]
chk('Same-day corr 0.36–0.95, at most 0.14 shifted (groups used)', round(u.same_day_full.min(),2)==0.36 and round(u.same_day_full.max(),2)==0.95 and round(u.shifted_one_day.max(),2)<=0.14, f'{u.same_day_full.min():.2f}–{u.same_day_full.max():.2f}, shifted max {u.shifted_one_day.max():.3f}')
lr=pd.read_csv(O+'leakage_report.csv'); chk('No triangles; all train/test gaps ok', (lr[lr.check=='currency triangles'].result=='none').all() and (lr[lr.check=='train/test gap'].result=='ok').all(), '')
# future work (regime)
cov=pd.read_csv(O+'regime_v2/all/coverage_by_regime.csv').set_index('state')
chk('Sundial 52% in volatile/trending', round(cov.loc['volatile/trending','Sundial'])==52, f"{cov.loc['volatile/trending','Sundial']:.1f}")
chk('Chronos-2 & Timestral at 79–88% in every regime', round(cov[['Chronos','Timestral']].min().min())==79 and round(cov[['Chronos','Timestral']].max().max())==88, f"{cov[['Chronos','Timestral']].min().min():.1f}–{cov[['Chronos','Timestral']].max().max():.1f}")
sel=pd.read_csv(O+'regime_v2/all/per_dataset_range.csv').set_index('name')
chk('Selector 0.987 vs 0.988, not significant', round(sel['Regime selector (cross-validated)'].mean(),3)==0.987 and round(sel['Chronos'].mean(),3)==0.988 and wilcoxon(sel['Regime selector (cross-validated)'],sel['Chronos']).pvalue>0.05, f"p={wilcoxon(sel['Regime selector (cross-validated)'],sel['Chronos']).pvalue:.2f}")
for s_,c_,d_ in res: print(f'{s_}  {c_}  [{d_}]')
print('\n', sum(x[0]=='PASS' for x in res), 'pass /', len(res))
