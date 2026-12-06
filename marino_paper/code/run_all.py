import json
from analysis import *
import os; os.makedirs('out',exist_ok=True)
specs=[Spec(0,'walk',False,'base'),Spec(1000,'walk',False,'ring1000'),Spec(1500,'walk',False,'ring1500'),Spec(0,'euclid',False,'euclid'),Spec(0,'walk',True,'no_premium')]
summary={}
for s in specs:
    mt=mall_test(s); st=strict_test(s); bD,eD=entry(s,'DDX'); bS,eS=entry(s,'Spirit'); g,PD,PS=game(s)
    mt.to_csv(f'out/mall_{s.name}.csv',index=False); st.to_csv(f'out/strict_{s.name}.csv',index=False)
    eD.to_csv(f'out/entry_DDX_{s.name}.csv',index=False); eS.to_csv(f'out/entry_Spirit_{s.name}.csv',index=False)
    np.save(f'out/PD_{s.name}.npy',PD); np.save(f'out/PS_{s.name}.npy',PS)
    summary[s.name]=dict(mall_at_best=int((mt.ratio>0.995).sum()),mall_n=len(mt),mall_min_ratio=mt.ratio.min(),mall_ratio=dict(zip(mt.club,mt.ratio.round(3))),
        strict_median_rank=st['rank'].median(),strict_median_ratio=st.ratio.median(),strict_alt_ratio=st.alt_mean_ratio.median(),strict_n=int(st.n.median()),
        strict_best_sites=st.best_site.value_counts().to_dict(),spirit_strict_ratio=float(st[st.net=='Spirit'].ratio.iloc[0]),
        spirit_best_dist=float(st[st.net=='Spirit'].best_dist_m.iloc[0]),
        ddx_before=bD,spirit_before=bS,ddx_top=eD.head(3)[['label','net_gain','cannib']].round(2).values.tolist(),
        spirit_top=eS.head(3)[['label','net_gain','cannib']].round(2).values.tolist(),game=g)
    print(s.name, json.dumps(summary[s.name],ensure_ascii=False,default=float)[:1500]); print()
json.dump(summary,open('out/summary.json','w'),ensure_ascii=False,indent=1,default=float)
