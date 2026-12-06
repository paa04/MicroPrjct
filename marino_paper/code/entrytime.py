import json
from analysis import *
LATER={'Spirit Fitness Марьино':['DDX Марьино Экран','DDX Братиславская Люблю Молл'],
       'DDX Марьино Экран':['DDX Братиславская Люблю Молл'],'DDX Братиславская Люблю Молл':[]}
def strict_one(s,name,excl,sep=50):
    keepn=[n not in excl for n in s.names]; idx=list(s.names).index(name)
    keep=np.array([k and j!=idx for j,k in enumerate(keepn)])
    candxy=cand[['x','y']].values; Dcand=(Ws if s.metric=='walk' else eu(candxy))
    dk=np.sqrt(((candxy[:,None,:]-s.xy[keep][None,:,:])**2).sum(-1)).min(1); el=np.flatnonzero(dk>=sep)
    v=np.array([share_net(s,np.vstack([s.Dc[keep],Dcand[q][None]]),np.append(s.nets[keep],s.nets[idx]),s.nets[idx]) for q in el])*100
    k2=np.array(keepn); a=share_net(s,s.Dc[k2],s.nets[k2],s.nets[idx])*100; b=max(v.max(),a)
    w0=share_net(s,s.Dc[keep],s.nets[keep],s.nets[idx])*100 if (s.nets[keep]==s.nets[idx]).any() else 0.0
    return dict(club=name,actual=a,best=b,eff=(a-w0)/(b-w0),rank=1+int((v>a+1e-9).sum()),n=len(el)+1,best_site=cand.address[el[v.argmax()]])
out={}
for s in [Spirit_:=Spec(0,'walk',False,'base'),Spec(1000,'walk',False,'ring1000')]:
    rows=[]
    for n,ex in LATER.items():
        r=strict_one(s,n,ex); mt=mall_test(s,exclude_names=tuple(ex)); mr=mt[mt.club==n].iloc[0]
        r.update(mall_eff=mr.eff,mall_rank=int(mr['rank']),mall_n=int(mr.n),mall_best=mr.best_mall); rows.append(r)
    df=pd.DataFrame(rows); print(s.name); print(df.round(3).to_string(index=False)); df.to_csv(f'out/entrytime_{s.name}.csv',index=False)
