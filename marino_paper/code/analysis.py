"""All results for the paper. Spec: demand ring R (m), distance metric, market composition."""
import json
from core import *
M=pickle.load(open('malls_W.pkl','rb')); m=M['m'].reset_index(drop=True)
S=pickle.load(open('sites.pkl','rb')); sites,Wsite=S['sites'],S['Wsite']
RXY=res[['x','y']].values
def eu(xy): return np.sqrt(((xy[:,None,:]-RXY[None,:,:])**2).sum(-1))
Ec_=eu(clubs[['x','y']].values); Em_=eu(m[['x','y']].values); Esite_=eu(sites[['x','y']].values)
PREMIUM=['Magneto Fitness Марьино','Kometa.fit Марьино','World Class Каширский']
class Spec:
    def __init__(s,R=0,metric='walk',drop_premium=False,name=''):
        s.R,s.metric,s.drop,s.name=R,metric,drop_premium,name
        keep=~clubs.name.isin(PREMIUM).values if drop_premium else np.ones(nc,bool)
        s.ci=np.flatnonzero(keep)
        s.Dc=(Wc if metric=='walk' else Ec_)[keep]; s.Dm=(M['Wm'] if metric=='walk' else Em_); s.Ds=(Wsite if metric=='walk' else Esite_)
        s.nets=clubs.net.values[keep]; s.names=clubs.name.values[keep]; s.inside=clubs.inside.values[keep]
        s.xy=clubs[['x','y']].values[keep]; s.w=weights(R)
def share_net(s,Dm,nets,net): return net_share(Dm,nets,s.w,net)
def mall_test(s,exclude_names=()):
    rows=[]; local=[list(s.names).index(n) if n in s.names else -1 for n in clubs.name]
    tenant=[ (list(s.names).index(clubs.name[c]) if (c>=0 and clubs.name[c] in s.names) else -1) for c in m.club_i]
    for k,ci in enumerate(tenant):
        if ci<0 or s.names[ci] in exclude_names: continue
        keep=np.array([j!=ci and s.names[j] not in exclude_names for j in range(len(s.names))])
        occ={t for t in tenant if t>=0 and t!=ci and s.names[t] not in exclude_names}
        opts=[q for q in range(len(m)) if tenant[q] not in occ]
        v={q:share_net(s,np.vstack([s.Dc[keep],s.Dm[q][None]]),np.append(s.nets[keep],s.nets[ci]),s.nets[ci])*100 for q in opts}
        b=max(v,key=v.get); alt=[v[q] for q in opts if q!=k]
        w0=share_net(s,s.Dc[keep],s.nets[keep],s.nets[ci])*100 if (s.nets[keep]==s.nets[ci]).any() else 0.0
        rows.append(dict(club=s.names[ci],net=s.nets[ci],mall=m.name[k] or 'MARi',actual=v[k],best=v[b],best_mall=m.name[b] or 'MARi',
            rank=1+sum(x>v[k]+1e-9 for x in v.values()),n=len(opts),ratio=v[k]/v[b],alt_mean_ratio=np.mean(alt)/v[b],eff=(v[k]-w0)/(v[b]-w0),alt_eff=(np.mean(alt)-w0)/(v[b]-w0)))
    return pd.DataFrame(rows)
def strict_test(s,sep=50):
    rows=[]
    candxy=cand[['x','y']].values; Dcand=(Ws if s.metric=='walk' else eu(candxy))
    for i in np.flatnonzero(s.inside):
        keep=np.arange(len(s.names))!=i
        dk=np.sqrt(((candxy[:,None,:]-s.xy[keep][None,:,:])**2).sum(-1)).min(1); el=np.flatnonzero(dk>=sep)
        v=np.array([share_net(s,np.vstack([s.Dc[keep],Dcand[q][None]]),np.append(s.nets[keep],s.nets[i]),s.nets[i]) for q in el])*100
        a=share_net(s,s.Dc,s.nets,s.nets[i])*100; b=max(v.max(),a)
        w0=share_net(s,s.Dc[keep],s.nets[keep],s.nets[i])*100 if (s.nets[keep]==s.nets[i]).any() else 0.0
        bx=candxy[el[v.argmax()]]
        rows.append(dict(club=s.names[i],net=s.nets[i],actual=a,best=b,regret=b-a,ratio=a/b,rank=1+int((v>a+1e-9).sum()),n=len(el)+1,
            alt_mean_ratio=v.mean()/b,best_site=cand.address[el[v.argmax()]],best_dist_m=float(np.hypot(*(bx-s.xy[i]))),
            without=w0,eff=(a-w0)/(b-w0),alt_eff=float(np.mean(v-w0))/(b-w0),share_better=float((v>a+1e-9).mean())))
    return pd.DataFrame(rows)
def entry(s,net):
    A=alloc(s.Dc); before=(A[s.nets==net].sum(0))@s.w; rows=[]
    for q in range(len(sites)):
        A2=alloc(np.vstack([s.Dc,s.Ds[q][None]])); g=A2[-1]@s.w; aft=(A2[:-1][s.nets==net].sum(0)+A2[-1])@s.w
        don=(A-A2[:-1])@s.w
        d={f'from_{s.names[j]}':don[j]*100 for j in range(len(s.names)) if don[j]>1e-6}
        rows.append(dict(site=q,label=sites.label[q],name=sites.name[q],mall=bool(sites.mall[q]),gross=g*100,net_gain=(aft-before)*100,cannib=(g-(aft-before))*100,**d))
    return before*100,pd.DataFrame(rows).sort_values('net_gain',ascending=False).fillna(0)
def game(s):
    n=len(sites); A=alloc(s.Dc); b={k:(A[s.nets==k].sum(0))@s.w for k in ['DDX','Spirit']}
    PD=np.full((n+1,n+1),np.nan); PS=PD.copy()
    for i in range(n+1):
        for j in range(n+1):
            if i==j and i<n: continue
            rows=[s.Dc]; nn=list(s.nets)
            if i<n: rows.append(s.Ds[i][None]); nn.append('DDX')
            if j<n: rows.append(s.Ds[j][None]); nn.append('Spirit')
            A2=alloc(np.vstack(rows)); nn=np.array(nn)
            PD[i,j]=((A2[nn=='DDX'].sum(0))@s.w-b['DDX'])*100; PS[i,j]=((A2[nn=='Spirit'].sum(0))@s.w-b['Spirit'])*100
    L=lambda i:'—' if i==n else sites.label[i]
    nash=[(i,j) for i in range(n) for j in range(n) if i!=j and PD[i,j]>=np.nanmax(PD[:n,j])-1e-9 and PS[i,j]>=np.nanmax(PS[i,:n])-1e-9]
    brS=lambda i:int(np.nanargmax(PS[i,:n])); brD=lambda j:int(np.nanargmax(PD[:n,j]))
    iL=max(range(n),key=lambda i:PD[i,brS(i)]); jL=brS(iL)
    i1=int(np.nanargmax(PD[:n,n])); j1=brS(i1)
    out=dict(nash=[dict(ddx=L(i),spirit=L(j),ddx_pp=PD[i,j],spirit_pp=PS[i,j]) for i,j in nash],
        stackelberg=dict(ddx=L(iL),spirit=L(jL),ddx_pp=PD[iL,jL],spirit_pp=PS[iL,jL]),
        alone=dict(ddx=L(i1),ddx_pp=PD[i1,n],spirit_reply=L(j1),ddx_after_reply=PD[i1,j1],spirit_pp=PS[i1,j1]),
        spirit_alone=dict(site=L(int(np.nanargmax(PS[n,:n]))),pp=float(np.nanmax(PS[n,:n]))))
    a=out['alone']; st=out['stackelberg']
    out['p_threshold']=(a['ddx_pp']-st['ddx_pp'])/(a['ddx_pp']-a['ddx_after_reply']) if a['ddx']!=st['ddx'] else None
    return out,PD,PS
