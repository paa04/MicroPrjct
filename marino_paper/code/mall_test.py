from core import *; from rows import walk_rows
m=pickle.load(open('malls.pkl','rb')).reset_index(drop=True)
Wm,snap=walk_rows(m[['x','y']].values,res[['x','y']].values); print('snap',snap.round(0))
Em=np.sqrt(((m[['x','y']].values[:,None,:]-res[['x','y']].values[None,:,:])**2).sum(-1))
pickle.dump(dict(m=m,Wm=Wm,Em=Em),open('malls_W.pkl','wb'))
nets=clubs.net.values
def mall_test(R, exclude=()):
    w=weights(R); rows=[]
    for k,ci in enumerate(m.club_i):
        if ci<0: continue
        keep=np.array([j!=ci and j not in exclude for j in range(nc)])
        occupied={c for c in m.club_i if c>=0 and c!=ci and c not in exclude}
        opts=[q for q in range(len(m)) if m.club_i[q] not in occupied]
        vals={q:net_share(np.vstack([Wc[keep],Wm[q][None]]),np.append(nets[keep],nets[ci]),w,nets[ci])*100 for q in opts}
        best=max(vals,key=vals.get); rank=1+sum(v>vals[k]+1e-9 for v in vals.values())
        rows.append(dict(R=R,club=clubs.name[ci],actual=vals[k],best=vals[best],best_mall=m.name[best] or m.address[best],rank=rank,n=len(opts),ratio=vals[k]/vals[best]))
    return pd.DataFrame(rows)
pd.set_option('display.width',250)
for R in [0,1000]:
    print(mall_test(R).round(2).to_string(index=False))
# sequential: DDX Экран at its entry (Dec 2022): Люблю Молл not yet open
i_ll=list(clubs.name).index('DDX Братиславская Люблю Молл')
for R in [0,1000]:
    print('Entry-time (Люблю Молл absent):'); print(mall_test(R,exclude=(i_ll,)).round(2).to_string(index=False))
