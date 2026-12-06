import pickle, numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import dijkstra
from pyproj import Transformer
g=pickle.load(open('graph.pkl','rb')); D=pickle.load(open('data.pkl','rb'))
tr=Transformer.from_crs(4326,32637,always_xy=True)
res,bd,B=D['res'],D['bd'],D['B']
clubs=pd.read_csv('inputs/repo/data/clubs_reviewed.csv')
clubs=clubs[(clubs.eligible=='yes')&(clubs.network!='Мисс Фитнес')].reset_index(drop=True)
clubs['x'],clubs['y']=tr.transform(clubs.lon.values,clubs.lat.values)
clubs['inside']=clubs.scope=='inside'
net_map={'Spirit Fitness':'Spirit'}; clubs['net']=clubs.network.replace(net_map)
cand=bd[bd.building.isin(['retail','commercial'])&bd.inside&(bd.area>=1000)].copy().reset_index(drop=True)
dmin=np.sqrt(((cand[['x','y']].values[:,None,:]-clubs[['x','y']].values[None,:,:])**2).sum(-1)).min(1)
cand['near_club_m']=dmin
tree=cKDTree(g['xy'])
def snap(xy):
    d,i=tree.query(xy); return d,i
src=np.vstack([clubs[['x','y']].values,cand[['x','y']].values])
ds,is_=snap(src); dd,id_=snap(res[['x','y']].values)
print('snap max clubs/cand',ds[:len(clubs)].max().round(1),ds[len(clubs):].max().round(1),'demand max',dd.max().round(1), 'demand >100m',(dd>100).mean())
u,inv=np.unique(is_,return_inverse=True)
out=dijkstra(g['M'],directed=True,indices=u)[:,id_]
W=out[inv]+ds[:,None]+dd[None,:]
E=np.sqrt(((src[:,None,:]-res[['x','y']].values[None,:,:])**2).sum(-1))
print('inf',np.isinf(W).sum(), 'ratio walk/eucl median',np.nanmedian(W/np.maximum(E,1)).round(2))
cand['snap_m']=ds[len(clubs):]
pickle.dump(dict(clubs=clubs,cand=cand,res=res,B=B,W=W,E=E,nc=len(clubs)),open('model_in.pkl','wb'))
print(clubs[['net','name','inside']].to_string()); print(len(cand),'candidates')
