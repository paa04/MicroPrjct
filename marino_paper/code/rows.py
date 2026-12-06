import pickle,numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import dijkstra
_g=None
def walk_rows(xy, res_xy):
    global _g
    if _g is None: _g=pickle.load(open('graph.pkl','rb')); _g['tree']=cKDTree(_g['xy'])
    ds,is_=_g['tree'].query(xy); dd,id_=_g['tree'].query(res_xy)
    out=dijkstra(_g['M'],directed=True,indices=is_)[:,id_]
    return out+ds[:,None]+dd[None,:], ds
