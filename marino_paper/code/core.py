import pickle, numpy as np, pandas as pd
I=pickle.load(open('model_in.pkl','rb'))
clubs,cand,res,W,E,nc=I['clubs'],I['cand'],I['res'],I['W'],I['E'],I['nc']
Wc,Ws=W[:nc],W[nc:]; Ec,Es=E[:nc],E[nc:]
def weights(R):
    m=(res.inside|(res.dist_b<=R)).values
    w=res.floor.values*m
    return w/w.sum()
def alloc(Dm):
    """Dm: clubs x H. returns clubs x H allocation shares (nearest, ties split)."""
    mn=Dm.min(0); t=np.isclose(Dm,mn[None,:],atol=1e-6,rtol=0)
    return t/t.sum(0)
def club_shares(Dm,w): return alloc(Dm)@w
def net_share(Dm,nets,w,net): a=alloc(Dm); return (a[nets==net].sum(0))@w
