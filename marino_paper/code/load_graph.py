import sys, time, pickle, numpy as np
import networkx as nx
from scipy.sparse import coo_matrix
t=time.time()
G=nx.read_graphml(sys.argv[1])
print('loaded',G.number_of_nodes(),G.number_of_edges(),time.time()-t, G.graph.get('crs'))
nodes=list(G.nodes); idx={n:i for i,n in enumerate(nodes)}
xy=np.array([(float(G.nodes[n]['x']),float(G.nodes[n]['y'])) for n in nodes])
r=[];c=[];w=[]
for a,b,d in G.edges(data=True):
    i,j=idx[a],idx[b]
    if i==j: continue
    L=float(d['length']); r+= [i,j]; c+=[j,i]; w+=[L,L]
M=coo_matrix((w,(r,c)),shape=(len(nodes),len(nodes))).tocsr()
M.sum_duplicates()
# keep min for duplicates: rebuild via minimum
import scipy.sparse as sp
coo=coo_matrix((w,(r,c)),shape=(len(nodes),len(nodes)))
order=np.lexsort((coo.data,coo.col,coo.row))
rr,cc,ww=coo.row[order],coo.col[order],coo.data[order]
keep=np.r_[True,(rr[1:]!=rr[:-1])|(cc[1:]!=cc[:-1])]
M=coo_matrix((ww[keep],(rr[keep],cc[keep])),shape=coo.shape).tocsr()
pickle.dump(dict(xy=xy,M=M,crs=G.graph.get('crs')),open(sys.argv[2],'wb'))
print('saved',time.time()-t)
