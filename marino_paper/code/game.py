from core import *
S=pickle.load(open('sites.pkl','rb')); sites,Wsite=S['sites'],S['Wsite']
nets=clubs.net.values; n=len(sites)
def payoffs(R):
    w=weights(R); A=alloc(Wc)
    b={k:(A[nets==k].sum(0))@w for k in ['DDX','Spirit']}
    PD=np.full((n+1,n+1),np.nan); PS=np.full((n+1,n+1),np.nan)  # index n = no entry
    for i in range(n+1):
        for j in range(n+1):
            if i==j and i<n: continue
            rows=[Wc]; nn=list(nets)
            if i<n: rows.append(Wsite[i][None]); nn.append('DDX')
            if j<n: rows.append(Wsite[j][None]); nn.append('Spirit')
            A2=alloc(np.vstack(rows)); nn=np.array(nn)
            PD[i,j]=((A2[nn=='DDX'].sum(0))@w-b['DDX'])*100; PS[i,j]=((A2[nn=='Spirit'].sum(0))@w-b['Spirit'])*100
    return PD,PS,b
def analyse(R):
    PD,PS,b=payoffs(R); L=lambda i: 'не входит' if i==n else sites.label[i]
    print(f'##### R={R} base DDX {b["DDX"]*100:.2f} Spirit {b["Spirit"]*100:.2f}')
    # mandatory entry Nash
    E=[]
    for i in range(n):
        for j in range(n):
            if i==j: continue
            if PD[i,j]>=np.nanmax(PD[:n,j])-1e-9 and PS[i,j]>=np.nanmax(PS[i,:n])-1e-9: E.append((i,j))
    print('Nash (both enter):'); [print('  DDX',L(i),'| Spirit',L(j),round(PD[i,j],2),round(PS[i,j],2)) for i,j in E]
    # Stackelberg DDX leader
    def follower_S(i): j=np.nanargmax(PS[i,:n]); return j
    def follower_D(j): return np.nanargmax(PD[:n,j])
    vals=[(PD[i,follower_S(i)],i) for i in range(n)]; v,i=max(vals); j=follower_S(i)
    print('Stackelberg DDX leads:',L(i),'-> Spirit',L(j),round(PD[i,j],2),round(PS[i,j],2))
    vals=[(PS[follower_D(j),j],j) for j in range(n)]; v,j=max(vals); i=follower_D(j)
    print('Stackelberg Spirit leads:',L(j),'-> DDX',L(i),round(PD[i,j],2),round(PS[i,j],2))
    # DDX alone and Spirit's reaction to DDX at best single
    i=np.nanargmax(PD[:n,n]); j=follower_S(i)
    print('DDX alone best',L(i),round(PD[i,n],2),'; Spirit BR to it',L(j),'-> DDX',round(PD[i,j],2),'Spirit',round(PS[i,j],2))
    j0=np.nanargmax(PS[n,:n]); print('Spirit alone best',L(j0),round(PS[n,j0],2))
    return PD,PS
out={}
for R in [0,1000]: out[R]=analyse(R)
pickle.dump(out,open('game.pkl','wb'))
