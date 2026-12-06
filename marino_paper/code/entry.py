from core import *
M=pickle.load(open('malls_W.pkl','rb')); m=M['m']
nets=clubs.net.values
# unified site list: general candidates (>=50m from clubs) + free malls not already in cand
far=cand.near_club_m.values>=50
sites=pd.DataFrame(dict(label=cand.address.values[far],name=cand.name.fillna('').values[far],x=cand.x.values[far],y=cand.y.values[far],mall=False))
Wsite=Ws[far]
for q in range(len(m)):
    if m.club_i[q]>=0: continue
    dd=np.hypot(sites.x-m.x[q],sites.y-m.y[q])
    if (dd<60).any(): sites.loc[dd<60,'mall']=True; sites.loc[dd<60,'name']=m.name[q]; continue
    sites.loc[len(sites)]=dict(label=m.address[q],name=m.name[q],x=m.x[q],y=m.y[q],mall=True); Wsite=np.vstack([Wsite,M['Wm'][q][None]])
print(len(sites),'sites; malls:',sites[sites.mall][['label','name']].values.tolist())
def entry_table(net,R):
    w=weights(R); A=alloc(Wc); before=(A[nets==net].sum(0))@w
    rows=[]
    for s in range(len(sites)):
        Dm=np.vstack([Wc,Wsite[s][None]]); A2=alloc(Dm)
        new=A2[-1]@w; after=(A2[:-1][nets==net].sum(0)+A2[-1])@w
        donors=(A-A2[:-1])@w
        rows.append(dict(site=s,label=sites.label[s],name=sites.name[s],mall=sites.mall[s],gross=new*100,net=(after-before)*100,cannib=(new-(after-before))*100,
            top_donor=clubs.name[np.argmax(donors)],top_donor_pp=donors.max()*100))
    return before*100,pd.DataFrame(rows).sort_values('net',ascending=False)
pd.set_option('display.width',250)
if __name__=='__main__':
  for net in ['DDX','Spirit']:
    for R in [0,1000]:
        b,t=entry_table(net,R); print(f'=== {net} R={R} before={b:.2f}')
        print(t.head(8).round(2).to_string(index=False)); print(t[t.mall].round(2).to_string(index=False))
pickle.dump(dict(sites=sites,Wsite=Wsite),open('sites.pkl','wb'))
