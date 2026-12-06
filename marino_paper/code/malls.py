from core import *
nets=clubs.net.values
# mall candidates: shop=mall osm ids + MARi + Экран
mall_ids=[27780732,27811776,27811815,29451041,45016931,47978477,160282318]
extra=['Поречная улица, 10','Новочеркасский бульвар, 21А']
D=pickle.load(open('data.pkl','rb')); bd=D['bd']
m=bd[bd.osm_id.astype(str).isin([str(i) for i in mall_ids])|bd.address.isin(extra)&bd.building.isin(['retail','commercial'])]
m=m[m.inside].drop_duplicates('osm_id')
print(m[['osm_id','address','name','area','x','y']].to_string())
# compute distances for malls: reuse cand if present else nearest cand
from scipy.spatial import cKDTree
t=cKDTree(cand[['x','y']].values); d,i=t.query(m[['x','y']].values)
print('match to cand dist',d.round(1)); m=m.assign(ci=i)
# which club is in which mall (within 120 m)
cd=np.sqrt(((m[['x','y']].values[:,None,:]-clubs[['x','y']].values[None,:,:])**2).sum(-1))
m['club']=[clubs.name[j] if cd[k,j]<150 else '' for k,j in enumerate(cd.argmin(1))]
m['club_i']=[j if cd[k,j]<150 else -1 for k,j in enumerate(cd.argmin(1))]
print(m[['address','name','club']].to_string())
pickle.dump(m,open('malls.pkl','wb'))
