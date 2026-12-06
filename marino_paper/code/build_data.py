"""Build demand points, clubs and candidate sites in EPSG:32637."""
import json, sys, numpy as np, pandas as pd, pickle
import shapely
from shapely.geometry import shape, Point
from shapely.ops import transform
from pyproj import Transformer
MP='inputs/marino_project'; TP='inputs/repo'
tr=Transformer.from_crs(4326,32637,always_xy=True).transform
inv=Transformer.from_crs(32637,4326,always_xy=True).transform
B=transform(tr,shape(json.load(open(f'{MP}/cache/boundary.geojson'))['features'][0]['geometry']))
ab=json.load(open(f'{MP}/cache/address_buildings.geojson'))['features']
lev=pd.read_csv(f'{TP}/data/economy/housing.csv'); lev['v']=pd.to_numeric(lev.value,errors='coerce')
levmap=dict(zip(lev.osm_id,lev.v))
rows=[]
for f in ab:
    p=f['properties']; g=transform(tr,shape(f['geometry']))
    rp=g.representative_point()
    rows.append(dict(osm_id=p['osm_id'],building=p['building'],address=p['address'],name=p['name'],
        area=g.area,x=rp.x,y=rp.y,levels=levmap.get('way/'+str(p['osm_id'])),inside=B.contains(rp),dist_b=0 if B.contains(rp) else B.exterior.distance(rp)))
bd=pd.DataFrame(rows)
res=bd[bd.building.isin(['apartments','residential','dormitory'])&(bd.area>=30)].copy()
res['levels']=pd.to_numeric(res.levels,errors='coerce')
res.loc[~res.levels.between(1,80),'levels']=np.nan
res['levels_obs']=res.levels.notna()
res['levels']=res.levels.fillna(res.levels.median())
res['floor']=res.area*res.levels
print('residential',len(res),'inside',res.inside.sum(),'levels observed',res.levels_obs.mean().round(3))
print('outside rings', [(r,int(((~res.inside)&(res.dist_b<=r)).sum())) for r in (500,1000,1500,2000)])
# compare with team 365 buildings
tb=json.load(open(f'{MP}/cache/buildings.geojson'))['features']; print('team buildings',len(tb))
com=bd[bd.building.isin(['retail','commercial','office'])].copy()
print('commercial inside',(com.inside).sum(),'>=1000m2',((com.inside)&(com.area>=1000)).sum(),'>=1100',((com.inside)&(com.area>=1100)).sum())
print(com[(com.inside)&(com.area>=1000)][['building','address','name','area']].sort_values('area',ascending=False).to_string())
pickle.dump(dict(B=B,res=res,bd=bd),open('data.pkl','wb'))
