from analysis import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MP
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
import os; os.makedirs('fig',exist_ok=True)
B=pickle.load(open('data.pkl','rb'))['B']
x0,y0=B.bounds[0],B.bounds[1]
def K(x,y): return (np.asarray(x)-x0)/1000,(np.asarray(y)-y0)/1000
def base(ax,pad=0.35):
    bx,by=B.exterior.xy; ax.plot(*K(bx,by),color='k',lw=1)
    X0,Y0,X1,Y1=B.bounds; ax.set_xlim((X0-x0)/1000-pad,(X1-x0)/1000+pad); ax.set_ylim((Y0-y0)/1000-pad,(Y1-y0)/1000+pad)
    ax.set_aspect('equal'); ax.set_xlabel('км'); ax.set_ylabel('км')
s=Spec(0); A=alloc(s.Dc); owner=A.argmax(0)
inside=res.inside.values
COL={'DDX':'#1f5fa8','Spirit':'#d9822b'}
others=[i for i in range(nc) if s.nets[i] not in COL]
pal=plt.cm.Greys(np.linspace(.25,.6,len(others)))
cmap={i:(COL[s.nets[i]] if s.nets[i] in COL else pal[k]) for k,i in enumerate(others)}
for i in range(nc):
    if s.nets[i] in COL: cmap[i]=COL[s.nets[i]]
# Fig 1 market & catchments
fig,ax=plt.subplots(figsize=(7.2,5.0),layout='constrained'); base(ax)
sz=res.floor.values/res.floor.values[inside].max()*40+2
ax.scatter(*K(res.x[inside],res.y[inside]),s=sz[inside],c=[cmap[o] for o in owner[inside]],alpha=.75,lw=0)
M=pickle.load(open('malls_W.pkl','rb'))['m']
for q in range(len(M)):
    occ=M.club_i[q]>=0
    ax.scatter(*K(M.x[q],M.y[q]),marker='s',s=110,facecolor='none' if occ else 'white',edgecolor='#2a9d4b',lw=1.6,zorder=4)
lab={}
for i in range(nc):
    if not clubs.inside[i] and np.hypot(clubs.x[i]-B.centroid.x,clubs.y[i]-B.centroid.y)>4000: continue
    c=COL.get(s.nets[i],'#333')
    ax.scatter(*K(clubs.x[i],clubs.y[i]),marker='o' if s.nets[i] in COL else 'X',s=55,c=c,edgecolor='white',lw=.8,zorder=5)
short={'DDX Марьино Экран':'DDX Экран','DDX Братиславская Люблю Молл':'DDX Люблю Молл','Spirit Fitness Марьино':'Spirit','Kometa.fit Марьино':'Kometa',
 'Magneto Fitness Марьино':'Magneto','Z Fitness Братиславская':'Z Fitness','Академия спорта':'Академия Спорта','СССР Марьино':'СССР','Территория Фитнеса Братиславская':'Терр. фитнеса'}
off={'DDX Экран':(-.2,-.28),'DDX Люблю Молл':(-1.27,-.05),'Spirit':(.08,-.25),'Kometa':(.1,-.2),'Magneto':(.1,.08),'Z Fitness':(.08,.1),'Академия Спорта':(-.3,.12),'СССР':(-.45,.12),'Терр. фитнеса':(-.2,.12)}
for i in range(nc):
    n=short.get(clubs.name[i]);
    if n: X,Y=K(clubs.x[i],clubs.y[i]); ax.text(X+off[n][0],Y+off[n][1],n,fontsize=7.5,weight='bold' if s.nets[i] in COL else None)
S=pickle.load(open('sites.pkl','rb'))['sites']; r=S[S.label=='Новомарьинская улица, 20'].iloc[0]
ax.scatter(*K(r.x,r.y),marker='*',s=180,c='#c0392b',zorder=6,edgecolor='white')
ax.text(*(np.array(K(r.x,r.y))+[.1,.1]),'Новомарьинская, 20',color='#c0392b',fontsize=7.5)
from matplotlib.lines import Line2D
h=[Line2D([],[],marker='o',ls='',c=COL['DDX'],label='DDX: клубы и зоны'),Line2D([],[],marker='o',ls='',c=COL['Spirit'],label='Spirit: клуб и зона'),
   Line2D([],[],marker='X',ls='',c='#333',label='Другие клубы (зоны — оттенки серого)'),Line2D([],[],marker='s',ls='',mfc='none',mec='#2a9d4b',label='Торговые центры'),
   Line2D([],[],marker='*',ls='',c='#c0392b',ms=10,label='Лучшая точка для нового клуба')]
ax.legend(handles=h,loc='lower right',fontsize=7,framealpha=.9)
fig.savefig('fig/market.png',dpi=220); plt.close()
# Fig 2 efficiency
st=pd.read_csv('out/strict_base.csv'); st['n2']=st.club.map(short); st=st.sort_values('ratio')
mt=pd.read_csv('out/mall_base.csv'); mr=dict(zip(mt.club.map(short),mt.ratio))
fig,ax=plt.subplots(figsize=(6.6,3.8),layout='constrained'); yy=np.arange(len(st))
ax.hlines(yy,st.alt_mean_ratio*100,st.ratio*100,color='#bbb',lw=2)
ax.scatter(st.alt_mean_ratio*100,yy,c='#999',s=30,label='Средняя альтернативная площадка',zorder=3)
ax.scatter(st.ratio*100,yy,c='#1f5fa8',s=40,label='Фактический адрес, все 40 зданий',zorder=4)
mm=[mr.get(n,np.nan)*100 for n in st.n2]; ax.scatter(mm,yy,marker='s',facecolor='none',edgecolor='#2a9d4b',s=55,lw=1.5,label='Фактический ТЦ среди свободных ТЦ',zorder=5)
ax.set_yticks(yy,st.n2); ax.set_xlabel('Доля от лучшего доступного прироста спроса сети, %'); ax.set_xlim(0,105)
ax.axvline(100,color='k',lw=.6,ls=':'); ax.legend(fontsize=7,loc='upper center',bbox_to_anchor=(0.45,-0.2),ncol=2,frameon=False); ax.grid(axis='x',alpha=.3)
fig.savefig('fig/efficiency.png',dpi=220); plt.close()
# Fig 3 entry game
eD=pd.read_csv('out/entry_DDX_base.csv'); Sxy=S.set_index(S.index)
fig,axs=plt.subplots(1,2,figsize=(7.4,2.75),layout='constrained')
lbl=lambda L: S[S.label==L].iloc[0]
for ax,(title,d,sp) in zip(axs,[('DDX открывает Новомарьинскую, 20;\nSpirit отвечает Маршала Голованова, 5','Новомарьинская улица, 20','улица Маршала Голованова, 5'),
                              ('DDX открывает Марьинский б-р, 7;\nSpirit отвечает Новомарьинской, 20','Марьинский бульвар, 7','Новомарьинская улица, 20')]):
    base(ax,.2); ax.set_title(title,fontsize=8)
    v=eD.set_index('label').net_gain
    ax.scatter(*K(S.x,S.y),s=np.clip(S.label.map(v).values,0,None)*9+4,c='#cfd8e3',edgecolor='#7d8ca3',lw=.5)
    for i in range(nc):
        if s.nets[i] in COL: ax.scatter(*K(clubs.x[i],clubs.y[i]),c=COL[s.nets[i]],s=30,edgecolor='white',zorder=4)
    a=lbl(d); b=lbl(sp)
    ax.scatter(*K(a.x,a.y),marker='*',s=200,c=COL['DDX'],edgecolor='white',zorder=6); ax.scatter(*K(b.x,b.y),marker='*',s=200,c=COL['Spirit'],edgecolor='white',zorder=6)
    ax.set_xlabel('')
fig.savefig('fig/game.png',dpi=220); plt.close()
print('ok')
