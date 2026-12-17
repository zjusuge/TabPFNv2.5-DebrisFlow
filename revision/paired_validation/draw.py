"""Build Fig. 3 with the project plotting style, paired validation design and source-verified design."""
from pathlib import Path
import json, math, random,sys
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, Polygon, Rectangle, FancyBboxPatch, Circle, Ellipse
import matplotlib.patheffects as pe
from style import style
here=Path(__file__).resolve().parents[1]/'rerun_current_figures'/'terrain'
here.mkdir(exist_ok=True,parents=True)
import warnings
from matplotlib import transforms,colors, font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
import io
warnings.filterwarnings("error",message=r"Glyph .* missing from font.*")
def shade(c,l=1.0):
 a=np.array(colors.to_rgb(c))
 return tuple(np.minimum(1,a*l))

style(8)
plt.rcParams.update({'mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic','mathtext.bf':'Arial:bold','mathtext.cal':'Arial','mathtext.sf':'Arial','mathtext.tt':'Arial','svg.fonttype':'none','pdf.fonttype':42,'axes.grid':False})
W,H=1200,1000
inch=6.6
fac=inch*72/W
fig=plt.figure(figsize=(inch,inch*H/W),facecolor='white')
ax=fig.add_axes([0,0,1,1])
ax.set_xlim(0,W);ax.set_ylim(H,0);ax.axis('off')
ink='#102937';muted='#2b5263';navy='#193f69';teal='#006c67';sea='#008477';ocean='#276e9d';soil='#993914';rust='#c25114';gold='#ef9a4f';edge='#86a3ac'
g1='#e4f2ed';b1='#e1edf7';p1='#eee9f2'
purple='#553b71';purple2='#817097';coral='#dc6b22'
def grad(P,first,last,spine=(1,0)):
 a=poly(P,'none')
 xs,ys=zip(*P);x0,x1=min(xs),max(xs);y0,y1=min(ys),max(ys)
 y,x=np.mgrid[0:1:48j,0:1:48j]
 g=x*spine[0]+y*spine[1];g=(g-g.min())/max(g.max()-g.min(),.01)
 v=colors.to_rgb(first)*(1-g[:,:,None])+colors.to_rgb(last)*g[:,:,None]
 ob=ax.imshow(v,extent=(x0,x1,y1,y0),origin='upper',interpolation='bilinear',aspect='auto',zorder=1)
 ob.set_clip_path(a);ob.source_patch=a
 return ob

names=[]
def poly(P,c,e='none',lw=1,alpha=1):
 ob=Polygon(P,closed=True,fc=c,ec=e,lw=lw*fac,joinstyle='round',alpha=alpha);ax.add_patch(ob);return ob
def line(P,c=ink,lw=1.8,ds=None,alpha=1):
 ob=ax.plot(*zip(*P),color=c,lw=lw*fac,solid_capstyle='round',solid_joinstyle='round',linestyle='-' if ds is None else (0,ds),alpha=alpha,zorder=1)[0];return ob
def rect(x,y,w,h,c,e='none',lw=1,r=0,ds=None):
 ob=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size='+str(r),fc=c,ec=e,lw=lw*fac,linestyle='-' if ds is None else (0,ds))
 ax.add_patch(ob);return ob
def oval(x,y,a,b,c,e='none',lw=1,ang=0,alpha=1):
 ob=Ellipse((x,y),2*a,2*b,angle=ang,fc=c,ec=e,lw=lw*fac,alpha=alpha);ax.add_patch(ob);return ob
def dot(x,y,r,c,ec='none',lw=1):return oval(x,y,r,r,c,ec,lw)
def txt(x,y,t,s=19,b=False,col=ink,ha='center',halo=0,ls=1.1,ang=0):
 obj=ax.text(x,y,t,va='center',ha=ha,fontsize=s*fac,fontweight='bold' if b else 'normal',color='#000000',linespacing=ls,rotation=ang,rotation_mode='anchor')
 if halo:obj.set_path_effects([pe.withStroke(linewidth=halo*fac,foreground='white',joinstyle='round')])
 names.append(obj);return obj
def arrow(P,c=muted,lw=2.7,head=10,ds=None):
 x,y=P[-1];x0,y0=P[-2];dx,dy=x-x0,y-y0;d=math.hypot(dx,dy);a,b=dx/d,dy/d
 X,Y=x-a*head,y-b*head
 line(P[:-1]+[(X+a*1.2,Y+b*1.2)],c,lw,ds)
 poly([(x,y),(X+b*head*.44,Y-a*head*.44),(X-b*head*.44,Y+a*head*.44)],c)
def curve(P,c='none',e='none',lw=1,close=False):
 verts=[P[0]];codes=[MPath.MOVETO]
 for a in P[1:]:
  if len(a)==6:verts.extend(list(zip(a[::2],a[1::2])));codes.extend([MPath.CURVE4]*3)
  else:verts.append(a);codes.append(MPath.LINETO)
 if close:verts.append(P[0]);codes.append(MPath.CLOSEPOLY)
 p=PathPatch(MPath(verts,codes),fc=c,ec=e,lw=lw*fac,joinstyle='round',capstyle='round');ax.add_patch(p);return p
def label(P,t,x,y,ha='left',clr=ink,s=20):
 line(P,'white',4);line(P,clr,1.9);dot(*P[-1],4.6,clr,'white',1.8)
 txt(x,y,t,s,True,clr,ha,4.8)
def rock(x,y,h):
 poly([(x-h,y+.3*h),(x-h*.47,y-h*.66),(x+h*.44,y-h*.78),(x+h,y),(x+.73*h,y+h*.47),(x-.51*h,y+.55*h)],'#8c603e')
 poly([(x-h,y+.3*h),(x-h*.47,y-h*.66),(x+h*.44,y-h*.78),(x+.18*h,y+.10*h)],'#edc180')
 poly([(x+.18*h,y+.10*h),(x+h*.44,y-h*.78),(x+h,y),(x+.73*h,y+h*.47)],'#b07e52')
def pathtxt(P,text,x,y,sz=23):
 line(P,'white',5);line(P,'#293d45',2.15)
 dot(*P[-1],4.4,'#202e34','white',1.4)
 txt(x,y,text,sz,True,ha='left')
def disk(x,y,rad,color,off=0,w=0):
 dot(x,y,rad,color,'white',w)
def mark(x,y,k):
 txt(x,y,'('+k+')',29,True,ha='left')
def capsule(x,y,w,h,color,accent):
 rect(x,y,w,h,color,r=h*.22)
 rect(x,y,6.3,h,accent,r=2.9)
def arcseg(x,y,rad,a0,a1,c,lw=3,n=60):
 coords=[(x+rad*math.cos(k),y+rad*math.sin(k)) for k in np.linspace(math.radians(a0),math.radians(a1),n)]
 line(coords,c,lw)
def track(x,y,rad,a0,a1,c,lw=3,n=60):
 coords=[(x+rad*math.cos(k),y+rad*math.sin(k)) for k in np.linspace(math.radians(a0),math.radians(a1),n)]
 arrow(coords[:-4]+coords[-1:],c,lw,10)
def tile(x,y,c1,c2,c3):
 poly([(x-32,y+6),(x-3,y-9),(x+32,y+4),(x+32,y+10),(x+5,y+24),(x-32,y+12)],c2)
 poly([(x-32,y+6),(x+5,y+18),(x+5,y+24),(x-32,y+12)],c3)
 poly([(x-32,y+6),(x-3,y-9),(x+32,y+4),(x+5,y+18)],c1)
def cut(x,y,i):
 # Diagram of each measured variable in the shared vector.
 if i==0:
  tile(x,y,'#86b67d','#43663d','#6b4d35')
  poly([(x-18,y+4),(x-9,y-5),(x+3,y-5),(x+19,y+3),(x+17,y+9),(x+4,y+14),(x-6,y+9)],'#165c52')
  line([(x-18,y+4),(x-9,y-5),(x+3,y-5),(x+19,y+3),(x+17,y+9),(x+4,y+14),(x-6,y+9),(x-18,y+4)],'white',1.5)
  line([(x-6,y-3),(x,y+2),(x+1,y+9),(x+4,y+14)],'#73dfe3',2.1)
 elif i==1:
  tile(x-2,y,'#b2c998','#4d8153','#6b503b')
  poly([(x-31,y+4),(x-6,y-28),(x+18,y+5),(x+6,y+14)],'#80a55d')
  poly([(x-6,y-28),(x-4,y-7),(x+6,y+14),(x+18,y+5)],'#345f45')
  poly([(x-16,y-16),(x-6,y-28),(x+6,y-13),(x-4,y-18),(x-7,y-14)],'#dce6d2')
  line([(x+13,y-28),(x+29,y-28)],navy,1.6)
  line([(x+13,y+8),(x+29,y+8)],navy,1.6)
  for dy in (-28,8):arrow([(x+23,y-10),(x+23,y+dy)],navy,2,7)
 elif i==2:
  tile(x,y,'#99bf75','#355d45','#75533a')
  pts=[(x-8,y-8),(x+9,y-4,x-15,y+5,x+3,y+6),(x+17,y+5,x+8,y+13,x+10,y+15)]
  curve(pts,e='#fafdfa',lw=9);curve(pts,e='#12638b',lw=5)
  for u,v in [(-8,-8),(10,15)]:dot(x+u,y+v,4,'#0d445b','white',1)
 elif i==3:
  tile(x,y,'#8fb1a1','#395953','#6a4c39')
  line([(x+3,y-10),(x-3,y+2),(x+2,y+5),(x-2,y+16)],'#823b2b',3.7)
  for sx,sy in [(-1,-3),(0,7)]:poly([(x+sx,y+sy),(x+sx+6,y+sy-1),(x+sx-1,y+sy+5)],'#823b2b')
  dot(x-21,y+2,3.7,navy)
  line([(x-21,y+2),(x-6,y+2)],navy,1.8)
 elif i==4:
  poly([(x-29,y-17),(x+29,y+9),(x+29,y+16),(x-29,y+16)],'#35604e')
  poly([(x-29,y-17),(x-19,y-21),(x+31,y+3),(x+29,y+9)],'#86b375')
  line([(x-27,y-19),(x+28,y+6)],'#275b88',3.6)
  line([(x-27,y-19),(x+29,y-19)],'#35566e',1.8,(2,2))
  arcseg(x-27,y-19,33,0,24,soil,2.4)
 elif i==5:
  tile(x,y,'#edb56d','#7e482c','#693c2b')
  poly([(x-27,y+6),(x-4,y-17),(x+22,y+7),(x+1,y+15)],'#b8521e')
  poly([(x-27,y+6),(x-4,y-17),(x+1,y+15)],'#d77d30')
  for xx,yy,s in [(-16,3,6),(-10,-4,5),(-4,-9,6),(3,-5,5),(9,3,6),(0,9,5),(-8,6,4),(2,3,4),(18,8,3)]:rock(x+xx,y+yy,s)
def score(x,y):
 # Abstract projection of matched predictions and observed reference.
 for dy,cl in [(0,teal),(37,navy)]:
  dot(x,y+dy,12,cl)
  line([(x+12,y+dy),(x+40,y+dy)],cl,3.5)
  dot(x+43,y+dy,4,cl)
 line([(x+43,y),(x+56,y),(x+56,y+37),(x+43,y+37)],muted,2.5)
def network(x,y):
 # Layered representation and fixed weights. This glyph does not encode a layer count.
 for i,c in enumerate(['#144958','#08756e','#15958b']):
  tx=x+18*i
  poly([(tx,y+11),(tx+15,y),(tx+15,y+56),(tx,y+68)],c,'#063b46',.7)
  poly([(tx+15,y),(tx+19,y+2),(tx+19,y+58),(tx+15,y+56)],'#124552')
  poly([(tx,y+11),(tx+15,y),(tx+19,y+2),(tx+4,y+13)],'#75bbb0')
  for j in range(3):line([(tx+4,y+20+j*14),(tx+11,y+15+j*14)],'#c9edda',2.35)
 # lock spans only the fixed-weight path
 oval(x+57,y+42,10,13,'white','#133649',5)
 rect(x+40,y+40,34,28,'#f6c36c','#15384a',2.3,4)
 dot(x+57,y+51,3,'#233944');line([(x+57,y+51),(x+57,y+58)],'#233944',3.5)
def tuning(x,y):
 # Rotating inner folds surrounded by a circular arrow
 for k in range(3):
  st=-math.pi/2+k*math.tau/3
  phi=np.linspace(st+.067,st+math.tau/3-.067,31)
  A=[(x+26*math.cos(a),y+26*math.sin(a))for a in phi]
  poly(A+[(x+10*math.cos(a),y+10*math.sin(a)) for a in phi[::-1]],['#104978','#526999','#16738b'][k])
 track(x,y,35,-20,280,navy,2.6)
def foldwheel(x,y):
 # Equal catchment folds. One outer test fold per fit.
 arcseg(x,y,93,-65,-22,navy,3)
 arcseg(x,y,93,-8,173,navy,3)
 track(x,y,93,187,239,navy,3)
 for i in range(5):
  start=-math.pi/2 + i*math.tau/5+math.pi/10
  a=np.linspace(start+.024,start+math.tau/5-.024,41)
  pts=[(x+82*math.cos(k),y+82*math.sin(k))for k in a]+[(x+49*math.cos(k),y+49*math.sin(k))for k in a[::-1]]
  col=rust if i==0 else '#195786'
  poly(pts,col)
  for k in np.linspace(a[3],a[-4],6):
   for r in (58,72):
    dot(x+r*math.cos(k),y+r*math.sin(k),3.45,'#ffefc3' if not i else '#caddf5')
 txt(x,y-12,'5 outer',22.5,True);txt(x,y+14,'folds',23,True)
def twin(x,y,which):
 # matched pairs encoded as two linked coloured glyphs, no score heights
 for j in (0,1):
  dy=y+(-16 if j==0 else 16)
  if which==0:
   for i in range(5):dot(x+4.8+13*i,dy,5.4,'#1b5480')
   if j==0:rect(x+65,dy-8,15,15,rust,r=3)
  else:
   if not j:
    for m in range(3):
     cx=x+6+21*m
     poly([(cx,dy-6),(cx+17,dy-11),(cx+17,dy+5),(cx,dy+11)],['#144958','#08756e','#15958b'][m])
   else:
    for dx in (3,35,67):dot(x+dx,dy+8,5.7,navy)
    line([(x+3,dy+4),(x+3,dy-3),(x+67,dy-3),(x+67,dy+4)],navy,2.8)
    line([(x+35,dy+4),(x+35,dy-11)],navy,2.8)
    rect(x+29,dy-14,12,12,navy,r=2)
 line([(x-4,y-16),(x-13,y-16),(x-13,y+16),(x-4,y+16)],ink,2.5)
# Workflow hierarchy: thin boundaries identify stages. Dashed envelopes identify related units.
unit='#8ba1a8';deep='#244865';stitch='#537581';ghost='#f5f9fb';amber='#a44717';peach='#fff1dc'
def box(x,y,w,h,colour,border,r=10,weight=1.95):
 return rect(x,y,w,h,colour,border,weight,r)
def group(x,y,w,h,colour='#fbfdfe',border=stitch):
 return rect(x,y,w,h,colour,border,1.7,13,(4.1,2.7))
def branch(P,c=navy,head=12):
 # white clearance when connecting across an envelope
 line(P,'white',7.3)
 arrow(P,c,3.15,head)
def stripe(x,y,w,h,base,colour):
 box(x,y,w,h,base,colour,12,1.85)
 rect(x+1,y+7,5,h-14,colour,r=2.5)
prefix="Fig03"
from PIL import Image
def watershed():
 asset='relief.png'
 a=np.asarray(Image.open(here/asset).convert("RGBA"))
 x=24
 w=651
 h=w*a.shape[0]/a.shape[1]
 y=195-h*.5
 ax.imshow(a,extent=(x,x+w,y+h,y),origin='upper',interpolation='hanning',aspect='auto',zorder=1)
 coords=json.loads((here/'anchors.json').read_text())
 def point(key):
  u,v=coords[key]
  return (x+w*u,y+h*v)
 slip,apron,flow,mouth,mount=map(point,['source','apron','flow','mouth','hill'])
 downs=[(point(i+'a'),point(i+'b')) for i in ('f','g')]
 for a,b in downs:
  arrow([a,b],"white",2.4,8.2)
 def lead(path):
  line(path,'white',5.1);line(path,'#173441',2.05)
  dot(*path[-1],4.65,'#173441','white',1.65)
 txt(72,34,'Coseismic landslides',23.5,True,ha='left')
 lead([(190,54),(slip[0]-22,54),slip])
 txt(375,34,r'Deposit volume $V_{\mathrm{landslide}}$',23.5,True,ha='left')
 lead([(438,54),(apron[0]-26,54),apron])
 txt(24,321,'Debris flow',23.8,True,ha='left')
 lead([(167,321),(194,321),flow])
 box(166,351,221,43,'#fff4e5','#ab581e',9,1.75)
 txt(180,372.5,r'Outlet volume $V_0$',24,True,ha='left')
 lead([(352,351),(352,338),(mouth[0]-68,338),mouth])
 connection=[mount,(612,98),(694,98)]
 line(connection,'white',6)
 arrow(connection,ink,2.8,12)
 dot(*mount,4.6,'#173441','white',1.65)
def plot_workflow():
 box(6,6,1188,401,'#ffffff','#7d9b96',18,1.65)
 box(6,425,1188,343,'#ffffff','#829aab',18,1.65)
 box(6,786,1188,208,'#ffffff','#8c94a4',18,1.65)
 mark(18,34,'a')
 watershed()
 arrow([(388,372),(425,372)],ink,2.95,12)
 box(426,348,269,50,'#f8fafb','#496673',9,1.75)
 txt(560.5,374,r'$z=\log_{10}[V_0\,/\,(10^4\,\mathrm{m}^3)]$',23.5,True)
 arrow([(696,373),(804,373)],ink,3.1,13)
 txt(937,34,'60 Longmen Shan catchments',24.6,True)
 group(696,59,375,103,'#f5f9fc','#355f83')
 group(1083,59,97,103,'#fff7eb','#a14f1c')
 for i,s in enumerate(['A','H','L','D','J',r'V_{\mathrm{landslide}}']):
  x=736+i*74 if i<5 else 1131
  cut(x,96,i)
  txt(x,138,'$'+s+'$',24.6,True)
 line([(881,163),(881,183)],navy,3)
 dot(881,183,5,navy)
 arrow([(881,183),(814,183),(814,204)],navy,3,11)
 arrow([(881,183),(1014,183),(1014,204)],navy,3,11)
 arrow([(1131,163),(1131,204)],soil,3.2,12)
 for x,code,tint,c in [(814,'Set B',b1,navy),(1062,'Set A',g1,teal)]:
  box(x-107,205,214,87,tint,c,13,2)
  txt(x,232,code,25,True)
  for k in range(5):
   xc=x+(k-2)*29-(14 if code=='Set A' else 0)
   dot(xc,267,10.1,'#1b5480')
  if code=='Set A':rect(x+61,256,22,22,rust,r=3)
 line([(814,294),(814,318),(1062,318),(1062,294)],ink,3)
 dot(939,318,4.5,ink)
 arrow([(939,318),(939,348)],ink,3,12)
 box(805,349,268,46,'#e2edf1','#2a5265',10,2)
 txt(939,372,'Shared outer folds',24.5,True)
 branch([(939,396),(939,416),(1057,416),(1057,448)],navy,13)
 # Training and test paths have distinct destinations in the same outer fold.
 mark(18,455,'b')
 foldwheel(1057,546)
 txt(1057,657,'10 repetitions',23.5,True)
 box(785,508,155,76,'#e7f0f9','#25527e',10,1.85)
 txt(862,530,'Training set',22.9,True)
 txt(862,564,r'$n=48$',23.7)
 arrow([(975,546),(941,546)],navy,3,11)
 line([(784,546),(763,546)],navy,3.5)
 dot(763,546,4.8,navy)
 group(300,440,447,223,'#f9fbfc',stitch)
 line([(763,500),(763,602)],navy,3.3)
 branch([(763,500),(735,500)],navy,10.8)
 branch([(763,602),(735,602)],navy,10.8)
 stripe(313,453,421,91,g1,teal)
 network(325,464)
 txt(415,480,'TabPFN-2.5',25.5,True,ha='left')
 txt(415,517,'Fixed pretrained weights',23.5,False,ha='left')
 stripe(313,558,421,92,b1,navy)
 tuning(363,604)
 txt(415,585,'Ten baseline regressors',24.2,True,ha='left')
 txt(415,622,'Threefold tuning and refit',23.3,False,ha='left')
 line([(312,499),(280,499),(280,603),(312,603)],'white',7.0)
 line([(312,499),(280,499),(280,603),(312,603)],navy,3.1)
 dot(280,532,4.7,navy)
 arrow([(280,532),(250,532)],navy,3.15,12)
 box(25,503,224,58,'#ecf2f2','#365861',11,2)
 txt(137,531,r'Predictions  $\hat{z}_{i}$',24.5,True)
 arrow([(77,562),(77,609)],ink,3.1,12)
 box(25,610,224,59,'#eef3f8','#325779',11,2)
 txt(137,637,r'$R^2$, RMSE, MAE',24,True)
 # Held-out attributes enter prediction. The observed test response enters only at scoring.
 line([(1136,524),(1170,524),(1170,715)],rust,3.15)
 box(920,687,221,55,peach,amber,10,2.05)
 txt(1030,714,r'Test set   $n=12$',23.8,True)
 arrow([(1170,715),(1142,715)],rust,3.2,11)
 group(300,675,447,81,'#fffaf4','#bb6d3c')
 txt(523,696,'Test predictors',23.8,True)
 txt(523,734,r'Observed response $z_i$',23.5,True)
 line([(919,714),(858,714)],rust,3.2)
 dot(858,714,4.6,rust)
 line([(858,696),(858,734)],rust,3.2)
 for y,x in [(696,635),(734,660)]:
  line([(858,y),(x,y)],'white',6.5)
  arrow([(858,y),(x,y)],rust,3.1,11)
 for p in [[(416,696),(263,696),(263,580),(196,580),(196,562)],[(389,734),(196,734),(196,670)]]:
  line(p,'white',6)
  arrow(p,rust,3.2,11)
 branch([(77,670),(77,778),(199,778),(199,803)],navy,12)
 # Aggregation and two distinct families of comparisons.
 mark(18,814,'c')
 box(66,804,285,172,'#f3f7fb','#466783',13,1.85)
 txt(208,827,r'$R^2$ for each test fold',23.5,True)
 for i in range(5):
  x=122+43*i
  dot(x,863,12.6,'#1d5482')
  line([(x,879),(x,882),(208,899)],'#49758a',2.5)
 dot(208,899,4.4,navy)
 txt(208,924,r'Mean $R^2$',24.6,True)
 txt(208,954,'per repetition',23.5)
 line([(352,890),(377,890)],navy,3.1)
 dot(377,890,4.7,navy)
 line([(377,845),(377,936)],navy,3.1)
 group(395,798,451,184,'#f8fbfc',stitch)
 for y,c,first,second in [(845,teal,'Set A vs Set B','Same model'),(936,navy,'TabPFN vs baseline','Same predictors')]:
  branch([(377,y),(407,y)],navy,11)
  stripe(408,y-37,425,74,g1 if c==teal else b1,c)
  twin(441,y,0 if c==teal else 1)
  txt(678,y-15,first,24.1,True)
  txt(678,y+16,second,23.3)
 line([(834,845),(865,845),(865,936),(834,936)],'white',6.5)
 line([(834,845),(865,845),(865,936),(834,936)],navy,3.1)
 dot(865,890,4.5,navy)
 arrow([(865,890),(901,890)],navy,3.1,12)
 box(902,801,272,109,'#eef0f8','#454975',12,1.95)
 txt(1038,825,'Wilcoxon',24.1,True)
 txt(1038,856,'signed-rank test',24,True)
 txt(1038,887,'10 paired differences',22.7)
 arrow([(1038,911),(1038,928)],purple,3.1,12)
 box(902,929,272,47,'#f5eef5','#6e537b',12,1.95)
 txt(1038,952,'Holm correction',23.7,True)
plot_workflow()
def output():
 fig.set_dpi(220)
 fig.canvas.draw()
 bbox=[];rd=fig.canvas.get_renderer()
 ratio=W/fig.bbox.width
 for ob in names:
  assert colors.to_hex(ob.get_color())=='#000000'
  x,y,wi,he=ob.get_window_extent(rd).bounds
  bbox.append([ob.get_text(),x*ratio,H-(y+he)*ratio,wi*ratio,he*ratio])
 for i,(a,x,y,l,h) in enumerate(bbox):
  if x<0 or y<0 or x+l>W or y+h>H:raise ValueError(('bounds',a))
  for b,xx,yy,ll,hh in bbox[:i]:
   if min(xx+ll,x+l)-max(xx,x)>0.4 and min(yy+hh,y+h)-max(yy,y)>0.9:raise ValueError(('overlap',a,b))
 (here/(prefix+'_boxes.json')).write_text(json.dumps(bbox,ensure_ascii=False),'utf-8')
 assert len(names)==len(ax.texts)
 assert min(t.get_fontsize() for t in names)>8.8
 print('Font range in points',min(t.get_fontsize() for t in names),max(t.get_fontsize() for t in names),len(names),'labels')
 fig.savefig(here/(prefix+'_preview.png'),dpi=300)
 if 'release' in sys.argv:
  fig.savefig(here.parent/(prefix+'.jpg'),dpi=900,format='jpg',pil_kwargs={'quality':98,'subsampling':0,'optimize':True})
  fig.savefig(here/(prefix+'.pdf'),format='pdf',dpi=760,metadata={'Title':'Paired validation in the Longmen Shan | Schematic terrain'})
  fig.savefig(here/(prefix+'.svg'),format='svg',dpi=680)
 plt.close(fig)
output()
