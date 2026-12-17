"""A reproducible illustrative mountain catchment, in dimensionless local coordinates.
No geospatial observations or external imagery. Run python terrain.py 3840 to regenerate.
x increases downstream, y toward the viewer, z up. Coordinates are for illustration only.
"""
from pathlib import Path
from time import time
import sys, math, json
import numpy as np
from scipy.ndimage import gaussian_filter as blur
from numba import njit,prange
from PIL import Image
root=Path(__file__).resolve().parents[1]/'rerun_current_figures'/'terrain'
root.mkdir(exist_ok=True,parents=True)
t0=time()
def log(*a):print(round(time()-t0,1),*a,flush=True)
N=int(sys.argv[1]) if len(sys.argv)>1 else 3840
P=N-1
M=int(.49*P)
sn=.589
cs=(1-sn*sn)**.5
rng=np.random.default_rng(30218)
seed=rng.standard_normal((256,256)).astype('f')
@njit(cache=True)
def n(x,y):
 i=math.floor(x);j=math.floor(y);a=x-i;b=y-j
 a=a*a*(3-2*a);b=b*b*(3-2*b)
 return (1-b)*((1-a)*seed[j%256,i%256]+a*seed[j%256,(i+1)%256])+b*((1-a)*seed[(j+1)%256,i%256]+a*seed[(j+1)%256,(i+1)%256])
@njit(cache=True)
def ramp(a):return min(1.,max(0.,a))
@njit(cache=True)
def smooth(x):
 t=ramp(x)
 return t*t*(3-2*t)
@njit(cache=True)
def stream(x):
 return .130+.094*x+.325*x**2+.029*math.sin(19*x+.6)+.009*math.sin(42*x+.3)+.0012*math.sin(94*x+1)
@njit(cache=True)
def floor(x):
 return .034+.061*(.82-x)+.06*(.82-x)**2
@njit(cache=True)
def width(x):
 return (.009+.024*x**.9+.028*smooth((x-.73)/.092))*(.05+.95*smooth((x-.114)/.166))*(1+.14*math.sin(45*x-1))
@njit(cache=True)
def edge(x):
 f=.266+.196*x-.89*max(0.,x-.804)+.004*math.sin(17*x)+.002*math.sin(45*x)
 b=.008+.106*x+max(0.,.205-x)*.9+.61*max(0.,x-.799)
 return b,f
@njit(cache=True)
def rockslide(k,t):
 if k==0:return .179+.129*t+.012*math.sin(4*t)
 return .596-.093*t+.009*math.sin(6.3*t)
@njit(cache=True)
def coord(x,y):
 sy=stream(x); r=sy-y
 slope=.094+.65*x+.551*math.cos(19*x+.6)+.378*math.cos(42*x+.3)+.113*math.cos(94*x+1)
 h0=floor(x);b,f=edge(x)
 # Correlated roughness, local fluvial incision and broad spurs
 a=n(11*x+10,10*y);e=n(25*x+30,24*y);q=n(x*58,62*y+6)
 s=n(127*x+2,132*y);v=n(301*x+2,321*y-2);g=n(x*743,719*y+2);j=n(x*1662+9,y*1650)
 small=.45*s+.29*v+.17*g+.09*j
 r0=r*(1+.005*n(300*x,200*y))+.0012*s+.00059*v+.00035*g
 w=width(x)*(1+slope*slope)**.5*(1+.06*q+.04*v+.037*g)
 d=abs(r0)-w
 # Back ridge, angular subordinate ridges, headwater hollow and opposite bank
 u=x+.016*e+.006*q+.003*s+.0011*v+.0006*g+.00024*j
 U=x+.014*n(14*x+72,18*y)+.0055*q+.0025*s+.0011*v+.00051*g+.00024*j
 Y=y+.008*e+.004*q+.0018*s+.0008*v+.0004*g
 z=.0035+max(0.,.16-x)*.19
 if r>0:
  broad=sn*.65+.07
  ry=.087+.095*x+.026*math.cos(17*U+2.7)+.013*math.sin(38*U)+.008*a
  crest=.131+.03*math.sin(6*x)+.024*math.sin(25*x+.32)+.014*math.sin(53*x)
  crest+=.018*math.cos(9*x+1)+.018*n(22*U,18*Y)+.007*n(49*U,31*Y)
  crest=max(.068,crest)
  height=max(.022,crest-.64*abs(Y-ry))
  # A series of natural tributary valleys cuts the face of the ridge
  dist=10.
  for idx in range(7):
   pos=(.106,.227,.366,.494,.638,.73,.798)[idx]
   way=(-.22,.22,-.46,.065,-.44,-.33,-.18)[idx]
   dy=stream(pos)-Y
   dst=abs(U-pos+way*dy-.012*math.sin(36*dy+idx)*smooth(dy/.1))
   dist=min(dst,dist)
  fac=smooth(max(0.,r)/.06)
  rib=min(1.,dist/.074)**.65
  valley=height*(.55+.62*rib)
  z+=min(.794*d+.025*fac,valley+max(0.,.12-x)*.43)*smooth(max(0.,d)/.012)
  z+=fac*(.009*a+.007*e+.0045*q+.0038*s+.00195*v+.00091*g+.00038*j)
  z=min(z,max(0.,d)*(.66+1.18*rib)+.006+.029*fac+.60*max(0.,.12-x))
  z+=.041*max(0.,x-.83)*4
 else:
  fac=smooth(max(0.,d)/.024)
  z+=min(.247*max(0.,d),max(.008,.04-.16*abs(Y-sy+.096)+.011*math.sin(U*29)+.005*a+.003*e+.002*q))*fac
  z+=fac*(.0019*s+.0012*v+.00051*g+.00021*j)
 # Two large irregular landslides with a recessed head scarp and convex talus toe
 cut=0.;stage=0.
 if r>0 and x<.695:
  for k in range(2):
   head=(.069,.104)[k]
   toe=(.188,.261)[k]
   t=(y-head)/(toe-head)
   tw=t+.026*e+.015*q+.009*s+.004*v
   if -.08<tw<1.12:
    cen=rockslide(k,t)
    span=(.052 if k==0 else .053)*(.46+.43*math.exp(-((t-.25)/.19)**2)+.87*smooth((t-.45)/.57))
    span*=math.sqrt(smooth(tw/.17)*smooth((1.11-tw)/.14))
    off=abs(x-cen+.0035*e+.0023*q+.0014*s+.00081*v+.00051*g)
    mid=ramp(1-off/(span+.0001))
    mask=smooth((span-off+.001)/.003)*smooth((r-w*.75)/.007)
    if mask>.001 and mask>=cut:
     stage=ramp(tw);cut=mask
     # Smooth the affected slope while retaining a sharp failure rim.
     profile=max(0.,r-w)*(.57+.28*(1-stage))+.005
     z+=mask*(.14+.45*mid)*(min(profile,z+.02)-z)
     z+=mask*(.0052*q+.0029*s+.0017*v+.0007*g+.00036*j)
     z+=mask*mid*(-.013*(1-stage)+.011*stage)
 # Tributary on the eastern slope
 d_y=stream(.661)-y
 branch=.661+.39*d_y+.019*math.sin(28*d_y)+.003*math.sin(98*d_y)
 lateral=abs(x-branch+.0015*s+.0006*v)
 creek=0.
 if 0.<d_y<.19 and x>.59:
  k=smooth((.19-d_y)/.035)*smooth(d_y/.022)
  z=z-k*max(0.,z-(.006+d_y*.26+lateral*1.02+.0015*s))
  creek=k*smooth((.0061-.019*d_y-lateral)/.0015)
 # Bed, coarse banks and mud surges. The main stem falls continuously downstream.
 bed=smooth((.002-d)/.003)*smooth((x-.114)/.064)
 if x<.17:
  z+=max(0.,.17-x)*.129
 z=max(.001+.001*s,z)+.002*math.exp(-abs(d)*270)
 if bed>.001:
  z=(1-bed)*z+bed*(.0012+.00056*s+.00049*v+.00034*g+.00018*j)
 if x>.18:z=min(z,.004+max(0.,d)*1.15+.001*v+.0007*g)
 z=(h0+z)*(1-.45*smooth((.128-x)/.157))
 z=z*(1.-.65*smooth((x-.874)/.14))
 z=min(z,.040+.75*max(0.,f-y)+.08*(1-x))
 return z,cut,stage,bed,creek,d,small,a*.55+.3*e+.15*q
@njit(parallel=True,cache=True)
def make_grid(m,p):
 z=np.empty((m,p+1),np.float32)
 pnt=np.empty((m,p+1,7),np.float32)
 for i in prange(m):
  for l in range(p+1):
   a=coord(l/p,i/p)
   z[i,l]=a[0]
   for j in range(7):pnt[i,l,j]=a[j+1]
 return z,pnt
if __name__=='__main__':
 Z,F=make_grid(M,P)
 log('height grid',Z.shape, float(Z.max()))

@njit(cache=True)
def mix(a,b,t):
 return (a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t,a[2]+(b[2]-a[2])*t)
@njit(parallel=True,cache=True)
def basecolor(Z,F,p):
 m,w=Z.shape
 C=np.empty((m,w,3),np.float32)
 for i in prange(m):
  for l in range(w):
   x=l/p;y=i/p
   cut,stage,flow,creek,d,j,a=F[i,l,:]
   g=n(x*2175,y*2285)
   dx=Z[i,min(w-1,l+5)]-Z[i,max(l-5,0)]
   dy=Z[min(m-1,i+5),l]-Z[max(0,i-5),l]
   slope=(dx*dx+dy*dy)**.5*p/10
   r=smooth((slope-.91)*.70+6.55*(Z[i,l]-.153)+.28*j+.13*a)
   r*=smooth((Z[i,l]-.103)/.09)
   F[i,l,6]=r
   col=mix((35.,76.,58.),(139.,158.,87.),ramp(.49+.28*a+.26*j))
   col=mix(col,(156.+18*j,156.+21*j,148.+21*j),r)
   if cut>0.:
    rock=mix((165.,92.,43.),(241.,191.,135.),ramp(.22+.76*stage+.19*a+.32*j+.12*g))
    col=mix(col,rock,cut)
   if creek>.01:col=mix(col,(59.,148.,174.),creek)
   if d<.006 and x>.116:
    col=mix(col,(193.+29*j,154.+29*j,109.+29*j),smooth((.006-d+.001*j)/.005)*smooth((x-.116)/.087))
   if flow>0.:
    foam=n(x*77,d*1300)+.61*n(x*233,d*1637+2)+.32*g
    mud=mix((127.,65.,38.),(200.,134.,79.),ramp(.58+.38*j+.1*a+.2*foam))
    mud=mix(mud,(255.,223.,179.),smooth((foam-.95)*.75))
    col=mix(col,mud,flow)
   for b0 in range(3):C[i,l,b0]=col[b0]*(1+.048*g+.061*j)
 return C
@njit(cache=True)
def addcover(Z0,C,F,p):
 np.random.seed(37038)
 Z=Z0.copy()
 m,w=Z.shape
 for ii in range(153000):
  x=np.random.uniform(0,1)
  b,f=edge(x)
  y=np.random.uniform(b+.0015,f-.0015)
  i=int(y*p);l=int(x*p)
  cut,stage,flow,creek,d,j,rock=F[i,l,:]
  pebble=cut>.32 or flow>.5 or (d<.007 and x>.115) or creek>.3 or rock>.82
  if pebble:
   bank=(flow>.3 and d>-.005) or (x>.772 and d<.005) or cut>.5 and stage>.6
   if np.random.rand() < (.71 if bank else .945):continue
   size=.00047+.00198*np.random.rand()**4
   if bank:size*=1.26
   if flow>.5 and d<-.007 and x<.77:size*=.49
   high=size*np.random.uniform(.41,.9)
   stone=np.random.uniform(107.,211.)
   color=(stone,stone*.78,stone*.55)
  else:
   veg=.55+.39*n(21*x,24*y)+.23*n(59*x,64*y)+.19*n(12*x,13*y)
   if np.random.rand()>veg*(1-rock)*.94 or d<.005:continue
   size=.00073+.00218*np.random.rand()**1.15
   high=size*(1.02+np.random.rand()*1.08)
   if x>.13 and y>stream(x):high*=.7
   shade=ramp(np.random.rand()*.70+.17*j+.15*n(18*x,16*y))
   color=mix((22.,67.,52.),(121.,145.,72.),shade)
  height=Z0[i,l]
  radius=int(size*p+.9)
  for u in range(max(0,i-radius),min(m,i+radius+1)):
   for v in range(max(0,l-radius),min(w,l+radius+1)):
    ds=((u-i)**2+(.86 if pebble else 1.)*(v-l)**2)/((size*p)**2)
    if ds>1.:continue
    rho=(1-ds)**.5 if pebble else (1-ds**.84)**.70
    wt=rho+np.random.uniform(-.09,.07)
    alt=height+high*wt
    if alt>Z[u,v]:
     Z[u,v]=alt
     for k in range(3):
      C[u,v,k]=color[k]*(.77+.32*wt+np.random.uniform(-.05,.11))
 return Z
@njit(parallel=True,cache=True)
def shade_field(Z,C,G,p):
 m,w=Z.shape
 rgb=np.zeros((m,w,3),np.uint8)
 for i in prange(m):
  for l in range(w):
   x=l/p;y=i/p
   bot,front=edge(x)
   if y<bot-.001 or y>front+.001:continue
   dx=(Z[i,min(w-1,l+1)]-Z[i,max(0,l-1)])*.5*p
   dy=(Z[min(m-1,i+1),l]-Z[max(0,i-1),l])*.5*p
   h=Z[i,l]
   ambient=ramp(.81+(h-G[i,l])*31.)
   # incidence of sunlight, ground bounce and sky visibility
   light=max(0.,(.57*dx-.44*dy+.70)/(dx*dx+dy*dy+1)**.5)
   vis=1.
   step=1.
   while step<.23*p:
    a=i+int(.61*step);v=l-int(.79*step)
    if a>=m or v<0:break
    oc=(Z[a,v]-h)*p/step
    vis=min(vis,.14+.86*ramp((1.34-oc)*1.72))
    if vis<.15:break
    step=step*1.126+1
   scale=(.325+.235*ambient+.735*light*vis)*(.79+.27*ambient)
   for k in range(3):
    rgb[i,l,k]=int(min(255.,max(0.,C[i,l,k]*scale+(1.-vis)*(5+8*k)+3)))
 return rgb
@njit(parallel=True,cache=True)
def project(Z,R,p,sn,cs,top):
 m,w=Z.shape
 A=np.zeros((int(.88*p),w,4),np.uint8)
 for l in prange(w):
  x=l/p
  back,front=edge(x)
  i0=int(back*p); i1=int(front*p)
  base=int((front*sn-cs*(min(floor(x),.035+.1*(1-x))-.026-.004*math.sin(14*x))-top)*p)
  last=int((sn*i1/p-cs*Z[i1,l]-top)*p)
  hi=min(last,base)
  for a in range(hi,base):
   d=(base-a)/p
   u=(a/p+top)-.187*x+sn*.89*max(0.,x-.804)
   lam=u+.005*n(12*x,15*u)+.002*n(36*x,45*u)+.0014*n(90*x,88*u)
   layer=n(11*x,lam*114)*17+n(22*x,lam*275)*12+n(170*x,lam*382)*7+6*math.cos(lam*1110)
   grit=8*n(330*x,480*u)+11*n(771*x,802*u)+12*n(1500*x,2200*u)
   rock=(113.+layer+grit)*(1.-.14*smooth((x-.8)*120))*min(1.,.68+(a-hi)/(.012*p))
   A[a,l,0]=int(rock*1.08); A[a,l,1]=int(rock*.9);A[a,l,2]=int(rock*.75);A[a,l,3]=255
  high=hi
  for i in range(i1-1,i0-1,-1):
   here=int((sn*i/p-cs*Z[i,l]-top)*p)
   if here<high:
    for q in range(here,high):
     frac=(q-here)/max(1,last-here)
     for k in range(3):A[q,l,k]=int((1-frac)*R[i,l,k]+frac*R[i+1,l,k])
     A[q,l,3]=255
    high=here
   last=here
 return A
@njit(cache=True)
def weather(H):
 # Trace falling paths of runoff to give ridge faces fine fluting.
 np.random.seed(72419)
 rows,cols=H.shape
 for _ in range(340000):
  x=np.random.uniform(4,cols-6);y=np.random.uniform(4,.82*rows)
  vx=0.;vy=0.
  for j in range(62):
   i=int(y);l=int(x)
   if i<2 or l<2 or i>=rows-3 or l>=cols-3:break
   a=x-l;b=y-i
   gx=((H[i,l+1]-H[i,l])*(1-b)+(H[i+1,l+1]-H[i+1,l])*b)*cols
   gy=((H[i+1,l]-H[i,l])*(1-a)+(H[i+1,l+1]-H[i,l+1])*a)*cols
   dx=vx*.69-.31*gx;dy=vy*.69-.31*gy
   slope=math.sqrt(dx*dx+dy*dy)
   if slope<.12:break
   vx=dx/slope;vy=dy/slope
   drop=gx*vx+gy*vy
   if drop>0:break
   loss=min(1.68,-drop)*.052/cols
   H[i,l]-=loss*(1-a)*(1-b)
   H[i,l+1]-=loss*a*(1-b)
   H[i+1,l]-=loss*(1-a)*b
   H[i+1,l+1]-=loss*a*b
   x+=vx;y+=vy
 return H
def render():
 h=blur(Z,P*.0065)
 q=blur(Z,P*.0020)
 r=blur(Z,P*.0005)
 w=(1-.46*F[:,:,2])*(1-.35*F[:,:,3])
 Z[:]=Z+(h*.56+q*.18+r*.13+Z*.13-Z)*w
 from scipy.ndimage import zoom
 A=zoom(Z,(750/M,1536/N),order=1)
 delta=blur(weather(A.copy())-A,.66)
 Z[:]+=zoom(np.clip(delta,-.015,0),(M/750,N/1536),order=1)*np.clip(F[:,:,4]*32,0,1)*w*1.25
 C=basecolor(Z,F,P)
 R=addcover(Z,C,F,P)
 R=blur(R,.47+N*.000051)
 log('surface')
 lit=shade_field(R,C,blur(R,N*.0052),P)
 log('shadows')
 top=-.53
 A=project(R,lit,P,sn,cs,top)
 rows=np.argwhere(A[:,:,3].max(1)>0).ravel()
 high=rows.min(); low=rows.max()+1
 H=low-high
 view=Image.fromarray(A[high:low])
 view.save(root/'relief.png')
 log('footprint',view.size)
 def loc(x,y):
  return (x,float(((y*sn-Z[round(y*P),round(x*P)]*cs-top)*P-high)/H))
 anchors=dict(source=loc(rockslide(0,.205),.069+.119*.205),apron=loc(rockslide(1,.670),.104+.157*.670),hill=loc(.736,.164))
 for k,x in [('flow',.383),('mouth',.779),('fa',.425),('fb',.46),('ga',.606),('gb',.643)]:
  anchors[k]=loc(x,stream(x))
 (root/'anchors.json').write_text(json.dumps(anchors,indent=1),'utf8')
 log({k:(round(x,3),round(y,3)) for k,(x,y) in anchors.items()})
 if N>2200:
  ids=np.linspace(0,P,541).astype(int)
  ay=np.linspace(0.,1.,252)[:,None]
  b,f=np.array([edge(x/P) for x in ids]).T
  idy=np.rint(P*(b+ay*(f-b))).astype(int)
  mesh=np.stack(np.broadcast_arrays(ids/P-.5, R[idy,ids],idy/P-.235),axis=-1).astype('<f4')
  # A terrain-only colour texture for the interactive representation.
  np.savez_compressed(root/'model.npz',mesh=mesh,color=lit[idy,ids])
  tex=[]
  xx=np.linspace(0,P,2161).astype(int)
  b,f=np.array([edge(x/P) for x in xx]).T
  for v in np.linspace(0,1,1008):
   yy=np.rint(P*(b+v*(f-b))).astype(int)
   tex.append(lit[yy,xx])
  Image.fromarray(np.asarray(tex)).save(root/'surface.jpg',quality=95,subsampling=0)
if __name__=='__main__':render()
