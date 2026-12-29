"""Reproduce the illustrative F01 probe progression on a synthetic fitness hill.
This is a conditional worked example, not a recorded benchmark trajectory.
The plotted surface is for readers only; the fitted direction uses paid samples.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import proj3d

BASE = Path(__file__).resolve().parents[2] / "paper"
out = BASE / "figures"
out.mkdir(exist_ok=True)

def f(x,y):
    return np.exp(-((x-2)**2+(y-3)**2)/6.5)

# Lattice coordinates (translation onto a nonnegative grid is immaterial).
o=(0,0); z=(1,0); m=(2,0); d=(1,0); p=(1,3); r=(1,4)
past=[(-1,0),(0,0),(0,-1),(1,-1),(2,-1),(0,1)]
u=np.array(past)-np.array(z)
w=1/(u*u).sum(1)
A=(u.T*w)@u
g=np.linalg.solve(A+.05*np.trace(A)*np.eye(2),(u.T*w)@(f(*np.array(past).T)-f(*z)))
dirs=np.array([(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1)])
scores=dirs@g/np.linalg.norm(dirs,axis=1)
dstar=tuple(dirs[np.argmax(scores)])
assert dstar==(0,1) and f(*z)-f(*o)>=1.5*.05
assert f(1,2)<f(*p) and f(*r)<f(*p) and f(2,3)>f(*p)
print("Fitted gradient",g,"direction",dstar,"secant",f(*z)-f(*o))

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,"axes.titlesize":11})
blue="#235a91"; orange="#c45116"; purple="#7640a0"; red="#b51c36"; gray="#566777"; black="#172b3a"
fig=plt.figure(figsize=(9.8,3.55),facecolor="white")
axes=[fig.add_subplot(1,3,i+1,projection="3d",computed_zorder=False) for i in range(3)]
X,Y=np.meshgrid(np.linspace(-2,5,80),np.linspace(-1.5,5.2,80));Z=f(X,Y)
labels=[]
def setup(ax,title,sub):
    ax.plot_surface(X,Y,Z,cmap="YlGnBu",vmin=-.55,vmax=1.7,alpha=.66,
                    rstride=3,cstride=3,linewidth=.15,edgecolor="#bad0d5",antialiased=True,zorder=1)
    ax.contour(X,Y,Z,levels=np.linspace(.15,.9,6),zdir="z",offset=-.04,
               colors="#9ab8bf",linewidths=.5,zorder=0)
    ax.view_init(elev=31,azim=-75)
    ax.set(xlim=(-2,5),ylim=(-1.5,5.2),zlim=(-.04,1.10))
    ax.set_box_aspect((1.06,1,.83))
    ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.pane.set_facecolor((.98,.99,1,1));axis.pane.set_edgecolor("#dce4e6")
        axis.line.set_color("#b9c4ca")
    ax.set_zlabel("fitness" if ax is axes[0] else "",labelpad=-9)
    ax.set_title(title,loc="center",fontweight="bold",pad=-1,color=black)
    ax.text2D(.5,.01,sub,transform=ax.transAxes,ha="center",va="bottom",fontsize=9,color=black)
def point(ax,c,color=blue,marker="o",size=25,filled=True,lift=.022):
    ax.scatter([c[0]],[c[1]],[f(*c)+lift],s=size,marker=marker,c=[color] if filled else "white",
               edgecolor=color,linewidth=1.4,depthshade=False,zorder=9)
def segment(ax,a,b,color=blue,ls="-",lw=2.2,arrow=True,lift=.025):
    t=np.linspace(0,1,50)
    xy=np.array(a)+(np.array(b)-np.array(a))*t[:,None]
    zz=f(*xy.T)+lift
    line,=ax.plot(xy[:,0],xy[:,1],zz,color=color,linestyle=ls,linewidth=lw,zorder=6)
    line.set_path_effects([patheffects.Stroke(linewidth=lw+1.1,foreground="white",alpha=.8),patheffects.Normal()])
    if arrow:
        # Arrowhead on projected 3D path, kept above the surface.
        a2=(*xy[-9],zz[-9]);b2=(*xy[-1],zz[-1])
        labels.append(("arrow",ax,a2,b2,color))
def tag(ax,c,val,shift=(0,0),color=black,lift=.06):
    labels.append(("tag",ax,(*c,f(*c)+lift),val,shift,color))
def incoming(ax,show_neighbors=True):
    if show_neighbors:
        for q in past:
            if q not in [(-1,0),o]:point(ax,q,gray,size=13,lift=.013)
    segment(ax,(-1,0),o,blue,arrow=False);point(ax,(-1,0),blue,size=15)
    segment(ax,o,z,blue);point(ax,o,blue,size=22);point(ax,z,black,marker="D",size=34)
def branch(ax):
    segment(ax,z,m,blue,ls="--");point(ax,m,blue,filled=False,size=30)
    segment(ax,z,(1,1),orange,ls="--");point(ax,(1,1),orange,filled=False,size=30)

setup(axes[0],"(a) Secant evaluated","Slope threshold is exceeded.")
incoming(axes[0])
tag(axes[0],o,"o",(0,-12));tag(axes[0],z,"z",(5,3))
setup(axes[1],"(b) Split into two probes","Momentum and fitted ascent.")
incoming(axes[1]);branch(axes[1]);tag(axes[1],z,"z",(-9,-11))
tag(axes[1],m,"M",(6,-7),blue);tag(axes[1],(1,1),"A",(-13,8),orange)
setup(axes[2],"(c) Directional peak and fan","Unvisited sparks turn away from the ray.")
incoming(axes[2],False)
segment(axes[2],z,m,blue);point(axes[2],m,blue,size=23)
for a,b in zip([z,(1,1),(1,2)],[(1,1),(1,2),p]):
    segment(axes[2],a,b,orange,arrow=True);point(axes[2],b,orange,size=23)
segment(axes[2],p,r,red,ls=":",arrow=False);point(axes[2],r,red,marker="x",size=45)
point(axes[2],p,purple,marker="*",size=135,lift=.055)
for sh in dirs:
    q=tuple(np.array(p)+sh)
    if q in [(1,2),r]:continue
    segment(axes[2],p,q,purple,ls="--",lw=1.6,lift=.05)
    point(axes[2],q,purple,filled=False,size=20,lift=.05)
tag(axes[2],p,"p",(-14,10),purple,lift=.09);tag(axes[2],r,"q",(5,6),red,lift=.05)
fig.subplots_adjust(left=.013,right=.987,top=.91,bottom=.17,wspace=-.025)
fig.canvas.draw()
for kind,ax,*v in labels:
    if kind=="arrow":
        a,b,color=v
        a2=proj3d.proj_transform(*a,ax.get_proj())[:2];b2=proj3d.proj_transform(*b,ax.get_proj())[:2]
        ax.annotate("",xy=b2,xytext=a2,arrowprops={"arrowstyle":"-|>","color":color,"lw":1.4,
                     "shrinkA":0,"shrinkB":0,"mutation_scale":8},zorder=11)
    else:
        p3,txt,shift,color=v
        p2=proj3d.proj_transform(*p3,ax.get_proj())[:2]
        an=ax.annotate(txt,xy=p2,xytext=shift,textcoords="offset points",color=color,
                       fontsize=10,fontweight="bold",zorder=12,ha="center",va="center")
        an.set_path_effects([patheffects.withStroke(linewidth=3,foreground="white")])
handles=[
  Line2D([0],[0],color=blue,lw=2.3,label="Incoming / momentum"),
  Line2D([0],[0],color=orange,lw=2.3,label="Ascent"),
  Line2D([0],[0],color=purple,lw=1.8,ls="--",label="New spark"),
  Line2D([0],[0],marker="x",linestyle="None",color=red,label="Non-improving query"),
  Line2D([0],[0],marker="o",linestyle="None",color=gray,markersize=4,label="Prior observation"),
]
fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.027),ncol=5,frameon=False,
           handlelength=2,fontsize=8.8,columnspacing=1.45)
fig.savefig(out/"f01_probe_progression.pdf",dpi=240,bbox_inches="tight",pad_inches=.06)
fig.savefig(out/"f01_probe_progression.png",dpi=220,bbox_inches="tight",pad_inches=.06)
