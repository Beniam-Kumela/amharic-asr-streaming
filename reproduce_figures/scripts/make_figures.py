from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle, FancyBboxPatch
from matplotlib.ticker import MaxNLocator, FixedLocator, FuncFormatter, NullLocator
from PIL import Image
BASE=Path(__file__).resolve().parents[1]
P=BASE/'figures'; P.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
colors=['#E5E7EB','#0072B2','#009E73','#D89432']
# Attention matrices, with illustrative chunk groups of 4 frames and left history of 4.
N=12; C=L=4
fig,axs=plt.subplots(1,2,figsize=(6.9,3.4),gridspec_kw={'wspace':.25})
for ax,stream in zip(axs,(False,True)):
    a=np.zeros((N,N),int)
    for i in range(N):
        s=i//C*C
        for j in range(N):
            if s<=j<s+C: a[i,j]=2
            elif j<s and (not stream or j>=s-L): a[i,j]=1
            elif j>=s+C and not stream: a[i,j]=3
    ax.imshow(a,cmap=ListedColormap(colors),vmin=0,vmax=3,interpolation='none')
    ax.set_xticks(np.arange(N)); ax.set_yticks(np.arange(N)); ax.set_xticklabels([]); ax.set_yticklabels([]); ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5,N,1),minor=True); ax.set_yticks(np.arange(-.5,N,1),minor=True)
    ax.grid(which='minor',color='white',linewidth=.65); ax.tick_params(which='minor',length=0)
    for p in (3.5,7.5):
        ax.axhline(p,color='#344054',lw=.7); ax.axvline(p,color='#344054',lw=.7)
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(.7)
    ax.set_xlabel('Key frame $j$'); ax.set_ylabel('Query frame $i$')
    ax.set_title('(b) Bounded chunk attention' if stream else '(a) Full attention',pad=18,fontweight='bold')
    # brackets for current and past context in the second chunk row
    if stream:
        ax.add_patch(Rectangle((-.5,3.5),4,4,fill=False,edgecolor='#123B5E',lw=1.7))
        ax.add_patch(Rectangle((3.5,3.5),4,4,fill=False,edgecolor='#005C46',lw=1.7))
        for x,lab in [(1.5,'$L$'),(5.5,'$C$')]:
            ax.annotate('',(x-1.85,-.8),(x+1.85,-.8),arrowprops=dict(arrowstyle='|-|',lw=.85,color='#222'),annotation_clip=False)
            ax.text(x,-1.0,lab,ha='center',va='bottom',fontsize=10,clip_on=False)
fig.legend([Patch(facecolor=c,edgecolor='none') for c in colors[1:]+colors[:1]],['Accessible past','Current chunk','Accessible future','Masked'],loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.015),columnspacing=1.2)
fig.subplots_adjust(left=.10,right=.98,top=.83,bottom=.20)
for ext in ('png','pdf'): fig.savefig(P/f'attention_mask.{ext}',dpi=350,bbox_inches='tight',pad_inches=.10)
plt.close(fig)
# Original manuscript Figure 3: points archived in the v4 plotting recipe.
# Provenance status is explicit; do not confuse this with the six confirmed runs.
import csv
with (BASE/'data/context_figure3.csv').open() as file:
    context=list(csv.DictReader(file))
if any(row['status'] != 'verified' for row in context):
    print('WARNING: Figure 3 reproduces the archived manuscript recipe; some points lack recovered source measurements.')
fig,ax=plt.subplots(figsize=(3.5,2.5))
for history,color,style,marker in [('4','#0072B2','-o',None),('2','#009E73','--s',[0,2])]:
    rows=[row for row in context if row['history_s']==history]
    ax.plot([float(row['chunk_s']) for row in rows],[float(row['nwer_pct']) for row in rows],style,color=color,lw=1.5,ms=4,markevery=marker,label=f'{history} s history')
ax.axvline(1.28,color='#666',ls='--',lw=.8,zorder=0)
selected=next(row for row in context if row['history_s']=='2' and row['chunk_s']=='1.28')
ax.scatter([1.28],[float(selected['nwer_pct'])],marker='s',s=43,facecolors='white',edgecolors='#009E73',lw=1.4,zorder=5)
ax.axhline(float(next(row for row in context if row['history_s']=='offline')['nwer_pct']),color='#666',lw=1,ls=':',label='Offline')
ax.set(xlabel='Chunk duration (s)',ylabel='Normalized WER (%)',ylim=(18,33),xlim=(.15,2.73))
ax.set_xticks([.32,.64,1.28,2.56]); ax.set_xticklabels(['0.32','0.64','1.28','2.56']); ax.grid(axis='y',alpha=.2); ax.legend(loc='upper right',frameon=False)
fig.tight_layout(pad=.5)
for ext in ('png','pdf'): fig.savefig(P/f'context_sweep.{ext}',dpi=350,bbox_inches='tight',pad_inches=.05)
plt.close(fig)
# Unified training diagram, compact and readable at column width.
fig,ax=plt.subplots(figsize=(3.5,3.1)); ax.set_xlim(0,10);ax.set_ylim(0,9);ax.axis('off')
def box(x,y,w,h,text,fc,ec='#344054',fs=8.4):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.05,rounding_size=.13',facecolor=fc,edgecolor=ec,lw=.8)); ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs)
def arrow(x1,y1,x2,y2,style='-',color='#475467'):
    ax.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='->',lw=1,color=color,linestyle=style))
box(2.6,7.8,4.8,.85,'Audio + transcript','#F3F4F6')
box(.15,5.9,4.4,1.1,'Offline forward pass\nFull context','#E6F1F9','#0072B2')
box(5.45,5.9,4.4,1.1,'Streaming forward pass\nSample $(C,L)$','#E4F4EE','#009E73')
arrow(4.2,7.8,2.35,7.0);arrow(5.8,7.8,7.65,7.0)
ax.text(5,7.31,'Shared weights',ha='center',va='center',fontsize=8,color='#344054')
box(.15,4.2,4.4,.9,'Offline CTC','#E6F1F9','#0072B2');box(5.45,4.2,4.4,.9,'Streaming CTC','#E4F4EE','#009E73')
arrow(2.35,5.9,2.35,5.1);arrow(7.65,5.9,7.65,5.1)
box(2.65,2.55,4.7,.8,'Consistency KL','#FFF2DC','#B97716')
arrow(4.55,6.2,4.85,3.35,'--','#B97716');arrow(5.45,6.2,5.15,3.35,'--','#B97716')
box(1.5,.8,7,1.0,'Combined loss / shared update','#F3F4F6')
arrow(2.0,4.2,2.0,1.8);arrow(8.0,4.2,8.0,1.8);arrow(5,2.55,5,1.8)
ax.text(5,.25,'Offline posterior is detached for KL',ha='center',fontsize=7.8,color='#475467')
fig.subplots_adjust(0,0,1,1)
for ext in ('png','pdf'): fig.savefig(P/f'unified_training.{ext}',dpi=350,bbox_inches='tight',pad_inches=.04)
plt.close(fig)
# Training history, actual rank-zero last-microbatch observations.
import csv
D=BASE/'data'
with (D/'unified_training_losses.csv').open() as f: records=list(csv.DictReader(f))
x=np.array([int(r['step']) for r in records]); assert np.array_equal(x,np.r_[1,np.arange(20,23761,20)])
y=np.array([[float(r[k]) for k in ('total_loss','streaming_ctc','offline_ctc','kl_loss')] for r in records]); assert np.isfinite(y).all(); assert np.max(np.abs(y[:,0]-y[:,1]-.5*y[:,2]-.1*y[:,3]))<1e-5
# Selected linear_201 configuration, identical to the comparison-figure recipe.
def centered(v, w):
    h = w//2
    n = len(v)
    i = np.arange(n)
    left, right = np.maximum(0,i-h), np.minimum(n,i+h+1)
    cs = np.r_[0.,np.cumsum(v,dtype=float)]
    return (cs[right]-cs[left])/(right-left)
means = {w:np.column_stack([centered(v,w) for v in y.T]) for w in (25,201)}
lo,hi=means[25].min(axis=0),means[25].max(axis=0)
with plt.rc_context({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'}):
    fig,axs=plt.subplots(2,2,figsize=(6.9,4.4),sharex=True)
    for i,(ax,title,color) in enumerate(zip(axs.flat,['(a) Total loss','(b) Streaming CTC','(c) Offline CTC','(d) KL consistency'],['#344054','#009E73','#0072B2','#B97716'])):
        ax.plot(x/1000,means[201][:,i],color=color,lw=1.65,zorder=2)
        ax.axvline(21.5,color='#666666',lw=.8,ls='--',zorder=0)
        ax.set_title(title,loc='left'); ax.set_xlim(0,24); ax.set_xticks([0,5,10,15,20,24]); ax.grid(axis='y',alpha=.18)
        span=hi[i]-lo[i]; ax.set_ylim(max(0,lo[i]-.08*span),hi[i]+.08*span)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5)); ax.set_ylabel('Loss')
    for ax in axs[-1]: ax.set_xlabel('Optimizer step (thousands)')
    fig.tight_layout(pad=.9)
    for ext in ('pdf','png'): fig.savefig(P/f'training_losses.{ext}',dpi=300,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
# Compact graphical abstract: conceptual transformation and measured outcomes.
fig,ax=plt.subplots(figsize=(7.2,2.25)); ax.set(xlim=(0,14.4),ylim=(0,4.5)); ax.axis('off')
blue,green,gray='#0072B2','#009E73','#475467'
for x0,stream in [(0.2,False),(9.8,True)]:
    col=green if stream else blue
    ax.add_patch(FancyBboxPatch((x0,.95),4.4,3.4,boxstyle='round,pad=.06,rounding_size=.15',fc='#F5FAF8' if stream else '#F3F8FC',ec=col,lw=1))
    ax.text(x0+2.2,4.08,'Streaming ASR' if stream else 'Offline ASR',ha='center',va='center',fontsize=11,weight='bold',color=col)
    tt=np.linspace(0,1,160); wave=(.12+.18*np.sin(7*np.pi*tt)**2)*np.sin(2*np.pi*(23*tt+3*tt**2))
    ax.plot(x0+.55+3.3*tt,3.47+wave,color=col,lw=.7)
    if stream:
        for i in range(4): ax.axvline(x0+.55+i*1.1,ymin=3.15/4.5,ymax=3.78/4.5,color=col,lw=.6,ls=':')
    for i in range(8):
        for j in range(8):
            si=i//2*2
            code=2 if si<=j<si+2 else 1 if j<si and (not stream or j>=si-2) else 3 if j>=si+2 and not stream else 0
            ax.add_patch(Rectangle((x0+1.42+j*.20,1.54+(7-i)*.20),.18,.18,fc=colors[code],ec='none'))
    ax.text(x0+2.2,1.23,'Bounded chunk attention' if stream else 'Full-context attention',ha='center',va='center',fontsize=8.5)
ax.text(7.2,4.08,'Adaptation',ha='center',fontsize=11,weight='bold',color=gray)
for y0,text in [(3.12,'Chunk attention'),(2.40,'Unified training'),(1.68,'Stateful caching')]:
    ax.add_patch(FancyBboxPatch((5.25,y0),3.9,.53,boxstyle='round,pad=.04,rounding_size=.08',fc='#F3F4F6',ec='#9CA3AF',lw=.7))
    ax.text(7.2,y0+.265,text,ha='center',va='center',fontsize=9)
for a,b in [(4.64,5.17),(9.23,9.74)]: ax.annotate('',(b,2.60),(a,2.60),arrowprops={'arrowstyle':'->','color':gray,'lw':1.25})
for x0,big,small in [(2.4,'303M parameters','Shared model weights'),(7.2,'50% lower nWER','vs. unadapted streaming'),(12.0,'Stable TTFT','Across input durations')]:
    ax.text(x0,.64,big,ha='center',va='center',weight='bold',fontsize=10,color=green if x0>2.4 else gray)
    ax.text(x0,.28,small,ha='center',va='center',fontsize=8,color=gray)
fig.subplots_adjust(0,0,1,1)
for ext in ('pdf','png'): fig.savefig(P/f'toc_graphic.{ext}',dpi=350,bbox_inches='tight',pad_inches=.04)
plt.close(fig)
