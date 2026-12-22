"""Build report figures from the public training table and paired evaluation files."""
from pathlib import Path
import os,sys
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
root=Path(__file__).resolve().parent
study=root
q3=root.parent/'q3'
sys.path.insert(0,str(q3))
out=root/'results'/'figures'
out.mkdir(exist_ok=True,parents=True)
import solution as s

import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','PingFang SC','SimHei','DejaVu Sans'],
                     'font.size':8.6,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#ABB2B3','axes.axisbelow':True,
                     'xtick.color':'#373C3E','ytick.color':'#373C3E','xtick.major.size':0,'ytick.major.size':0,
                     'pdf.fonttype':42,'legend.frameon':False,'lines.linewidth':1.6})
ink='#202829';gray='#7B8588';green='#00675F';rust='#A35127'
colors=[gray,rust,green]
names=['低辐照','高波动','高辐照']
def finish(fig,n):
    fig.savefig(out/(n+'.pdf'),bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
def grid(ax):
    ax.grid(axis='y',lw=.55,color='#DEE3E3')
def hour(ax):
    ax.set(xlim=(4,20),xticks=[4,8,12,16,20])
    ax.set_xticklabels(['04:00','08:00','12:00','16:00','20:00'])
    grid(ax)
data=pd.read_csv(q3/'train.csv',parse_dates=['time'])
train=data[data.time.dt.month<8].sort_values(['site','time']).reset_index(drop=True)
model=s.fit(train)
order=np.argsort(model.cluster.means_[:,0])
g=train.nwp_ghi.to_numpy().reshape(-1,96)/1000
temp=train.nwp_temp.to_numpy().reshape(-1,96)
o=train.lmd_ghi.to_numpy().reshape(-1,96)/1000
profile=[s._profile(x,y,model.common) for x,y in zip(g,temp)]
scale,latent=[np.stack([p[k] for p in profile]) for k in [0,1]]
Q=s._transform(latent,model.limits)
X=s._summary(Q)
Y=s._observations(o,scale)[2]
classes=model.cluster.predict_proba(Y)[:,order].argmax(1)
t=np.arange(96)/4
fig,axs=plt.subplots(1,3,figsize=(6.5,1.65),sharey=True)
for i,ax in enumerate(axs):
    idx=(classes==i)&(train.time.dt.month.values[::96]>=5)
    curves=(train.power_mw/train.capacity_mw).to_numpy().reshape(-1,96)[idx]*100
    lo,med,hi=np.percentile(curves,[10,50,90],axis=0)
    ax.set_ylim(0,90)
    ax.set_xlim(3,21)
    ax.set_xticks([6,12,18],['6 时','12 时','18 时'])
    ax.set_yticks([0,40,80],['0','40%','80%'])
    grid(ax)
    ax.fill_between(t,lo,hi,color=green,alpha=.14,lw=0)
    ax.plot(t,med,color=green)
    ax.set_title(f'{names[i]}  ·  {len(curves)} 个场站日',fontsize=9.4)
fig.subplots_adjust(wspace=.15)
finish(fig,'profiles')

fig,axs=plt.subplots(1,2,figsize=(6.6,2.4))
for i,ax in enumerate(axs):
    vals=(Y,X)[i]
    for k in [0,1,2]:
        z=vals[classes==k]
        ax.scatter(z[:,0],z[:,1],s=8,alpha=.66,c=colors[k],label=names[k],linewidths=0,marker=('o','^','s')[k])
    ax.set_title(['实测辐照分组','预报中可见的状态差异'][i],fontsize=9.5)
    grid(ax)
    ax.set_xlabel('变换后日均值')
    ax.set_ylabel('差分均方根的对数')
    ax.yaxis.set_major_locator(MaxNLocator(5))
fig.subplots_adjust(wspace=.38)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.2),ncol=3)
finish(fig,'scatter')

fig,ax=plt.subplots(figsize=(6.4,2.2))
summary=pd.read_csv(study/'results'/'summary.csv').set_index('sample')
m=np.arange(3,13)
rs=summary.loc[[f'month_{month:02d}' for month in m[:-1]]+['Dec-all']]
ax.axvspan(7.5,11.5,color='#F0F3F2',zorder=-10)
for key,lab,col,mk in [('original','基础树模型',gray,'s'),('extra','三特征树模型',rust,'^'),('state','天气状态模型',green,'o')]:
    ax.plot(m,rs[key],label=lab,color=col,marker=mk,ms=4.3,lw=1.55)
ax.set_xticks(m,[str(i)+' 月' for i in m])
ax.set_ylabel('三站平均 nMAE（%）')
ax.set_ylim(1.,4.28)
ax.text(9.5,3.91,'跨月复核',ha='center',color=ink)
ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,.965))
grid(ax)
finish(fig,'months')

fig,axs=plt.subplots(1,2,figsize=(6.56,2.35),sharey=True)
station=data[data.site=='C'].reset_index(drop=True)
for idx,dt in enumerate(['2025-09-02','2025-09-24']):
    pos=pd.Index(station.time).get_loc(pd.Timestamp(dt))
    h=station.iloc[pos-672:pos];y=station.iloc[pos:pos+96];fc=y.iloc[:,:5]
    normal=s.predict(model,h,fc)
    free=s._case(model,h,fc,previous=False)[0]
    ax=axs[idx]
    for a,lab,color,style in [(y.power_mw,'当天实测',ink,'-'),(h.power_mw.iloc[-96:],'前日实测',gray,':'),(free,'不加前日先验',rust,'--'),(normal,'天气状态模型',green,'-')]:
        ax.plot(t,a,color=color,label=lab,ls=style)
    ax.set_title(['9 月 2 日    低辐照转高辐照','9 月 24 日    仍为低辐照'][idx],fontsize=9.4)
    hour(ax)
    print(dt,y.power_mw.mean(),h.power_mw.iloc[-96:].mean(),normal.mean(),free.mean())
axs[0].set_ylabel('C 站功率（MW）')
axs[0].set_ylim(0,19)
fig.subplots_adjust(wspace=.24)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.20),ncol=4,columnspacing=1.3)
finish(fig,'two-days')
power=pd.read_csv(study/'results/power/power_daily.csv',parse_dates=['date'])
power=power[power.date.dt.month.between(8,11)]
fig,axs=plt.subplots(1,2,figsize=(6.52,2.15),sharey=True)
for k,ax in enumerate(axs):
    x=power[['raw','score'][k]]*100
    y=power.gap*100
    for ids,col in [(y<10,gray),(y>=10,green)]:
        ax.scatter(x[ids],y[ids],color=col,s=9,alpha=.70,edgecolors='none')
    ax.axhline(10,color=rust,ls='--',lw=.9)
    ax.axvline(10,color=rust,ls='--',lw=.9)
    ax.set_title(['预报辐照直接换算','天气状态模型'][k],fontsize=9.6)
    ax.set(xlim=(-.3,22),ylim=(-.3,22),xticks=[0,5,10,15,20],yticks=[0,5,10,15,20],xlabel='预估变化（百分点）')
    for u0,u1 in [(False,True),(True,True),(False,False),(True,False)]:
        n=(((x>=10)==u0)&((y>=10)==u1)).sum()
        ax.text(21 if u0 else 1,20 if u1 else 8.85,str(n),color=ink,ha='right' if u0 else 'left',va='center',weight='bold',bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=1.5))
axs[0].set_ylabel('实际变化（百分点）')
fig.subplots_adjust(wspace=.14)
finish(fig,'power')

fig,ax=plt.subplots(figsize=(6.45,1.94))
d=pd.read_csv(study/'results/four_dates.csv')
d=d[d['sample']=='fixed']
for i,(key,lab,col) in enumerate([('original','相对基础树模型',green),('extra','相对三特征版',rust)]):
    y=d[key]-d.state
    ax.plot(np.arange(len(y)),y,color=col,label=lab,lw=1.1)
ax.set_xlabel('首个目标日期')
ax.set_xticks([0,15,31,46,61,76,92],['8/1','8/16','9/1','9/16','10/1','10/16','11/1'])
ax.axhline(0,color=ink,lw=.9)
ax.set_ylabel('误差降幅（百分点）')
ax.set_xlim(-.5,97.5)
grid(ax)
ax.legend(loc='lower center',bbox_to_anchor=(.5,.96),ncol=2)
finish(fig,'four')



# Two consecutive days in the same proxy class, with distinct power trajectories.
fig,axs=plt.subplots(1,2,figsize=(6.48,2.05),sharey=True)
station=data[data.site=='B'].reset_index(drop=True)
for ax,dt in zip(axs,['2025-09-14','2025-09-15']):
    pos=pd.Index(station.time).get_loc(pd.Timestamp(dt))
    h=station.iloc[pos-672:pos]
    y=station.iloc[pos:pos+96]
    fc=y.iloc[:,:5]
    pred=s.predict(model,h,fc)
    hour(ax)
    ax.plot(t,y.power_mw,color=ink,lw=1.6,label='实测')
    ax.plot(t,pred,color=green,lw=1.9,ls='--',label='预测')
    ax.set_title('9 月 '+dt[-2:]+' 日    日均实测 %.2f MW'%y.power_mw.mean(),fontsize=9.2)
    ax.set_ylim(0,11)
axs[0].set_ylabel('B 站功率（MW）')
fig.subplots_adjust(wspace=.24)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.23),ncol=2)
finish(fig,'within-state')

