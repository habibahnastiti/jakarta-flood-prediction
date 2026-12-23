"""Reproduce Fig. 1-4 of the paper. Run from the repository root: python src/make_figures.py"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.patches as mp
from sklearn.metrics import precision_recall_curve
import train_flood as tf

OUT=Path('results/figures'); OUT.mkdir(parents=True,exist_ok=True)
D=tf.load_data(Path('data'));y=D['y'];te=tf.split_indices(D,'temporal',0)[2]
P={m:np.mean([np.load(f'results/runs/temporal_{m}_seed{s}.npz')['p'] for s in range(5)],0) for m in ['cnn','lstm','rf','logreg','climatology']}
fig,ax=plt.subplots(figsize=(3.4,3.2),dpi=300)
for i in range(8):
    for j in range(8):
        lon,lat=106.5+j*.1,-6.1-i*.1
        ax.add_patch(mp.Rectangle((lon,lat),.1,.1,fc=plt.cm.Blues(tf.CATCHMENT_W[i,j]*.8),ec='0.6',lw=.5,hatch='////' if tf.UPSTREAM_MASK[i,j] else None))
ax.set_xlim(106.5,107.3);ax.set_ylim(-6.8,-6.0);ax.set_aspect('equal');ax.set_xlabel('Longitude (°E)',fontsize=7);ax.set_ylabel('Latitude (°)',fontsize=7);ax.tick_params(labelsize=6)
plt.tight_layout();plt.savefig(OUT/'fig1_grid.png')
fig,ax=plt.subplots(figsize=(3.4,2.5),dpi=300)
for (m,l),ls in zip([('cnn','2D CNN'),('lstm','LSTM'),('rf','Random forest'),('logreg','Logistic regression'),('climatology','Climatology')],['-','--','-.',':','-']):
    pr,rc,_=precision_recall_curve(y[te],P[m][te]);ax.step(rc,pr,where='post',ls=ls,lw=1,label=l)
ax.axhline(y[te].mean(),c='k',lw=.6);ax.set_ylim(0,.3);ax.set_xlabel('Recall',fontsize=7);ax.set_ylabel('Precision',fontsize=7);ax.tick_params(labelsize=6);ax.legend(fontsize=6)
plt.tight_layout();plt.savefig(OUT/'fig3_pr_curve.png')

yr=pd.Series(y,index=D['dates']).groupby(D['dates'].year).sum()
fig,ax=plt.subplots(figsize=(3.4,2.0),dpi=300)
ax.bar(yr.index,yr.values,color=['0.6' if a<2019 else '0.35' if a<2021 else 'tab:blue' for a in yr.index])
ax.set_ylabel('Flood days',fontsize=7);ax.tick_params(labelsize=6)
ax.legend(handles=[mp.Patch(color=c,label=l) for c,l in [('0.6','Training'),('0.35','Validation'),('tab:blue','Test')]],fontsize=6)
plt.tight_layout();plt.savefig(OUT/'fig2_flood_days.png')
bt=pd.read_csv('results/bootstrap_prauc_ci.csv')
fig,ax=plt.subplots(figsize=(3.4,2.3),dpi=300);k=np.arange(len(bt))
ax.errorbar(bt.prauc,k,xerr=[bt.prauc-bt.ci_low,bt.ci_high-bt.prauc],fmt='o',ms=3,lw=1,capsize=2)
ax.set_yticks(k,['CNN','CNN masked','CNN 16×16','LSTM','Random forest','Logistic reg.','Persistence','Climatology']);ax.invert_yaxis()
ax.axvline(y[te].mean(),c='k',ls='--',lw=.7);ax.set_xlabel('PR-AUC with 95% interval',fontsize=7);ax.tick_params(labelsize=6)
plt.tight_layout();plt.savefig(OUT/'fig4_prauc_ci.png')
