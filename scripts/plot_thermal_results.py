#!/usr/bin/env python3
"""Export full-horizon paired scores and weighted loss components."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=json.loads(args.report.read_text())
    rows=report['rows']
    pairs=sorted({(r['building'],r['weather']) for r in rows})
    if (report['steps']!=8640 or len(rows)!=2*len(pairs)
        or any(r['steps']!=8640 for r in rows)):
        raise ValueError('Complete paired full episodes required')
    policies=('champion','load_v2')
    data={k:[next(r for r in rows if (r['building'],r['weather'],r['policy'])==(b,w,k))
             for b,w in pairs] for k in policies}
    fig,(left,right)=plt.subplots(1,2,figsize=(13,7),gridspec_kw={'width_ratios':[2.2,1]})
    colors={'champion':'#94A3B8','load_v2':'#2563EB'}
    names={'champion':'Champion','load_v2':'Nhận dạng tải nhiệt'}
    y=np.arange(len(pairs));height=.35
    for k,offset in zip(policies,(-height/2,height/2)):
        scores=[r['score'] for r in data[k]]
        left.barh(y+offset,scores,height,color=colors[k],label=names[k])
        for yy,value in zip(y+offset,scores):left.text(value+.0002,yy,f'{value:.5f}',va='center',fontsize=8)
    left.set_yticks(y,[b.replace('building_train_','B')+' / '+w for b,w in pairs])
    left.invert_yaxis();left.set_xlabel('Score từng scenario — thấp hơn tốt hơn')
    left.set_xlim(0,max(r['score'] for r in rows)*1.23)
    left.grid(axis='x',alpha=.2);left.set_axisbelow(True);left.legend(loc='lower right')
    components=('comfort_loss','energy_loss','carbon_loss')
    component_colors=('#2563EB','#F59E0B','#0D9488')
    component_labels=('Comfort','Energy','Carbon')
    bottom=np.zeros(2)
    for component,color,label in zip(components,component_colors,component_labels):
        values=np.array([np.mean([r[component] for r in data[k]]) for k in policies])
        right.bar(np.arange(2),values,bottom=bottom,color=color,label=label,width=.6)
        bottom+=values
    means=np.array([np.mean([r['score'] for r in data[k]]) for k in policies])
    np.testing.assert_allclose(bottom,means,rtol=1e-6,atol=1e-9)
    for x,value in enumerate(means):right.text(x,value+means.max()*.02,f'{value:.6f}',ha='center',fontsize=10)
    right.set_xticks([0,1],['Champion','Mới']);right.set_ylabel('Mean loss đã nhân trọng số')
    right.set_ylim(0,means.max()*1.24);right.legend(loc='upper right');right.grid(axis='y',alpha=.2);right.set_axisbelow(True)
    improvement=1-means[1]/means[0]
    fig.suptitle(f'Đối chứng đủ30 ngày trên {len(pairs)} cặp: mean giảm {improvement:.1%}',fontsize=15)
    fig.text(.5,.02,'Cùng simulator,seed42,8640 bước/episode. Đây là kết quả local; chưa phải Public mới.',ha='center',fontsize=9,color='#475569')
    for axis in (left,right):
        axis.spines[['top','right']].set_visible(False)
    fig.tight_layout(rect=(0,.05,1,.94))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=170,facecolor='white')
    print(args.output)


if __name__=='__main__':main()
