"""Regenerate report figures from the committed small evidence tables."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
def read(name):
 with (P/'data'/name).open() as f: return list(csv.DictReader(f))
def save(fig,name):
 fig.tight_layout();fig.savefig(P/'figures'/name,bbox_inches='tight');plt.close(fig)
pub=read('public_scores.csv')
fig,ax=plt.subplots(figsize=(7,3.3))
labels=['PID','MLP v1','MLP v2 + plant nâng cấp','MLP v2 + plant gốc','Ridge (Nguyên, V5)','Adaptive tối ưu']
vals=[float(r['public_score']) for r in pub]
ax.barh(labels,vals,color=['#b4bec8']*5+['#137c66']);ax.invert_yaxis();ax.set_xlim(0,.09);ax.set_xlabel('Public Score (thấp hơn tốt hơn)')
for i,v in enumerate(vals):ax.text(v+.001,i,f'{v:.5f}',va='center')
save(fig,'01_public.png')
gen=read('generalization_paired.csv'); x=np.arange(len(gen))
fig,ax=plt.subplots(figsize=(7,3.5))
a=np.array([float(r['adaptive_default']) for r in gen]);b=np.array([float(r['frozen_optimized']) for r in gen])
ax.plot(x,a,'o-',label='Adaptive mặc định',color='#8b929b');ax.plot(x,b,'o-',label='Frozen tối ưu',color='#137c66')
ax.set_xticks(x,[r['building']+'/'+r['weather'].replace('_',' ') for r in gen],rotation=55,ha='right',fontsize=8);ax.set_ylabel('Loss đủ 8640 bước');ax.legend(frameon=False);ax.set_title('12 cặp bổ sung: frozen thắng 12/12, mean giảm 37,21%')
save(fig,'02_generalization.png')
c=read('ablation_components.csv'); fig,ax=plt.subplots(figsize=(7,3.1));bottom=np.zeros(4)
for k,label,color in [('comfort_loss','Regret tiện nghi × 0,6','#df9a3e'),('energy_loss','Energy cost × 0,2','#3b82ab'),('carbon_loss','Carbon × 0,2','#98b4a1')]:
 v=np.array([float(r[k]) for r in c]);ax.bar(np.arange(4),v,bottom=bottom,label=label,color=color);bottom+=v
ax.set_xticks(range(4),['Frozen','Bỏ lookahead','Bỏ damping','Ghép áp suất sưởi']);ax.set_ylabel('Mean loss (term chuẩn hóa)');ax.legend(frameon=False,fontsize=8,loc='upper left')
for i,v in enumerate(bottom):ax.text(i,v+.001,f'{v:.5f}',ha='center',fontsize=9)
ax.set_ylim(0,.102);save(fig,'03_ablation.png')
