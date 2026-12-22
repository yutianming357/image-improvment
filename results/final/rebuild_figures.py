"""在项目根目录运行 python -m results.final.rebuild_figures，输出到独立目录。"""
from scripts.test_attention_unet import load_best,VARIANTS
from scripts.unet_common import loader_for
from data.common import ROOT
from utils.seed import seed_everything
from pathlib import Path
from PIL import Image,ImageDraw
import torch,csv,numpy as np
seed_everything(42)
device=torch.device("cuda")
models=[load_best(v,device) for v in VARIANTS]
out=ROOT/"results/reproduced/cases"
out.mkdir(parents=True,exist_ok=False)
rows=list(csv.DictReader(open(ROOT/"results/final/per_image_comparison.csv")))
with torch.inference_mode():
 for n,b in enumerate(loader_for(models[0][1],"test",device)):
    x=b['input'].to(device)
    outputs=[x]+[m(x) for m,_,_ in models]+[b['target']]
    for j,name in enumerate(b['name']):
        i=n*8+j
        assert rows[i]['image_name']==name
        for k,y in enumerate(outputs):
            im=Image.fromarray(y[j].permute(1,2,0).mul(255).round().byte().cpu().numpy())
            im.save(out/f'{i}_{k}.png')

from pathlib import Path
import csv, statistics as st,re
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image
root=ROOT
f=root/"results/final"
v=ROOT/"results/reproduced/visualization"
v.mkdir(exist_ok=True)
font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#94a8ae','text.color':'#133348','axes.labelcolor':'#133348','axes.unicode_minus':False,'axes.titleweight':'bold','axes.titlepad':12})
def read(p):
 return list(csv.DictReader(p.open(encoding='utf-8-sig')))
metrics=read(f/'final_metrics_comparison.csv')
raw=read(f/'per_image_comparison.csv')
lat=read(f/'latency_comparison.csv')
logs=[]
for i,m in enumerate(metrics):
 name=m['model']
 log=read(root/'logs'/name/'train_log.csv')
 assert [int(r['epoch']) for r in log]==list(range(1,81))
 print(name,sum(map(int,re.findall(r'optimizer_updates=(\d+)',(root/'logs'/name/'train.log').read_text(encoding="utf8")))),log[-1]['learning_rate'])
 logs.append(log)
 test=read(root/'results'/name/'metrics/test_metrics.csv')
 assert len(test)==88
 for k in ['psnr','ssim']:
  assert abs(st.mean(float(r[k]) for r in test)-float(m[k]))<1e-10
  for row,a in zip(test,raw):
   assert row['image_name']==a['image_name'] and float(row[k])==float(a[['baseline','four','deep'][i]+'_'+k])
 for k in ['train_loss','val_loss','val_psnr','val_ssim']:
  print(k,round(float(log[0][k]),6),round(float(log[-1][k]),6))
 print('LR',[(r['epoch'],r['learning_rate']) for j,r in enumerate(log) if not j or r['learning_rate']!=log[j-1]['learning_rate']])
for k in ['four_minus_baseline','deep_minus_baseline','four_minus_deep']:
 x=np.array([[float(r[k+'_'+s]) for s in ['psnr','ssim']] for r in raw])
 print(k,x.mean(0),np.median(x,0),(x>0).sum(0),np.all(x>0,1).sum(),np.all(x<0,1).sum(),np.percentile(x[:,0],[25,75]))
labels=['U-Net','四门','深层双门']
colors=['#395878','#D66A32','#008678']
def save(fig,name):
 fig.savefig(v/(name+'.png'),dpi=300,facecolor='white')
 plt.close(fig)
for key,title,unit in [('psnr','测试集峰值信噪比','平均 PSNR（dB）'),('ssim','测试集结构相似性','平均 SSIM'),('parameters','三个模型的可训练参数量','参数量（百万）'),('latency','三轮 GPU 前向推理耗时','单张耗时（ms）')]:
 fig,ax=plt.subplots(figsize=(7.6,3.85))
 fig.subplots_adjust(left=.19,right=.95,bottom=.21,top=.80)
 ax.set_title(title,loc='left')
 ax.grid(axis='x',alpha=.25)
 ax.set_yticks([2,1,0],labels)
 ax.set_ylim(-.6,2.6)
 ax.set_xlabel(unit)
 for i,c in enumerate(colors):
  y=2-i
  if key=='latency':
   t=[float(lat[i][f'round{j}_ms']) for j in range(1,4)]
   a=st.mean(t);s=st.stdev(t)
   assert abs(1000/a-float(lat[i]['fps']))<1e-8
   ax.errorbar(a,y,xerr=s,fmt='D',capsize=5,color=c,ms=7)
   ax.scatter(t,[y+.18]*3,facecolors='none',edgecolors=c,s=32)
   ax.set_xlim(0,22)
   ax.set_title('三轮 GPU 前向推理耗时（菱形为均值 ± 样本标准差，圆圈为单轮）',loc='left',fontsize=12)
  else:
   a=float(metrics[i][key])
   label=f'{a:.6f}'
   if key=='parameters':
    label=f'{a:,.0f}';a/=1e6
   ax.plot(a,y,'o',color=c,ms=10)
   ax.annotate(label,(a,y),xytext=(10,0),textcoords='offset points',va='center',color=c)
   ax.set_xlim(*{'psnr':(20.23,20.48),'ssim':(.871,.8765),'parameters':(7.74,7.91)}[key])
   ax.ticklabel_format(axis="x",useOffset=False)
 save(fig,'model_'+key+'_comparison')
for key,title,unit in [('train_loss','训练集平均绝对误差','训练 L1'),('val_loss','验证集平均绝对误差','验证 L1'),('val_psnr','验证集峰值信噪比','PSNR（dB）'),('val_ssim','验证集结构相似性','SSIM')]:
 fig,ax=plt.subplots(figsize=(7.6,3.85))
 fig.subplots_adjust(left=.14,right=.96,bottom=.19,top=.81)
 for log,label,c in zip(logs,labels,colors):
  ax.plot(range(1,81),[float(r[key]) for r in log],lw=1.35,color=c,label=label)
 ax.set(xlim=(1,80),xticks=[1,10,20,30,40,50,60,70,80],xlabel='训练轮次（Epoch）',ylabel=unit)
 ax.set_title(title,loc='left')
 ax.legend(loc='lower right',bbox_to_anchor=(1,1.00),ncol=3,frameon=False,fontsize=9)
 ax.grid(alpha=.2)
 save(fig,key+'_comparison')
for n,i in enumerate([5,31,62,42,66,76],1):
 fig,axes=plt.subplots(1,5,figsize=(10,2.32))
 fig.subplots_adjust(left=.002,right=.998,top=.842,bottom=.0,wspace=.025)
 for j,(ax,label) in enumerate(zip(axes,['Input','U-Net','四门 Attention U-Net','深层双门 Attention U-Net','Reference'])):
  ax.imshow(Image.open(out/f'{i}_{j}.png'),interpolation='nearest')
  ax.set_title(label,fontsize=10,pad=6)
  ax.axis('off')
 save(fig,f'enhancement_comparison_{n:02}')
