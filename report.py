import json, math, statistics
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
summary={}
for precision in ['bf16']:
 variants=[root/f'{precision}-{name}' for name in ['dense','mixed60']]
 stats={}
 for d in variants:
  m=json.loads((d/'manifest.json').read_text())
  ts=m['generation_seconds'];assert len(ts)==3
  stats[d.name]=dict(median=statistics.median(ts),minimum=min(ts),maximum=max(ts),seconds=ts,raw_hash=m['raw_rgb_sha256'])
 a,b=[np.load(d/'raw.npy',mmap_mode='r') for d in variants]
 assert a.shape==b.shape
 mae=mse=0.;maximum=0
 for left,right in zip(a,b,strict=True):
  diff=left.astype(np.float32)-right
  mae+=np.abs(diff).mean(dtype=np.float64);mse+=np.square(diff).mean(dtype=np.float64)
  maximum=max(maximum,int(np.max(np.abs(diff))))
 mae/=len(a);mse/=len(a)
 stats['quality_8bit_rgb']=dict(mae=mae,rmse=math.sqrt(mse),psnr_db=-10*math.log10(mse/(255**2)) if mse else None,max_abs=maximum)
 stats['speedup']=stats[variants[0].name]['median']/stats[variants[1].name]['median']
 summary[precision]=stats
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

# Measure the third comparison panel on the same allocated GPU.
import subprocess, sys
with (root/'bf16-all-sparse.log').open('w') as log:
 subprocess.run([sys.executable,str(root/'generate_one.py'),'bf16-all-sparse'],check=True,stdout=log,stderr=subprocess.STDOUT)
third=root/'bf16-all-sparse'
m=json.loads((third/'manifest.json').read_text())
ts=m['generation_seconds']; assert len(ts)==3
stats['bf16-all-sparse']=dict(median=statistics.median(ts),minimum=min(ts),maximum=max(ts),seconds=ts,raw_hash=m['raw_rgb_sha256'],speedup=stats['bf16-dense']['median']/statistics.median(ts))
dense_raw=np.load((variants[0]/'raw.npy'),mmap_mode='r')
third_raw=np.load(third/'raw.npy',mmap_mode='r')
mae=mse=0.;maximum=0
for left,right in zip(dense_raw,third_raw,strict=True):
 diff=left.astype(np.float32)-right
 mae+=np.abs(diff).mean(dtype=np.float64);mse+=np.square(diff).mean(dtype=np.float64);maximum=max(maximum,int(np.max(np.abs(diff))))
mae/=len(dense_raw);mse/=len(dense_raw)
stats['bf16-all-sparse']['quality_vs_dense_8bit_rgb']=dict(mae=mae,rmse=math.sqrt(mse),psnr_db=-10*math.log10(mse/(255**2)) if mse else None,max_abs=maximum)
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
from PIL import Image, ImageDraw, ImageFont
labels=['Dense | 1.00x speedup',f'Mixed sparse | {stats["speedup"]:.2f}x speedup',f'All-sparse | {stats["bf16-all-sparse"]["speedup"]:.2f}x speedup']
banner=Image.new('RGB',(1920,64),(22,30,36))
draw=ImageDraw.Draw(banner)
font=ImageFont.truetype(str(root/'DejaVuSans.ttf'),26)
for i,label in enumerate(labels):
 draw.text((320+640*i,32),label,font=font,fill='#edf2f5',anchor='mm')
banner.save(root/'labels.png')
cmd=[str(root/'ffmpeg'),'-y','-loglevel','error']
for name in ('bf16-dense','bf16-mixed60','bf16-all-sparse'):
 cmd+=['-i',str(root/name/'video.mp4')]
cmd+=['-loop','1','-framerate','24','-i',str(root/'labels.png'),'-filter_complex_threads','4','-filter_complex','[0:v]scale=640:360[a];[1:v]scale=640:360[b];[2:v]scale=640:360[c];[a][b][c]hstack=inputs=3[panels];[3:v][panels]vstack=inputs=2:shortest=1[out]','-map','[out]','-frames:v','189','-an','-c:v','libx264','-threads','4','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'cosmos3-bf16-comparison.mp4')]
subprocess.run(cmd,check=True)
subprocess.run([sys.executable,str(root/'lossless.py'),'bf16-dense','bf16-mixed60','bf16-all-sparse'],check=True)
