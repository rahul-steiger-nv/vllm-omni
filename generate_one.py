"""Generate the default prompt with matched NIM settings and save review media."""
import hashlib,json,os,socket,subprocess,sys,time
from pathlib import Path
import shutil
import imageio_ffmpeg
import numpy as np
import torch
from generate_helpers import _normalize_video
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


def main():
 root=Path(__file__).resolve().parent;variant=sys.argv[1];out=root/variant;out.mkdir(exist_ok=True)
 engine=json.loads((root/f'{variant}.json').read_text());work=json.loads((root/'workload.json').read_text());sampling=work['sampling']
 assert engine["cache_backend"]=="none" and "cache_config" not in engine
 assert torch.cuda.device_count()==1
 prompt={'prompt':json.dumps(json.loads((root/'default_prompt.json').read_text()),ensure_ascii=False),'negative_prompt':json.dumps(json.loads((root/'negative_prompt.json').read_text()),ensure_ascii=False),'modalities':['video']}
 params={k:v for k,v in sampling.items() if k!='flow_shift'};params.update(seed=work['seed'],max_sequence_length=4096,extra_args={'flow_shift':sampling['flow_shift'],'use_duration_template':False,'use_system_prompt':False,'use_resolution_template':False,'enable_sound':False})
 meta={'variant':variant,'node':socket.gethostname(),'job_id':os.environ.get('SLURM_JOB_ID'),'gpu':torch.cuda.get_device_name(),'engine':engine,'request':{'prompt':prompt,'params':params},'source_commit':(root/'source-commit').read_text().strip(),'config_sha256':hashlib.sha256((root/f'{variant}.json').read_bytes()).hexdigest(),'purpose':'same-node comparison, warmup plus three timed generations'}
 (out/'manifest.json').write_text(json.dumps(meta,indent=2))
 pipeline=Omni(**engine)
 try:
  timings=[]
  for run in range(4):
   started=time.perf_counter()
   result=pipeline.generate(prompt,OmniDiffusionSamplingParams(**params))
   timings.append(time.perf_counter()-started)
   (out/'times.json').write_text(json.dumps(timings))
  item=getattr(result[0],'request_output',None) or result[0];output=(getattr(item,'multimodal_output',None) or {}).get('video')
  if output is None:output=getattr(item,'images',None)
  if isinstance(output,dict):output=output.get('frames') if output.get('frames') is not None else output.get('video')
  assert output is not None
  if isinstance(output, list) and len(output)==1:output=output[0]
  if isinstance(output, tuple):output=output[0]
  frames=_normalize_video(output);assert len(frames)==189
  dest=out/'video.mp4';cmd=[shutil.which('ffmpeg') or imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','24','-i','pipe:0','-an','-c:v','libx264','-crf','16','-preset','medium','-threads','4','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
  proc=subprocess.Popen(cmd,stdin=subprocess.PIPE);h=hashlib.sha256()
  raw=np.lib.format.open_memmap(out/'raw.npy',mode='w+',dtype='uint8',shape=(189,720,1280,3))
  for i,frame in enumerate(frames):
   a=np.rint(np.clip(frame,0,1)*255).astype(np.uint8);assert a.shape==(720,1280,3);raw[i]=a;data=a.tobytes();h.update(data);proc.stdin.write(data)
  proc.stdin.close();assert proc.wait()==0
  meta.update(status='complete',num_frames=len(frames),raw_rgb_sha256=h.hexdigest(),mp4_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),generation_seconds=timings[1:],warmup_seconds=timings[0])
  (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
 finally:pipeline.close()
 if variant=="bf16-mixed60":subprocess.run([sys.executable,str(root/"report.py")],check=True)
if __name__=='__main__':main()
