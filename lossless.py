"""Export each RGB output losslessly and verify by decoding and hashing it."""
import hashlib,json,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
for name in sys.argv[1:]:
 d=root/name
 with (d/'raw.npy').open('rb') as f:
  assert f.read(8)==b'\x93NUMPY\x01\x00'
  off=10+int.from_bytes(f.read(2),'little')
 out=d/'raw-rgb.mkv'
 ff=str(root/'ffmpeg')
 subprocess.run([ff,'-y','-loglevel','error','-skip_initial_bytes',str(off),'-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','24','-i',str(d/'raw.npy'),'-an','-c:v','libx264rgb','-crf','0','-preset','fast','-threads','3',str(out)],check=True)
 with subprocess.Popen([ff,'-loglevel','error','-i',str(out),'-f','rawvideo','-pix_fmt','rgb24','-threads','2','-'],stdout=subprocess.PIPE) as p:
  hash_value=hashlib.file_digest(p.stdout,'sha256').hexdigest()
  assert p.wait()==0
 assert hash_value==json.loads((d/'manifest.json').read_text())['raw_rgb_sha256']
