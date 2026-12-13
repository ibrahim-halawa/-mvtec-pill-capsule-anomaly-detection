"""Download MVTec AD pill and capsule from the public mirror (CC BY-NC-SA 4.0)."""
import json, os, subprocess, urllib.request
API = 'https://huggingface.co/api/datasets/foersben/mvtec-ad'
BASE = 'https://huggingface.co/datasets/foersben/mvtec-ad/resolve/main/'
d = json.load(urllib.request.urlopen(API))
files = [s['rfilename'] for s in d['siblings']
         if (s['rfilename'].startswith('capsule/') or s['rfilename'].startswith('pill/'))
         and s['rfilename'].endswith('.png') ]
open('files.txt', 'w').write('\n'.join(files))
masks = [f for f in files if '/ground_truth/' in f]
open('masks.txt', 'w').write('\n'.join(masks))
print('files:', len(files))
for f in files:
    os.makedirs(os.path.dirname(f), exist_ok=True)
    if not os.path.exists(f):
        subprocess.run(['curl', '-sL', '-o', f, BASE + f], check=True)
print('done')
