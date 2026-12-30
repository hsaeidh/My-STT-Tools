"""Install only the pinned runtime files, not the complete Kaggle dataset."""
import argparse, hashlib, json, os, pathlib, shutil, tarfile, tempfile, urllib.request
ROOT=pathlib.Path(__file__).resolve().parent
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def fetch(url,p):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.partial')
    req=urllib.request.Request(url,headers={'User-Agent':'ZipVoiceFa research setup'})
    with urllib.request.urlopen(req,timeout=120) as r,tmp.open('wb') as f:shutil.copyfileobj(r,f)
    return tmp
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--checkpoint',choices=['best-valid-loss.pt','epoch-6.pt'],default='best-valid-loss.pt')
    parser.add_argument('--runtime',type=pathlib.Path,default=ROOT/'.runtime')
    args=parser.parse_args();d=args.runtime.resolve();m=json.loads((ROOT/'manifest.json').read_text())
    for item in m['files']:
        name=pathlib.Path(item['path']).name
        if name.endswith('.pt') and name!=args.checkpoint:continue
        p=d/item['path']
        if not (p.is_file() and p.stat().st_size==item['bytes'] and sha(p)==item['sha256']):
            if args.verify_only:raise RuntimeError('Missing or mismatched '+str(p))
            print('Downloading',item['path'],flush=True)
            tmp=fetch(item['url'],p)
            if tmp.stat().st_size!=item['bytes'] or sha(tmp)!=item['sha256']:
                raise RuntimeError('Checksum mismatch: '+item['path'])
            tmp.replace(p)
        print('Verified',item['path'],flush=True)
    marker=d/'src'/'PINNED_COMMIT'
    if not marker.is_file() or marker.read_text().strip()!=m['upstream_commit']:
        if args.verify_only:raise RuntimeError('Missing pinned source')
        with tempfile.TemporaryDirectory(dir=d) as td:
            td=pathlib.Path(td)
            archive=fetch(m['upstream_source'],td/'source.tar.gz')
            with tarfile.open(archive,'r:gz') as t:t.extractall(td/'extract',filter='data')
            roots=list((td/'extract').iterdir())
            if len(roots)!=1 or not (roots[0]/'zipvoice/models/zipvoice.py').is_file():raise RuntimeError('Unexpected source archive')
            if (d/'src').exists():raise RuntimeError('Existing unverified source: move it aside manually')
            roots[0].rename(d/'src')
            marker.write_text(m['upstream_commit']+'\n')
    print('Runtime ready:',d)
if __name__=='__main__':main()
