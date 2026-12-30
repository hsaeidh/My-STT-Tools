"""Native ZipVoiceFa (100-bin Mel + Vocos), CPU, strict weights-only load."""
import argparse,hashlib,json,pathlib,re,sys,time,random
import numpy as np,torch,torchaudio
from scipy.io import wavfile
ROOT=pathlib.Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--runtime',type=pathlib.Path,default=ROOT/'.runtime')
    ap.add_argument('--checkpoint',choices=['best-valid-loss.pt','epoch-6.pt'],default='best-valid-loss.pt')
    ap.add_argument('--text',required=True)
    ap.add_argument('--prompt-text',required=True,help='Exact transcript of an authorized reference')
    ap.add_argument('--prompt-wav',type=pathlib.Path,required=True)
    ap.add_argument('--out',type=pathlib.Path,default=ROOT/'outputs/result.wav')
    ap.add_argument('--phones',help='Optional exact ASCII phonemes in 39-symbol training alphabet')
    ap.add_argument('--prompt-phones')
    ap.add_argument('--threads',type=int,default=4);ap.add_argument('--steps',type=int,default=16)
    ap.add_argument('--seed',type=int,default=36);ap.add_argument('--speed',type=float,default=1.)
    a=ap.parse_args();assert 1<=a.threads<=32 and 1<=a.steps<=64 and 0.5<=a.speed<=2.
    d=a.runtime.resolve();sys.path.insert(0,str(d/'src'))
    sys.path.insert(0,str(d/'g2p/scripts'))
    from zipvoice.models.zipvoice import ZipVoice
    from vocos import Vocos
    from g2p_onnx import OnnxG2P
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    vocab={x.split('\t')[0]:int(x.split('\t')[1]) for x in (d/'weights/tokens.txt').read_text().splitlines()}
    if len(vocab)!=39:raise RuntimeError('Unexpected vocabulary')
    g2p=None
    def encode(text,override):
        nonlocal g2p
        if override is not None:raw=override
        else:
            if g2p is None:
                import onnxruntime as ort
                g2p=OnnxG2P.__new__(OnnxG2P);g2p.max_len=512
                opts=ort.SessionOptions();opts.intra_op_num_threads=min(2,a.threads);opts.inter_op_num_threads=1
                for n,k in [('g2p_encoder','s_enc'),('g2p_decoder','s_dec')]:
                    setattr(g2p,k,ort.InferenceSession(str(d/'g2p/model/onnx'/f'{n}.onnx'),opts,providers=['CPUExecutionProvider']))
            parts=re.split(r'([؟?!،,.;؛:])',text);out=[]
            for i,s in enumerate(parts):
                if not s.strip():continue
                if i%2==0:out.append(g2p.phonemise(s.strip(),keep_ezafe=False).translate(str.maketrans({'?':'*',';':'Z'})))
                elif out:out[-1]+={'?':'؟',',':'،',';':'،','؛':'،'}.get(s,s)
            raw=' '.join(out)
        bad=set(raw)-set(vocab)
        if bad or not raw.strip():raise ValueError(f'Unsupported/empty phonemes: {bad!r}')
        return raw,[vocab[c] for c in raw]
    start=time.perf_counter();ck=d/'weights'/a.checkpoint
    # Never use upstream's weights_only=False loader: the checkpoint contains training metadata.
    expected=next(x['sha256'] for x in json.loads((ROOT/'manifest.json').read_text())['files'] if x['path']=='weights/'+a.checkpoint)
    with ck.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=expected:raise RuntimeError('Unverified checkpoint')
    if not set(torch.serialization.get_unsafe_globals_in_checkpoint(ck)).issubset({'pathlib.PosixPath'}):raise RuntimeError('Unexpected pickle global')
    # PosixPath is a metadata-only class, allow PurePosixPath on Windows.
    safe=(pathlib.PurePosixPath,'pathlib.PosixPath') if sys.platform=='win32' else pathlib.PosixPath
    with torch.serialization.safe_globals([safe]):
        st=torch.load(ck,map_location='cpu',weights_only=True,mmap=True)
    if st['tokenizer']!='simple' or st['vocab_size']!=len(vocab):raise RuntimeError('Checkpoint/tokenizer mismatch')
    model=ZipVoice(**json.loads((d/'weights/model.json').read_text())['model'],vocab_size=len(vocab),pad_id=0)
    model.load_state_dict(st['model'],strict=True);model.eval();del st
    voc=Vocos.from_hparams(str(d/'vocos/config.yaml'))
    voc.load_state_dict(torch.load(d/'vocos/pytorch_model.bin',map_location='cpu',weights_only=True),strict=True);voc.eval()
    load_s=time.perf_counter()-start
    t0=time.perf_counter()
    import soundfile as sf
    w,sr=sf.read(a.prompt_wav,dtype='float32',always_2d=True);w=torch.from_numpy(w.mean(axis=1)).reshape(1,-1)
    if not 0.5<=w.numel()/sr<=10:raise ValueError('Reference must be 0.5–10 seconds')
    if sr!=24000:w=torchaudio.functional.resample(w,sr,24000)
    rms=w.square().mean().sqrt()
    if float(rms)<1e-5:raise ValueError('Silent prompt')
    w=w*max(1.,float(.1/rms))
    f=torchaudio.transforms.MelSpectrogram(sample_rate=24000,n_fft=1024,hop_length=256,n_mels=100,center=True,power=1.)(w).clamp(min=1e-7).log().transpose(1,2)*.1
    pl=torch.tensor([f.shape[1]])
    raw,ids=encode(a.text,a.phones);pr,pids=encode(a.prompt_text,a.prompt_phones)
    if len(ids)>350:raise ValueError('Limit to one short sentence per request')
    torch.manual_seed(a.seed);random.seed(a.seed);t1=time.perf_counter()
    with torch.inference_mode():
        pred,*_=model.sample(tokens=[ids],prompt_tokens=[pids],prompt_features=f,prompt_features_lens=pl,speed=a.speed,t_shift=.5,duration='predict',num_step=a.steps,guidance_scale=1.)
        t2=time.perf_counter()
        y=voc.decode(pred.permute(0,2,1)/.1).squeeze().clamp(-1,1)
        if rms<.1:y=y*rms/.1
    if not torch.isfinite(y).all():raise RuntimeError('Invalid waveform')
    t3=time.perf_counter();wave=np.rint(y.numpy().clip(-1,32767/32768)*32768).astype(np.int16);a.out.parent.mkdir(parents=True,exist_ok=True);wavfile.write(a.out,24000,wave)
    dur=len(wave)/24000;total=time.perf_counter()-t0
    print(json.dumps({'output':str(a.out),'phones':raw,'prompt_phones':pr,'seconds':dur,'load_s':load_s,'frontend_and_prompt_s':t1-t0,'acoustic_s':t2-t1,'vocoder_s':t3-t2,'total_s':total,'rtf':total/dur,'rtf_acoustic':(t2-t1)/dur},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
