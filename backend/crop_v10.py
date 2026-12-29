"""Local crop-only DINOv2 fine-tuned verifier; never alters disease features."""
from pathlib import Path
import hashlib,json
import numpy as np
from PIL import Image,ImageOps
from .model_assets import resolve_v10
CLASSES=np.array(['corn','rice','tomato','wheat','potato','pepper','unsupported_plant','other'])
PRIORITY=CLASSES[:4];MEAN=np.array([.485,.456,.406],np.float32);STD=np.array([.229,.224,.225],np.float32)
def _digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def _softmax(a):
    x=np.exp(a-np.max(a));return x/x.sum()
def prepare(im,size):
    im=ImageOps.exif_transpose(im).convert('RGB');w,h=im.size;s=size/max(w,h)
    iw,ih=max(1,round(w*s)),max(1,round(h*s));out=Image.new('RGB',(size,size),tuple(np.round(MEAN*255).astype(int)))
    out.paste(im.resize((iw,ih),Image.Resampling.BICUBIC),((size-iw)//2,(size-ih)//2))
    return ((np.asarray(out,np.float32)/255-MEAN)/STD).transpose(2,0,1)[None]
class CropV10:
    def __init__(self,model_path,names):
        import onnxruntime as ort
        m=Path(model_path);d=m.parent
        self.meta=json.loads((d/'crop_v10_meta.json').read_text())
        e=resolve_v10(d, 'crop_v10_lower.onnx');u=resolve_v10(d, 'crop_v10_upper.onnx')
        if _digest(m)!=self.meta['base_sha256']:raise ValueError('V10 belongs to another base model')
        if _digest(e)!=self.meta['encoder_meta']['encoder_sha256']:raise ValueError('V10 lower model checksum mismatch')
        if _digest(u)!=self.meta['upper_onnx_sha256']:raise ValueError('V10 upper model checksum mismatch')
        self.names=np.asarray(names);self.index={c:int(np.where(self.names==c)[0][0]) for c in CLASSES[:-1] if c in self.names};self.other=np.flatnonzero(~np.isin(self.names,CLASSES[:-1]))
        opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1
        self.lower=ort.InferenceSession(str(e),sess_options=opt,providers=['CPUExecutionProvider']);self.upper=ort.InferenceSession(str(u),sess_options=opt,providers=['CPUExecutionProvider'])
    def apply(self,im,p,plant,gap,method):
        if plant<gap or method in ('field_v4_orange','field_v6_tomato_veto') or float(p.max())>self.meta['base_ceiling']:return None
        before=str(self.names[p.argmax()]);mode=self.meta.get('route_mode','full')
        if mode=='priority_conditional' and before not in PRIORITY:return None
        if mode=='cereal_conditional' and before not in ('corn','rice','wheat'):return None
        t=self.lower.run(None,{'pixels':prepare(im,self.meta['encoder_meta']['input_size'])})[0]
        # Training used float16 cached features; emulate that rounding before the fine-tuned layers.
        t=t.astype(np.float16).astype(np.float32)
        q=_softmax(self.upper.run(None,{'tokens':t})[0][0]/self.meta['temperature'])
        qt=str(CLASSES[q.argmax()])
        if mode!='full':
            sub=list(PRIORITY) if mode=='priority_conditional' else ['corn','rice','wheat']
            if before not in sub:return None
            ids=np.array([self.index[c] for c in sub]);si=np.array([int(np.where(CLASSES==c)[0][0]) for c in sub])
            b=p[ids];mass=float(b.sum());qs=q[si];qs=qs/max(float(qs.sum()),1e-10)
            if qs.max()<self.meta['min_score']:return None
            a=self.meta['blend'];z=_softmax((1-a)*np.log(np.maximum(b/max(mass,1e-10),1e-9))+a*np.log(np.maximum(qs,1e-9)))
            pp=p.copy();pp[ids]=z*mass
            return pp if self.names[pp.argmax()] in sub else None
        if q.max()<self.meta['min_score'] or (before not in PRIORITY and qt not in PRIORITY):return None
        b=np.array([p[self.index[c]] if c in self.index else p[self.other].sum() for c in CLASSES]);alpha=self.meta['blend']
        r=_softmax((1-alpha)*np.log(np.maximum(b,1e-8))+alpha*np.log(np.maximum(q,1e-8)))
        z=np.zeros_like(p)
        for j,c in enumerate(CLASSES):
            if c in self.index:z[self.index[c]]=r[j]
            else:z[self.other]=p[self.other]/max(float(p[self.other].sum()),1e-10)*r[j]
        top=str(self.names[z.argmax()])
        return z if top in PRIORITY or (top=='unsupported_plant' and qt=='unsupported_plant') else None
