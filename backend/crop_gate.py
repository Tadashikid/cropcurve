"""Local crop-first hybrid; no network or API key required."""
from pathlib import Path
import json,hashlib
from threading import Lock
import numpy as np
from PIL import Image
from .model_assets import resolve_bioclip
from .config import CROP_PLAN_THRESHOLD
def _softmax(z):
 a=np.exp(z-z.max());return a/a.sum()
def _norm(a):return a/max(float(np.linalg.norm(a)),1e-8)
def _clip(im):
 w,h=im.size;s=224/min(w,h);im=im.resize((max(1,round(w*s)),max(1,round(h*s))),Image.Resampling.BICUBIC);w,h=im.size;l,t=(w-224)//2,(h-224)//2
 return ((np.asarray(im.crop((l,t,l+224,t+224)),np.float32)/255-np.array([.48145466,.4578275,.40821073],np.float32))/np.array([.26862954,.26130258,.27577711],np.float32)).transpose(2,0,1)[None]
def _sky_leaf_view(im):
 """Only isolate a clearly plant-coloured, elongated region in dominant blue sky.
 Do not crop typical green, soil, white or ambiguous backgrounds."""
 im=im.convert('RGB')
 a=np.asarray(im.resize((160,160),Image.Resampling.BILINEAR),np.float32)/255
 r,g,b=a.transpose(2,0,1);blue=(b>r+.11)&(b>g+.035)&(b>.25)
 if blue.mean()<.40:return None
 fg=((g>b+.075)|(r>b+.12))&((np.max(a,axis=2)-np.min(a,axis=2))>.10)
 if not .035<fg.mean()<.55:return None
 y,x=np.where(fg);l,r=np.percentile(x,[1,99]);t,b=np.percentile(y,[1,99]);w=r-l;h=b-t
 if min(w,h)<6 or max(w,h)/max(1,min(w,h))<1.65 or w*h>160*160*.65:return None
 px=max(3,w*.08);py=max(3,h*.12)
 return im.crop((max(0,int((l-px)*im.width/160)),max(0,int((t-py)*im.height/160)),min(im.width,int((r+px+1)*im.width/160)),min(im.height,int((b+py+1)*im.height/160))))
class CropGate:
 def __init__(self,model_path):
  import onnxruntime as ort
  m=Path(model_path);d=m.parent
  self.meta=json.loads((d/'crop_v3_meta.json').read_text())
  if self.meta['base_sha256']!=hashlib.sha256(m.read_bytes()).hexdigest():raise ValueError('Crop gate belongs to another disease model')
  a=np.load(d/'crop_v3_head.npz');self.Wl=a['Wl'];self.bl=a['bl'];self.Wc=a['Wc'];self.bc=a['bc'];self.names=a['names'];self.Z=a['Z'];self.zn=a['zn'];self.Wb=a['Wb'] if "Wb" in a else None;self.bb=a['bb'] if "bb" in a else None;self.Wj=a['Wj'] if "Wj" in a else None;self.bj=a['bj'] if "bj" in a else None;self.dc=a['disease_crops'] if "disease_crops" in a else None;self.v2names=a['v2names'] if "v2names" in a else None
  o=ort.SessionOptions();o.intra_op_num_threads=4;o.inter_op_num_threads=1
  self.mobile=ort.InferenceSession(str(d/'crop_v3_mobile.onnx'),sess_options=o,providers=['CPUExecutionProvider'])
  self.clip=ort.InferenceSession(str(d/'crop_clip_vision.onnx'),sess_options=o,providers=['CPUExecutionProvider'])
  self.bio=ort.InferenceSession(str(resolve_bioclip(d)),sess_options=o,providers=['CPUExecutionProvider']) if self.meta.get("bio_weight",0)>0 else None
  self.orange=None
  if (d/'crop_v4_orange_head.npz').exists() and (d/'crop_v4_orange_meta.json').exists():
   self.orange_meta=json.loads((d/'crop_v4_orange_meta.json').read_text())
   if self.orange_meta.get('enabled'):
    orange=np.load(d/'crop_v4_orange_head.npz')
    self.orange=(orange['W'],float(orange['b']))
  self.broad=None
  if (d/'crop_v4_broad_head.npz').exists() and (d/'crop_v4_broad_meta.json').exists():
   self.broad=np.load(d/'crop_v4_broad_head.npz')
   self.broad_meta=json.loads((d/'crop_v4_broad_meta.json').read_text())
   self.route=json.loads((d/'crop_v4_route.json').read_text())
   if not np.array_equal(self.broad['names'],self.names):raise ValueError('Broad crop labels differ from the stable crop model')


  self.v5=None
  if (d/'crop_v5_verifier.npz').exists() and (d/'crop_v5_verifier_meta.json').exists():
   vm=json.loads((d/'crop_v5_verifier_meta.json').read_text())
   if vm['base_sha256']!=self.meta['base_sha256']:raise ValueError('V5 verifier belongs to another disease model')
   vh=np.load(d/'crop_v5_verifier.npz')
   if not set(vh['names']).issubset(set(self.names)):raise ValueError('V5 verifier label mismatch')
   self.v5=(vh,vm)

  self.v6=None
  if (d/'crop_v6_tomato.npz').exists() and (d/'crop_v6_tomato_meta.json').exists():
   vm=json.loads((d/'crop_v6_tomato_meta.json').read_text())
   if vm.get('enabled'):
    if vm['base_sha256']!=self.meta['base_sha256']:raise ValueError('V6 tomato verifier belongs to another model')
    vh=np.load(d/'crop_v6_tomato.npz')
    dim=1280+512+512+len(self.dc)
    if vh['W'].shape!=(dim,) or vh['Wbio'].shape!=(dim,):raise ValueError('V6 tomato verifier dimension mismatch')
    self.v6=(vh,vm)
  self.v7_foreground=None
  if (d/'crop_v7_foreground.npz').exists() and (d/'crop_v7_foreground_meta.json').exists():
   vm=json.loads((d/'crop_v7_foreground_meta.json').read_text())
   if vm.get('foreground_enabled'):
    if vm['base_sha256']!=self.meta['base_sha256']:raise ValueError('V7 foreground verifier belongs to another model')
    if vm['classes']!=['corn','other','rice','wheat']:raise ValueError('V7 foreground verifier class mismatch')
    vh=np.load(d/'crop_v7_foreground.npz');dim=1280+512+512+len(self.dc)
    if any(vh[k].shape!=(dim,4) for k in ('W','Wbio','Wmc')):raise ValueError('V7 foreground verifier dimension mismatch')
    self.v7_foreground=(vh,vm)
    self.image_labels=json.loads((d/'labels.json').read_text())

  self.v10=None
  self.v10_error=None
  self.v10_available=False
  self._v10_lock=Lock()
  self._model_path=m
  vp=d/'crop_v10_meta.json'
  if vp.is_file():
   try:
    vm=json.loads(vp.read_text())
    self.v10_available=bool(vm.get('enabled') and vm['base_sha256']==self.meta['base_sha256'])
   except Exception as exc:
    self.v10_error=str(exc)

 def ensure_v10(self):
  # Only load the extra sessions for an explicit V10 request; V7 is unaffected.
  if not self.v10_available:raise ValueError('V10 not enabled')
  with self._v10_lock:
   if self.v10 is None:
    try:
     from .crop_v10 import CropV10
     self.v10=CropV10(self._model_path,self.names)
     self.v10_error=None
    except Exception as exc:
     self.v10_error=str(exc)
     raise
  return self.v10

 def evaluate(self,im,x,allow_foreground=True,allow_v10=False):
  raw=self.mobile.run(None,{self.mobile.get_inputs()[0].name:x})
  f=raw[-1][0];disease=raw[0][0]
  e=_norm(self.clip.run(['image_embeds'],{self.clip.get_inputs()[0].name:_clip(im)})[0][0])
  sim=e@self.Z.T
  plant=float(sim[self.zn=='plant'].max()-sim[self.zn=='nonplant'].max())
  sem=np.array([sim[self.zn==c].mean() for c in self.names])
  l=_softmax(f@self.Wl+self.bl);c=_softmax(e@self.Wc+self.bc);w=self.meta['clip_weight'];z=self.meta['text_weight']
  jw=self.meta.get("joint_weight",0.)
  j=_softmax(np.concatenate([f,e])@self.Wj+self.bj) if self.Wj is not None else l
  log=(1-z)*((1-jw)*((1-w)*np.log(np.maximum(l,1e-10))+w*np.log(np.maximum(c,1e-10)))+jw*np.log(np.maximum(j,1e-10)))+z*30*sem
  if self.dc is not None:
   basep=_softmax(disease)
   log[np.where(self.names=="rice")[0][0]]+=self.meta.get("rice_boost",0.)*basep[self.dc=="rice"].sum()
   log[np.where(self.names=="wheat")[0][0]]+=self.meta.get("wheat_boost",0.)*basep[self.dc=="wheat"].sum()
  if self.v2names is not None:
   p2=_softmax(raw[1][0]);i=int(p2.argmax());n=self.v2names[i]
   if n in self.names and n not in ["corn","tomato"]:log[np.where(self.names==n)[0][0]]+=self.meta.get("v2_boost",0.)*p2[i]
  p=_softmax(log)
  bw=self.meta.get("bio_weight",0.)
  be=None
  if self.bio is not None:
   be=_norm(self.bio.run([self.bio.get_outputs()[0].name],{self.bio.get_inputs()[0].name:_clip(im)})[0][0])
   bp=_softmax(be@self.Wb+self.bb)
   p=_softmax((1-bw)*np.log(np.maximum(p,1e-10))+bw*np.log(np.maximum(bp,1e-10)))
  method='field_v3';gate_meta=self.meta
  if self.broad is not None and be is not None and plant>=self.meta['plant_gap']:
   h=self.broad;bm=self.broad_meta
   sl=_softmax(f@h['Wl']+h['bl']);sc=_softmax(e@h['Wc']+h['bc']);sj=_softmax(np.concatenate([f,e])@h['Wj']+h['bj'])
   bsim=e@h['Z'].T;bsem=np.array([bsim[h['zn']==c].mean() for c in self.names]);cw=bm['clip_weight'];jw=bm['joint_weight'];sw=bm['text_weight']
   log4=(1-sw)*((1-jw)*((1-cw)*np.log(np.maximum(sl,1e-10))+cw*np.log(np.maximum(sc,1e-10)))+jw*np.log(np.maximum(sj,1e-10)))+sw*30*bsem
   bp0=_softmax(disease);dc=h['disease_crops']
   log4[np.where(self.names=='rice')[0][0]]+=bm['rice_boost']*bp0[dc=='rice'].sum()
   log4[np.where(self.names=='wheat')[0][0]]+=bm['wheat_boost']*bp0[dc=='wheat'].sum()
   pp2=_softmax(raw[1][0]);i=int(pp2.argmax());n=h['v2names'][i]
   if n in self.names and n not in ['corn','tomato']:log4[np.where(self.names==n)[0][0]]+=bm['v2_boost']*pp2[i]
   p4=_softmax(log4);bp4=_softmax(be@h['Wb']+h['bb']);bw4=bm['bio_weight'];p4=_softmax((1-bw4)*np.log(np.maximum(p4,1e-10))+bw4*np.log(np.maximum(bp4,1e-10)))
   o4=np.argsort(p4)[::-1];t4=str(self.names[o4[0]]);pr4=float(p4[o4[0]]);m4=pr4-float(p4[o4[1]]);t3=str(self.names[p.argmax()]);priority=self.route['priority']
   broadmask=np.array([n not in priority+['unsupported_plant'] for n in self.names])
   if t4 not in priority+['unsupported_plant'] and plant>=bm['plant_gap'] and pr4>=bm['crop_min'] and m4>=bm['margin'] and pr4>=self.route['min_top'] and float(p4[broadmask].sum())>=self.route['min_broad_sum'] and (t3 not in priority or pr4-float(p.max())>=self.route['min_delta']):
    p=p4;method='field_v4_broad';gate_meta=bm
  if self.orange is not None and be is not None and plant>=self.meta['plant_gap']:
   ow,ob=self.orange;oz=float(np.concatenate([f,e,be])@ow+ob);op=1/(1+np.exp(-np.clip(oz,-60,60)))
   if op>=self.orange_meta['min_score']:
    oi=int(np.where(self.names=='orange')[0][0]);p=p.copy();p[oi]=0
    p=p/max(float(p.sum()),1e-12)*(1-op);p[oi]=op;method='field_v4_orange';gate_meta=self.meta

  suggestion=None
  if self.v5 is not None and be is not None and plant>=self.meta['plant_gap']:
   vh,vm=self.v5;before=np.argsort(p)[::-1];bc=str(self.names[before[0]]);bs=float(p[before[0]]);bm=bs-float(p[before[1]])
   prior_accepted=bc!='unsupported_plant' and bs>=gate_meta['crop_min'] and bm>=gate_meta['margin']
   q=_softmax(np.concatenate([f,e,be])@vh['W']+vh['b']);qo=np.argsort(q)[::-1];qc=str(vh['names'][qo[0]]);qs=float(q[qo[0]]);qm=qs-float(q[qo[1]])
   if vm['enabled'] and prior_accepted and method!='field_v4_orange' and bc not in vm['protected_baseline'] and qc in vm['targets'] and qc!=bc and bs<=vm['max_base'] and qs>=vm['min_score'] and qm>=vm['min_margin']:
    pp=np.zeros_like(p)
    for ci,cn in enumerate(vh['names']):pp[np.where(self.names==cn)[0][0]]=q[ci]
    p=pp;method='field_v5_crop';gate_meta=self.meta
   elif vm['suggestion_enabled'] and not prior_accepted and qc in vm['targets'] and qs>=vm['suggest_score'] and qm>=vm['suggest_margin']:
    # Review only: preserve rejection; never convert an unsupported or uncertain image into an automatic decision.
    suggestion={'crop':qc,'score':round(qs,4)}
  veto=False;rescued=False
  if self.v6 is not None and be is not None and plant>=self.meta['plant_gap']:
   vh,vm=self.v6;before=np.argsort(p)[::-1];bc=str(self.names[before[0]]);bs=float(p[before[0]]);bm=bs-float(p[before[1]])
   prior_accepted=bc!='unsupported_plant' and bs>=gate_meta['crop_min'] and bm>=gate_meta['margin']
   z=np.concatenate([f,e,be,disease]);q=float(1/(1+np.exp(-np.clip(z@vh['W']+float(vh['b']),-60,60))));qb=float(1/(1+np.exp(-np.clip(z@vh['Wbio']+float(vh['bbio']),-60,60))))
   ti=int(np.where(self.names=='tomato')[0][0])
   if prior_accepted and bc=='tomato' and q<=vm['reject_score'] and qb<=vm['reject_bio']:
    veto=True;method='field_v6_tomato_veto';suggestion=None
   elif bc!='tomato' and bc not in vm['protected'] and method!='field_v4_orange' and p[ti]>=vm['min_prior'] and q>=vm['min_score'] and qb>=vm['min_bio'] and bs<=vm['max_base'] and (prior_accepted or (q>=vm['new_accept_min'] and qb>=vm['new_accept_bio'])):
    p=p.copy();p[ti]=0;p=p/max(float(p.sum()),1e-12)*(1-q);p[ti]=q
    rescued=True;method='field_v6_tomato';gate_meta=self.meta;suggestion=None
  # Preserve original disease logits/features. A second view can only rerank
  # uncertain crop identity when original and leaf-only crop evidence support it.
  foreground_review=False
  if allow_foreground and self.v7_foreground is not None and not veto and not rescued and be is not None and plant>=self.meta['plant_gap']:
   hh,mm=self.v7_foreground;rule=mm['foreground_rule'];cereals=['corn','rice','wheat'];before=np.argsort(p)[::-1];bc=str(self.names[before[0]]);bs=float(p[before[0]]);bm=bs-float(p[before[1]])
   if bc in cereals and bs<=rule['max_original_crop_score'] and sum(p[np.where(self.names==c)[0][0]]>rule['min_original_target_score'] for c in cereals)>=2:
    fg=_sky_leaf_view(im)
    if fg is not None:
     from .classifier import preprocess
     labels=self.image_labels
     vv=self.evaluate(fg,preprocess(fg,labels.get('input_size',224),labels['mean'],labels['std']),allow_foreground=False,allow_v10=False)
     c=vv['top']
     if c in cereals and c!=bc and p[np.where(self.names==c)[0][0]]>rule['min_original_target_score'] and vv['plant_gap']>=self.meta['plant_gap'] and vv['score']>=rule['min_foreground_crop_score'] and vv['margin']>=rule['min_foreground_margin']:
      ff,ee,bb=vv['features']
      if bb is not None:
       z=np.concatenate([ff,ee,bb,vv['disease_logits']]);q=_softmax(z@hh['W']+hh['b']);qb=_softmax(z@hh['Wbio']+hh['bbio']);qm=_softmax(z@hh['Wmc']+hh['bmc']);idx=mm['classes'].index(c)
       if q.argmax()==idx and qb.argmax()==idx and qm.argmax()==idx and q[idx]>=rule['min_specialist'] and qb[idx]>=rule['min_bio'] and qm[idx]>=rule['min_mobile_clip']:
        foreground_review=bs<gate_meta['crop_min'] or bm<gate_meta['margin']
        p=vv['probabilities'].copy();method='field_v7_foreground';gate_meta=self.meta;suggestion=None
  # Only the opt-in model modifies crop scores. Disease inputs remain unchanged.
  if allow_v10:
   pp=self.ensure_v10().apply(im,p,plant,self.meta['plant_gap'],method)
   if pp is not None:
    if int(pp.argmax())!=int(p.argmax()):
     rescued=False;foreground_review=False;gate_meta=self.meta;suggestion=None
     method='field_v10_finetuned_foundation'
    p=pp
  order=np.argsort(p)[::-1];top=str(self.names[order[0]]);conf=float(p[order[0]]);margin=conf-float(p[order[1]])
  candidates=[{'crop':str(self.names[i]),'score':round(float(p[i]),4)} for i in order if self.names[i]!='unsupported_plant'][:3]
  # Keep the actual scores, not the review-only suggestion or a top-three truncation.
  plan_candidates=[{'crop':str(self.names[i]),'score':float(p[i])} for i in order if self.names[i]!='unsupported_plant' and float(p[i])>CROP_PLAN_THRESHOLD]
  if veto:
   candidates=[c for c in candidates if c['crop']!='tomato']
   plan_candidates=[c for c in plan_candidates if c['crop']!='tomato']
  if suggestion is not None:candidates=[suggestion]+[c for c in candidates if c['crop']!=suggestion['crop']][:2]
  obvious_nonplant=plant<self.meta['plant_gap']
  supported=top!='unsupported_plant'
  accepted=not foreground_review and not veto and not obvious_nonplant and supported and (rescued or (conf>=gate_meta['crop_min'] and margin>=gate_meta['margin']))
  return dict(top=top,score=conf,margin=margin,accepted=accepted,obvious_nonplant=obvious_nonplant,candidates=candidates,plant_gap=plant,disease_logits=disease,features=(f,e,be),gate_method=method,plan_candidates=plan_candidates,probabilities=p)
