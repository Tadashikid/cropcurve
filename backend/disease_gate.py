"""Crop-conditional field disease head. Experimental conditions without independent validation are disabled."""
from pathlib import Path
import json,hashlib
import numpy as np
UNKNOWN='__unsupported_disease__'
def _softmax(z):
 a=np.exp(z-z.max());return a/a.sum()
class DiseaseGate:
 def __init__(self,model_path,classes):
  d=Path(model_path).parent
  self.meta=json.loads((d/'disease_v4_meta.json').read_text())
  if self.meta['base_sha256']!=hashlib.sha256(Path(model_path).read_bytes()).hexdigest():raise ValueError('Disease adaptation belongs to a different original model')
  self.head=np.load(d/'disease_v4_heads.npz');self.classes=list(classes)
  self.enabled=[c for c,m in self.meta['crops'].items() if m.get('enabled')]
  for c in self.enabled:
   ids=self.head[c+'_ids'];names=self.head[c+'_names'];original=[self.classes[int(i)] for i in ids]
   if list(names[:len(original)])!=original or any(n not in self.classes and n!=UNKNOWN for n in names):raise ValueError('Disease label mismatch')
 def evaluate(self,crop,features,logits):
  if crop not in self.enabled:return None
  f,e,bio=features
  if bio is None:return None
  m=self.meta['crops'][crop];h=self.head;n=h[crop+'_names'];ids=h[crop+'_ids']
  l=_softmax(f@h[crop+'_Wl']+h[crop+'_bl']);j=_softmax(np.concatenate([f,e,bio])@h[crop+'_Wj']+h[crop+'_bj'])
  prior=_softmax(logits[ids])
  if UNKNOWN in n:prior=np.concatenate([prior*.97,[.03]])
  w=m['joint_weight'];pw=m['prior_weight']
  p=_softmax((1-pw)*((1-w)*np.log(np.maximum(l,1e-10))+w*np.log(np.maximum(j,1e-10)))+pw*np.log(np.maximum(prior,1e-10)))
  order=np.argsort(p)[::-1];top=str(n[order[0]]);score=float(p[order[0]]);margin=float(score-p[order[1]])
  accepted=top!=UNKNOWN and score>=m['min_score'] and margin>=m['min_margin']
  known=[{'disease_id':str(n[i]),'confidence':round(float(p[i]),4)} for i in order if n[i]!=UNKNOWN][:3]
  old=self.classes[int(ids[np.argmax(logits[ids])])]
  return dict(top=top,score=score,accepted=accepted,unsupported=top==UNKNOWN,known=known,original_condition=old,margin=margin)
