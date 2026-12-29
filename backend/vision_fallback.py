"""Optional, consent-based crop suggestion. Never determines disease or treatment."""
import os,base64,io
import httpx
from PIL import Image,ImageOps
def available():
 return bool(os.getenv("CROPCURVE_VLM_ENABLED","").lower()=="true" and os.getenv("GROQ_API_KEY","").strip() and os.getenv("GROQ_VISION_MODEL","").strip())
async def suggest(data,crops):
 if not available():return None
 try:
  with Image.open(io.BytesIO(data)) as im:
   im=ImageOps.exif_transpose(im).convert("RGB");im.thumbnail((640,640));buf=io.BytesIO();im.save(buf,"JPEG",quality=85)
  url="data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")
  content=[{"type":"text","text":"Identify the crop in this photograph. Output exactly one token from "+", ".join(crops)+", or unknown if uncertain, not a crop, or unsupported. Never diagnose a disease."},{"type":"image_url","image_url":{"url":url}}]
  async with httpx.AsyncClient(timeout=15) as client:
   r=await client.post("https://api.groq.com/openai/v1/chat/completions",headers={"Authorization":"Bearer "+os.getenv("GROQ_API_KEY")},json={"model":os.getenv("GROQ_VISION_MODEL"),"messages":[{"role":"user","content":content}],"max_tokens":12,"temperature":0})
   r.raise_for_status()
   out=r.json()["choices"][0]["message"]["content"].strip().lower()
   return out if out in crops else None
 except Exception:return None
