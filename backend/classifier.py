"""Leaf-photo classifier.

Uses the ONNX model exported by ml/train.py (onnxruntime is light and fast on CPU, so the
backend doesn't need PyTorch). If no model file exists yet, it runs in DEMO MODE so the
frontend and simulation can be built and tested in parallel: the diagnosis comes from
the filename (e.g. "late_blight_3.jpg") or, failing that, from a hash of the image.
Every response says which mode produced it, and the UI shows a banner in demo mode.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from . import config

DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]



def _name_tokens(text: str) -> set[str]:
    """'PotatoEarlyBlight1.JPG' / 'late_blight-2.jpg' -> {'potato','early','blight'} etc."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text or "")
    return {t for t in re.split(r"[^a-z]+", text.lower()) if len(t) > 1 and t not in {"jpg", "jpeg", "png", "img", "the", "leaf"}}


def demo_guess(filename: str, classes: list[str]) -> str | None:
    """Best class for a file name in demo mode: most shared words, at least two."""
    toks = _name_tokens(filename.rsplit(".", 1)[0])
    best, best_score = None, 0.0
    for c in classes:
        ct = set(c.split("_"))
        overlap = len(toks & ct)
        score = overlap - 0.01 * len(ct)
        if overlap >= 2 and score > best_score:
            best, best_score = c, score
    return best


class ImageError(ValueError):
    """Bad upload; message is safe to show to the user."""


def load_image(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)  # phone photos are often rotated via EXIF
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise ImageError("That file isn't a readable image. Upload a JPG or PNG photo of a leaf.") from e


def preprocess(img: Image.Image, size: int, mean, std) -> np.ndarray:
    """Resize shorter side to size*256/224, centre-crop to size: matches train.py eval transform."""
    resize_to = int(round(size * 256 / 224))
    w, h = img.size
    scale = resize_to / min(w, h)
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    img = img.crop((left, top, left + size, top + size))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return x.transpose(2, 0, 1)[None, ...].astype(np.float32)


def quality_warnings(img: Image.Image) -> list[str]:
    warnings = []
    w, h = img.size
    if min(w, h) < 160:
        warnings.append("The photo is very small. Move closer so one leaf fills the frame.")
    g = img.convert("L")
    g.thumbnail((512, 512))
    a = np.asarray(g, dtype=np.float32)
    if a.size and a.shape[0] > 2 and a.shape[1] > 2:
        lap = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
        if lap.var() < 40:
            warnings.append("The photo looks blurry. Hold the phone steady and tap the leaf to focus.")
    mean = float(a.mean()) if a.size else 128
    if mean < 45:
        warnings.append("The photo is very dark. Take it in daylight.")
    elif mean > 225:
        warnings.append("The photo is overexposed. Avoid direct glare on the leaf.")
    return warnings


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class Classifier:
    def __init__(self, model_path: Path = config.MODEL_PATH, labels_path: Path = config.LABELS_PATH):
        self.session = None
        self.crop_head = None
        self.crop_gate = None
        self.crop_gate_error = None
        self.disease_gate = None
        self.disease_gate_error = None
        self.crop_model_error = None
        from . import data_store

        self.classes = sorted(data_store.diseases())
        self.size, self.mean, self.std = 224, DEFAULT_MEAN, DEFAULT_STD
        self.load_error = None
        if Path(model_path).exists() and Path(labels_path).exists():
            try:
                import onnxruntime as ort

                meta = json.loads(Path(labels_path).read_text())
                self.classes = meta["classes"]
                self.size = int(meta.get("input_size", 224))
                self.mean = meta.get("mean", DEFAULT_MEAN)
                self.std = meta.get("std", DEFAULT_STD)
                self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
                self.input_name = self.session.get_inputs()[0].name
                candidate = Path(model_path).with_name("cropcurve_crop_v2.onnx")
                head_path = Path(model_path).with_name("crop_head.json")
                if candidate.is_file() and head_path.is_file():
                    try:
                        head = json.loads(head_path.read_text())
                        if hashlib.sha256(Path(model_path).read_bytes()).hexdigest() != head["base_sha256"]:
                            raise ValueError("Crop head was trained against a different disease model")
                        if head.get("enabled", False):
                            alternative = ort.InferenceSession(str(candidate), providers=["CPUExecutionProvider"])
                            outputs = {item.name: item for item in alternative.get_outputs()}
                            if ("logits" not in outputs or "crop_logits" not in outputs or
                                    outputs["logits"].shape[-1] != len(self.classes) or
                                    outputs["crop_logits"].shape[-1] != len(head["field_crops"]) or
                                    not set(head["field_crops"]).issubset({c.split("_")[0] for c in self.classes})):
                                raise ValueError("Crop model output and label metadata do not match")
                            self.session = alternative
                            self.crop_head = head
                            self.input_name = self.session.get_inputs()[0].name
                    except Exception as exc:
                        self.crop_model_error = str(exc)

            except Exception as e:  # keep the server up; report in /api/health
                self.session = None
                self.load_error = f"{type(e).__name__}: {e}"
        elif Path(model_path).exists() or Path(labels_path).exists():
            self.load_error = "Found only one of the model file and labels.json; both are needed."
        if self.loaded and Path(model_path).with_name("crop_v3_meta.json").exists():
            try:
                from .crop_gate import CropGate
                self.crop_gate = CropGate(model_path)
            except Exception as exc:
                self.crop_gate_error = str(exc)

        if self.crop_gate is not None and Path(model_path).with_name("disease_v4_meta.json").exists():
            try:
                from .disease_gate import DiseaseGate
                self.disease_gate = DiseaseGate(model_path, self.classes)
            except Exception as exc:
                self.disease_gate_error = str(exc)


    @property
    def loaded(self) -> bool:
        return self.session is not None

    def _probs(self, img: Image.Image, data: bytes, filename: str) -> np.ndarray:
        if self.loaded:
            x = preprocess(img, self.size, self.mean, self.std)
            logits = self.session.run(None, {self.input_name: x})[0][0]
            return _softmax(np.asarray(logits, dtype=np.float64))

        # demo mode: deterministic fake probabilities
        h = int(hashlib.sha256(data).hexdigest(), 16)
        top = demo_guess(filename, self.classes)
        conf = 0.88 if top else 0.45 + (h % 50) / 100
        if top is None:
            top = self.classes[h % len(self.classes)]
        probs = np.full(len(self.classes), (1 - conf) / (len(self.classes) - 1))
        probs[self.classes.index(top)] = conf
        # make the runner-up clearly second so the low-confidence path is testable
        second = (self.classes.index(top) + 1 + h % (len(self.classes) - 1)) % len(self.classes)
        bump = min(probs.sum() - conf, 0.6 * (1 - conf))
        probs[second] += bump
        probs /= probs.sum()
        return probs

    @property
    def crops(self) -> list[str]:
        return sorted({c.split("_")[0] for c in self.classes})

    def _crop_plan_conditions(self, candidates, probs, gate=None):
        """One conditional diagnosis per real, supported crop score over 15%.

        The original model score remains unconditional; do not renormalize a
        tiny disease score into a convincing prediction. The adapted wheat
        head can explicitly withhold its condition instead of guessing.
        """
        if not self.loaded or (gate is not None and gate["obvious_nonplant"]):
            return []
        disease_crops = np.array([c.split("_")[0] for c in self.classes])
        out = []
        for item in sorted(candidates, key=lambda c: c["score"], reverse=True):
            name, score = item["crop"], float(item["score"])
            if score <= config.CROP_PLAN_THRESHOLD or name not in self.crops:
                continue
            indices = np.flatnonzero(disease_crops == name)
            if not len(indices):
                continue
            i = int(indices[np.argmax(probs[indices])])
            condition = {"disease_id": self.classes[i], "disease_score": float(probs[i]),
                         "disease_method": "original_model", "condition_unknown": False}
            if gate is not None and self.disease_gate is not None:
                updated = self.disease_gate.evaluate(name, gate["features"], gate["disease_logits"])
                if updated is not None:
                    condition["disease_method"] = "field_v4"
                    if updated["unsupported"] or not updated["known"]:
                        condition.update(disease_id=None, disease_score=None, condition_unknown=True)
                    else:
                        condition.update(disease_id=updated["known"][0]["disease_id"],
                                         disease_score=updated["known"][0]["confidence"])
            out.append({"crop": name, "crop_score": score, **condition})
        return out

    def predict(self, data: bytes, filename: str = "", crop: str | None = None) -> dict:
        img = load_image(data)
        legacy = crop == "__legacy__"
        v2 = crop == "__v2__"
        v10 = crop == "__v10__"
        if legacy or v2 or v10:
            crop = None
        if self.crop_gate_error and not legacy and not v2:
            raise ImageError("The new crop model failed to load. Please retry later or select the previous model explicitly.")
        if v10 and not (self.loaded and self.crop_gate is not None and getattr(self.crop_gate, "v10_available", False)):
            raise ImageError("V10 is unavailable. Select the stable V7 model and retry.")
        if crop and crop not in self.crops:
            raise ImageError("Select a supported crop or choose automatic detection.")
        crop_names = np.array(self.crops)
        disease_crops = np.array([c.split("_")[0] for c in self.classes])
        field_probs = None
        gate = None
        if self.loaded and self.crop_gate is not None and not legacy and not v2:
            x = preprocess(img, self.size, self.mean, self.std)
            if v10:
                try:
                    gate = self.crop_gate.evaluate(img, x, allow_v10=True)
                except Exception as exc:
                    raise ImageError("V10 could not run. Please retry or select the stable V7 model.") from exc
            else:
                gate = self.crop_gate.evaluate(img, x)
            if gate["obvious_nonplant"] or (not crop and not gate["accepted"]):
                provisional = self._crop_plan_conditions(
                    gate.get("plan_candidates", gate["candidates"]),
                    _softmax(np.asarray(gate["disease_logits"], dtype=np.float64)), gate)
                return {"rejected": True, "crop_review": not gate["obvious_nonplant"],
                        "crop_candidates": gate["candidates"] if not gate["obvious_nonplant"] else [],
                        "crop_plan_candidates": provisional,
                        "reason": ("No supported crop leaf was detected. Upload a clear crop plant or leaf photo."
                                   if gate["obvious_nonplant"] else "The crop identification is uncertain. Confirm one of the possible crops or upload a clearer photo."),
                        "mode": "model", "crop_method": "field_v3", "guidance_blocked": True,
                        "crop_needs_confirmation": True, "quality_warnings": quality_warnings(img)}
        if gate is not None:
            probs = _softmax(np.asarray(gate["disease_logits"], dtype=np.float64))
        elif self.loaded and self.crop_head is not None:
            x = preprocess(img, self.size, self.mean, self.std)
            logits, crop_logits = self.session.run(["logits", "crop_logits"], {self.input_name: x})
            probs = _softmax(np.asarray(logits[0], dtype=np.float64))
            field_probs = _softmax(np.asarray(crop_logits[0], dtype=np.float64))
        else:
            probs = self._probs(img, data, filename)
        original = str(disease_crops[probs.argmax()])
        group = np.array([probs[disease_crops == c].sum() for c in crop_names])
        crop_scores = group.copy(); chosen = original; method = "legacy_model" if legacy else "original_model"
        covered = []
        if field_probs is not None and not legacy:
            covered = self.crop_head["field_crops"]
            learned = np.zeros(len(crop_names), dtype=np.float64)
            for name, value in zip(covered, field_probs):
                learned[np.where(crop_names == name)[0][0]] = value
            alpha = float(self.crop_head["blend_alpha"])
            crop_scores = alpha * learned + (1 - alpha) * group
            method = "field_crop_head"
            # New automatic mode covers only field-trained crop species. All 16 remain available via manual selection or the legacy model.
            chosen = str(crop_names[crop_scores.argmax()])
        if gate is not None:
            crop_scores = np.zeros(len(crop_names), dtype=np.float64)
            for candidate in gate["candidates"]:
                crop_scores[np.where(crop_names == candidate["crop"])[0][0]] = candidate["score"]
            chosen = gate["top"] if gate["top"] in self.crops else gate["candidates"][0]["crop"]
            method = gate.get("gate_method", "field_v3")
        if crop:
            chosen = crop; method = "user_selected"
        crop_order = np.argsort(crop_scores)[::-1]
        plan_scores = (gate.get("plan_candidates", gate["candidates"]) if gate is not None else
                       [{"crop": str(crop_names[i]), "score": float(crop_scores[i])} for i in crop_order])
        provisional = self._crop_plan_conditions(plan_scores, probs, gate)
        candidates = [{"crop": str(crop_names[i]), "score": round(float(crop_scores[i]), 4)} for i in crop_order[:3]]
        idx = int(np.where(crop_names == chosen)[0][0]); crop_score = float(crop_scores[idx])
        if chosen not in {x["crop"] for x in candidates}:
            candidates.insert(0, {"crop": chosen, "score": round(crop_score, 4)})
        selected_indices = np.flatnonzero(disease_crops == chosen)
        order = selected_indices[np.argsort(probs[selected_indices])[::-1]]
        # Preserve unconditional disease probability; do not inflate it by masking other crops.
        top = [{"disease_id": self.classes[i], "confidence": round(float(probs[i]), 4)} for i in order[:3]]
        crop_uncertain = (chosen != original) if gate is not None else (not crop and (chosen != original or crop_score < 0.60 or
                         (field_probs is not None and not legacy and original not in covered) or
                         float(crop_scores[crop_order[0]] - crop_scores[crop_order[1]]) < 0.15))
        warnings = quality_warnings(img)
        low = top[0]["confidence"] < config.CONFIDENCE_THRESHOLD
        blocked = bool(not self.loaded or crop_uncertain or low or warnings or len(selected_indices) == 1 or (gate is not None and not gate["accepted"]))
        disease_method = "original_model"
        if gate is not None and self.disease_gate is not None:
            updated = self.disease_gate.evaluate(chosen, gate["features"], gate["disease_logits"])
            if updated is not None:
                disease_method = "field_v4"
                if updated["unsupported"]:
                    return {"rejected": True, "condition_review": True, "crop_review": False,
                            "crop": chosen, "crop_score": round(crop_score, 4), "crop_method": method,
                            "crop_candidates": candidates, "crop_plan_candidates": provisional, "disease_method": disease_method,
                            "reason": "The crop is identified, but the leaf condition is outside the supported disease set or cannot be distinguished reliably. Use a clearer leaf photograph or ask an agricultural specialist.",
                            "mode": "model", "guidance_blocked": True, "crop_needs_confirmation": False,
                            "quality_warnings": warnings}
                top = updated["known"]
                low = not updated["accepted"]
                # Never use changed disease labels to generate treatment advice solely from an experimental head.
                # Preserve every V3 safety block; require independent agreement from the original disease model.
                blocked = bool(blocked or low or updated["top"] != updated["original_condition"])

        return {"disease_id": top[0]["disease_id"], "confidence": top[0]["confidence"],
                "low_confidence": bool(low), "top": top, "quality_warnings": warnings,
                "mode": "model" if self.loaded else "demo", "crop": chosen,
                "crop_score": round(crop_score, 4), "crop_method": method, "disease_method": disease_method,
                "crop_candidates": candidates, "crop_plan_candidates": provisional, "crop_needs_confirmation": bool(crop_uncertain),
                "guidance_blocked": blocked, "single_condition_crop": len(selected_indices) == 1}
