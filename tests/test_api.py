"""End-to-end API test (needs fastapi + httpx installed). Run: pytest -q"""
import io

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from backend.main import app  # noqa: E402

client = TestClient(app)


def _jpeg():
    a = np.random.default_rng(1).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG")
    return buf.getvalue()


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200 and "model_loaded" in r.json()


def test_analyze_manual_weather(monkeypatch):
    # Test forecast logic with a fixed diagnosis; random noise is not a leaf.
    from backend.main import classifier
    monkeypatch.setattr(classifier, "predict", lambda *args, **kwargs: {
        "disease_id": "tomato_late_blight", "confidence": 0.99, "low_confidence": False,
        "top": [{"disease_id": "tomato_late_blight", "confidence": 0.99}], "quality_warnings": [],
        "mode": "model", "crop": "tomato", "crop_score": 0.99, "crop_method": "user_selected",
        "crop_candidates": [], "crop_needs_confirmation": False, "guidance_blocked": False})
    r = client.post("/api/analyze",
                    files={"image": ("early_blight.jpg", _jpeg(), "image/jpeg")},
                    data={"extent": "several", "weather_mode": "manual", "temp": "25", "humidity": "90", "rain_mm": "2"})
    assert r.status_code == 200, r.text
    body = r.json()
    sim = body["simulation"]
    assert len(sim["no_action"]) == len(body["weather"]["days"]) + 1
    assert "0" in sim["treated"]
    assert body["recommendation"]["primary"] is not None


def test_disease_without_forecast_still_diagnoses():
    r = client.post("/api/analyze",
                    files={"image": ("AppleScab1.JPG", _jpeg(), "image/jpeg")},
                    data={"weather_mode": "manual", "temp": "20", "humidity": "85", "rain_mm": "0"})
    assert r.status_code == 200, r.text
    body = r.json()
    if body["diagnosis"]["mode"] == "demo":
        assert body["disease"]["id"] == "apple_apple_scab"
        assert body["simulation"] is None


def test_catalogue_and_samples():
    assert len(client.get("/api/diseases").json()) >= 38
    assert isinstance(client.get("/api/samples").json(), list)


def test_simulate_endpoint_and_bad_inputs():
    days = [{"date": f"2026-10-{d:02d}", "temp": 19, "humidity": 92, "rain_mm": 5} for d in range(1, 15)]
    r = client.post("/api/simulate", json={"disease_id": "tomato_late_blight", "extent": "few", "weather_days": days})
    assert r.status_code == 200
    assert client.post("/api/simulate", json={"disease_id": "nope", "weather_days": days}).status_code == 404
    bad = client.post("/api/analyze", files={"image": ("x.jpg", b"not an image", "image/jpeg")},
                      data={"weather_mode": "manual"})
    assert bad.status_code == 400


def test_crop_selection_and_ui():
    from pathlib import Path
    import json
    r=client.get("/api/health"); h=r.json(); assert h["model_loaded"] and h["n_classes"]==57 and len(h["crops"])==16
    assert h["crop_model_loaded"] == json.loads(Path("models/crop_head.json").read_text())["enabled"]
    assert not h["crop_model_error"] and 'id="crop-select"' in client.get("/").text
    sample=Path("models/samples/tomato_late_blight__1.jpg")
    r=client.post("/api/analyze",files={"image":(sample.name,sample.read_bytes(),"image/jpeg")},data={"crop":"potato","weather_mode":"manual"})
    assert r.status_code==200,r.text; x=r.json(); assert x["diagnosis"]["crop"]=="potato" and x["diagnosis"]["crop_method"]=="user_selected"
    assert all(t["disease_id"].startswith("potato_") for t in x["diagnosis"]["top"])
    assert x["disease"]["id"].startswith("potato_")
    if x["diagnosis"]["guidance_blocked"]:assert x["recommendation"] is None and x["simulation"] is None


def test_dark_image_withholds_treatment():
    buf=io.BytesIO();Image.new("RGB",(256,256),(0,0,0)).save(buf,format="JPEG")
    r=client.post("/api/analyze",files={"image":("black.jpg",buf.getvalue(),"image/jpeg")},data={"weather_mode":"manual"})
    assert r.status_code==200,r.text; x=r.json();assert x["diagnosis"]["guidance_blocked"] and x["recommendation"] is None and x["simulation"] is None


def test_unsupported_crop_rejected():
    r=client.post("/api/analyze",files={"image":("test.jpg",_jpeg(),"image/jpeg")},data={"crop":"not-a-supported-crop","weather_mode":"manual"})
    assert r.status_code==400


def test_legacy_and_field_modes():
    from pathlib import Path
    p=Path("models/samples/tomato_late_blight__1.jpg"); image=p.read_bytes()
    for choice,mode in (("__legacy__","legacy_model"),("__v2__","field_crop_head")):
        r=client.post("/api/analyze",files={"image":(p.name,image,"image/jpeg")},data={"crop":choice,"weather_mode":"manual"})
        assert r.status_code==200,r.text
        assert r.json()["diagnosis"]["crop_method"]==mode
        if not choice:
            assert r.json()["diagnosis"]["crop"] in client.get("/api/health").json()["field_crops"]

def test_v3_rejected_photo_never_runs_forecast(monkeypatch):
    from backend.main import classifier
    from backend import vision_fallback
    monkeypatch.setattr(classifier,"predict",lambda *a,**k:{"rejected":True,"crop_review":False,"reason":"Not a plant","mode":"model","crop_method":"field_v3","guidance_blocked":True})
    monkeypatch.setattr(vision_fallback,"available",lambda:True)
    async def must_not_call(*a,**k):
        raise AssertionError("must not send obvious nonplant to external API")
    monkeypatch.setattr(vision_fallback,"suggest",must_not_call)
    r=client.post("/api/analyze",files={"image":("x.jpg",_jpeg(),"image/jpeg")},data={"weather_mode":"manual","crop":"wheat","vision_consent":"true"})
    assert r.status_code==200
    x=r.json();assert x["diagnosis"]["rejected"] and x["disease"] is None and x["weather"] is None and x["recommendation"] is None and x["simulation"] is None

def test_optional_vision_only_on_consent(monkeypatch):
    from backend.main import classifier
    from backend import vision_fallback
    monkeypatch.setattr(classifier,"predict",lambda *a,**k:{"rejected":True,"crop_review":True,"reason":"Uncertain","mode":"model","crop_method":"field_v3","guidance_blocked":True})
    monkeypatch.setattr(vision_fallback,"available",lambda:True)
    calls=[]
    async def suggest(*a,**k):
        calls.append(1); return "tomato"
    monkeypatch.setattr(vision_fallback,"suggest",suggest)
    for consent in ("false","true"):
        r=client.post("/api/analyze",files={"image":("x.jpg",_jpeg(),"image/jpeg")},data={"weather_mode":"manual","vision_consent":consent})
        assert r.status_code==200
        x=r.json(); assert x["diagnosis"]["rejected"] and x["disease"] is None and x["recommendation"] is None
        assert ("suggested_crop" in x["diagnosis"])==(consent=="true")
    assert len(calls)==1

def test_v3_assets_load_and_are_default():
    from pathlib import Path
    if not Path("models/crop_v3_meta.json").exists(): pytest.skip("V3 candidate not integrated yet")
    h=client.get("/api/health").json(); assert h["crop_v3_loaded"] and not h["crop_v3_error"]
    p=Path("models/samples/tomato_late_blight__1.jpg")
    r=client.post("/api/analyze",files={"image":(p.name,p.read_bytes(),"image/jpeg")},data={"weather_mode":"manual"})
    assert r.status_code==200 and r.json()["diagnosis"]["crop_method"]=="field_v3"
    if r.json()["diagnosis"].get("rejected"): assert r.json()["disease"] is None


def test_v4_unknown_condition_retains_crop_and_withholds_forecast(monkeypatch):
    from backend.main import classifier
    from types import SimpleNamespace
    logits = np.zeros(len(classifier.classes)); logits[classifier.classes.index("tomato_early_blight")] = 10
    fake = {"obvious_nonplant":False,"accepted":True,"top":"tomato","candidates":[{"crop":"tomato","score":.99}],"disease_logits":logits,"features":(None,None,None)}
    monkeypatch.setattr(classifier, "crop_gate", SimpleNamespace(evaluate=lambda *a,**k:fake))
    monkeypatch.setattr(classifier, "disease_gate", SimpleNamespace(evaluate=lambda *a,**k:{"unsupported":True,"top":"__unsupported_disease__","accepted":False,"known":[],"original_condition":"tomato_early_blight"}))
    r=client.post("/api/analyze",files={"image":("leaf.jpg",_jpeg(),"image/jpeg")},data={"weather_mode":"manual"})
    assert r.status_code==200,r.text
    x=r.json();assert x["diagnosis"]["crop"]=="tomato" and x["diagnosis"]["condition_review"] and x["diagnosis"]["rejected"]
    assert x["disease"] is None and x["weather"] is None and x["simulation"] is None and x["recommendation"] is None


def test_v4_disagreement_with_original_blocks_treatment(monkeypatch):
    from backend.main import classifier
    from types import SimpleNamespace
    logits = np.zeros(len(classifier.classes)); logits[classifier.classes.index("tomato_early_blight")] = 10
    fake={"obvious_nonplant":False,"accepted":True,"top":"tomato","candidates":[{"crop":"tomato","score":.99}],"disease_logits":logits,"features":(None,None,None)}
    monkeypatch.setattr(classifier,"crop_gate",SimpleNamespace(evaluate=lambda *a,**k:fake))
    monkeypatch.setattr(classifier,"disease_gate",SimpleNamespace(evaluate=lambda *a,**k:{"unsupported":False,"top":"tomato_late_blight","accepted":True,"known":[{"disease_id":"tomato_late_blight","confidence":.97}],"original_condition":"tomato_early_blight"}))
    r=client.post("/api/analyze",files={"image":("leaf.jpg",_jpeg(),"image/jpeg")},data={"weather_mode":"manual"})
    assert r.status_code==200,r.text
    x=r.json();assert x["diagnosis"]["disease_id"]=="tomato_late_blight" and x["diagnosis"]["disease_method"]=="field_v4" and x["diagnosis"]["guidance_blocked"]
    assert x["simulation"] is None and x["recommendation"] is None



def test_all_crop_candidates_above_15_percent_get_provisional_plans(monkeypatch):
    from backend.main import classifier
    from types import SimpleNamespace
    logits = np.zeros(len(classifier.classes))
    for did in ("tomato_late_blight", "potato_early_blight", "corn_maize_common_rust", "pepper_bell_bacterial_spot", "rice_brown_spot"):
        logits[classifier.classes.index(did)] = 5
    scores = [{"crop":"tomato","score":.31}, {"crop":"potato","score":.20},
              {"crop":"corn","score":.18}, {"crop":"pepper","score":.16},
              {"crop":"rice","score":.15}]
    gate = {"obvious_nonplant":False, "accepted":False, "top":"tomato", "candidates":scores[:3],
            "plan_candidates":scores, "disease_logits":logits, "features":(None,None,None)}
    monkeypatch.setattr(classifier,"crop_gate",SimpleNamespace(evaluate=lambda *a,**k:gate))
    monkeypatch.setattr(classifier,"disease_gate",None)
    r=client.post("/api/analyze",files={"image":("leaf.jpg",_jpeg(),"image/jpeg")},data={"weather_mode":"manual","extent":"several"})
    assert r.status_code==200,r.text
    x=r.json()
    assert x["diagnosis"]["rejected"] and x["recommendation"] is None and x["simulation"] is None
    assert [p["crop"] for p in x["candidate_plans"]]==["tomato","potato","corn","pepper"]
    assert all(p["crop_score"]>.15 and p["provisional"] and p["recommendation"] is None for p in x["candidate_plans"])
    assert x["candidate_plans"][0]["disease"]["id"]=="tomato_late_blight"
    assert x["candidate_plans"][0]["simulation"]["treated"]=={}
    assert x["candidate_plans"][0]["care_if_confirmed"]
    assert x["weather"]["source"]=="manual"


def test_no_provisional_plans_for_obvious_nonplant(monkeypatch):
    from backend.main import classifier
    from types import SimpleNamespace
    logits=np.zeros(len(classifier.classes))
    gate={"obvious_nonplant":True,"accepted":False,"top":"tomato","candidates":[{"crop":"tomato","score":.99}],
          "plan_candidates":[{"crop":"tomato","score":.99}],"disease_logits":logits,"features":(None,None,None)}
    monkeypatch.setattr(classifier,"crop_gate",SimpleNamespace(evaluate=lambda *a,**k:gate))
    r=client.post("/api/analyze",files={"image":("notplant.jpg",_jpeg(),"image/jpeg")},data={"weather_mode":"manual"})
    assert r.status_code==200,r.text
    x=r.json()
    assert x["diagnosis"]["rejected"] and x["candidate_plans"]==[] and x["weather"] is None


def test_unknown_wheat_condition_has_provisional_card_but_no_fake_disease(monkeypatch):
    from backend.main import classifier
    from types import SimpleNamespace
    logits=np.zeros(len(classifier.classes)); logits[classifier.classes.index("wheat_yellow_rust")]=10
    scores=[{"crop":"wheat","score":.98}]
    gate={"obvious_nonplant":False,"accepted":True,"top":"wheat","candidates":scores,
          "plan_candidates":scores,"disease_logits":logits,"features":(None,None,None)}
    monkeypatch.setattr(classifier,"crop_gate",SimpleNamespace(evaluate=lambda *a,**k:gate))
    monkeypatch.setattr(classifier,"disease_gate",SimpleNamespace(evaluate=lambda *a,**k:{
        "unsupported":True,"top":"__unsupported_disease__","known":[],"accepted":False}))
    r=client.post("/api/analyze",files={"image":("wheat.jpg",_jpeg(),"image/jpeg")},data={"weather_mode":"manual"})
    assert r.status_code==200,r.text
    x=r.json(); assert x["diagnosis"]["condition_review"]
    plan=x["candidate_plans"][0]
    assert plan["crop"]=="wheat" and plan["condition_unknown"] and plan["disease"] is None
    assert plan["simulation"] is None and plan["recommendation"] is None


def test_real_sample_has_candidate_plan():
    from pathlib import Path
    sample=Path("models/samples/tomato_late_blight__1.jpg")
    r=client.post("/api/analyze",files={"image":(sample.name,sample.read_bytes(),"image/jpeg")},data={"weather_mode":"manual"})
    assert r.status_code==200,r.text
    x=r.json()
    assert x["candidate_plans"] and x["candidate_plans"][0]["crop"]=="tomato"
    assert x["candidate_plans"][0]["disease"]["id"]=="tomato_late_blight"
    assert all(p["crop_score"]>.15 for p in x["candidate_plans"])



@pytest.mark.parametrize("score,expected", [(0.149,False),(0.151,True),(0.97,True)])
def test_15_percent_primary_treatment_scenario(monkeypatch,score,expected):
    from backend.main import classifier
    diagnosis={"disease_id":"tomato_late_blight","confidence":.21,"low_confidence":True,
               "top":[{"disease_id":"tomato_late_blight","confidence":.21}],"quality_warnings":[],
               "mode":"model","crop":"tomato","crop_score":score,"crop_method":"field_v3",
               "crop_candidates":[],"crop_needs_confirmation":False,"guidance_blocked":True}
    monkeypatch.setattr(classifier,"predict",lambda *a,**k:diagnosis)
    r=client.post("/api/analyze",files={"image":("leaf.jpg",_jpeg(),"image/jpeg")},data={"weather_mode":"manual","temp":"20","humidity":"92"})
    assert r.status_code==200,r.text
    x=r.json()
    assert x["diagnosis"]["guidance_blocked"]
    assert x["recommendation"] is None and x["simulation"] is None
    assert bool(x["primary_preview"])==expected
    if expected:
        assert x["primary_preview"]["provisional"]
        assert x["primary_preview"]["simulation"]["no_action"]
        assert x["primary_preview"]["simulation"]["treated"]["0"]
        assert x["primary_preview"]["recommendation"]["primary"] is not None


def test_ambiguous_crop_over_threshold_gets_one_primary_preview(monkeypatch):
    from backend.main import classifier
    candidate={"crop":"tomato","crop_score":.31,"disease_id":"tomato_late_blight","disease_score":.21,
               "disease_method":"original_model","condition_unknown":False}
    monkeypatch.setattr(classifier,"predict",lambda *a,**k:{
        "rejected":True,"crop_review":True,"mode":"model","crop_method":"field_v3",
        "guidance_blocked":True,"quality_warnings":[],"crop_plan_candidates":[candidate]})
    r=client.post("/api/analyze",files={"image":("leaf.jpg",_jpeg(),"image/jpeg")},data={"weather_mode":"manual"})
    assert r.status_code==200,r.text
    x=r.json()
    assert x["diagnosis"]["rejected"] and x["recommendation"] is None
    assert x["primary_preview"]["provisional"] and x["primary_preview"]["diagnosis"]["original_rejected"]
    assert x["primary_preview"]["disease"]["id"]=="tomato_late_blight"
    assert x["primary_preview"]["simulation"]["treated"]
    assert "candidate-plans-details" not in client.get("/").text

def test_v6_tomato_veto_requires_both_heads_and_manual_remains(monkeypatch):
    from pathlib import Path
    from backend.main import classifier
    gate = classifier.crop_gate
    if gate is None or not getattr(gate, "v6", None):
        pytest.skip("Optional V6 verifier not installed")
    sample = Path("models/samples/tomato_late_blight__1.jpg")
    files = {"image": (sample.name, sample.read_bytes(), "image/jpeg")}
    data = {"weather_mode": "manual"}
    head, meta = gate.v6
    monkeypatch.setattr(gate, "v6", None)
    before = client.post("/api/analyze", files=files, data=data).json()["diagnosis"]
    assert before.get("crop") == "tomato" and not before.get("crop_review")
    # One independent head dissenting is insufficient to veto a tomato.
    zeros = np.zeros_like(head["W"])
    monkeypatch.setattr(gate, "v6", ({"W": zeros, "b": -30., "Wbio": zeros, "bbio": 30.}, meta))
    one = client.post("/api/analyze", files=files, data=data).json()["diagnosis"]
    assert one.get("crop") == "tomato" and not one.get("crop_review")
    # Independent corroboration triggers review and suppresses a false tomato plan.
    monkeypatch.setattr(gate, "v6", ({"W": zeros, "b": -30., "Wbio": zeros, "bbio": -30.}, meta))
    x = client.post("/api/analyze", files=files, data=data).json()
    assert x["diagnosis"]["crop_review"] and x["diagnosis"]["guidance_blocked"]
    assert not any(p["crop"] == "tomato" for p in x["diagnosis"].get("crop_plan_candidates", []))
    assert x["recommendation"] is None and x["simulation"] is None
    manual = client.post("/api/analyze", files=files, data={**data, "crop": "tomato"}).json()["diagnosis"]
    assert manual.get("crop") == "tomato" and manual["crop_method"] == "user_selected"

def test_v7_background_view_is_narrow_and_optional():
    """Background crop is only attempted on a clear blue, elongated plant scene."""
    from PIL import Image, ImageDraw
    from backend.crop_gate import _sky_leaf_view
    plain = Image.new("RGB", (440,440), (35,120,55))
    assert _sky_leaf_view(plain) is None
    sky = Image.new("RGB", (440,440), (65,145,205))
    ImageDraw.Draw(sky).rectangle((8,170,430,265),fill=(90,145,52))
    leaf = _sky_leaf_view(sky)
    assert leaf is not None and leaf.height < sky.height // 2
    from backend.main import classifier
    g=classifier.crop_gate
    if g is not None and getattr(g,"v7_foreground",None):
        assert client.get("/api/health").json()["crop_v7_foreground_loaded"]


def test_v10_is_explicit_and_preserves_default(monkeypatch):
    from pathlib import Path
    from backend.main import classifier
    gate = classifier.crop_gate
    if not getattr(gate, "v10_available", False):
        pytest.skip("V10 assets not installed")
    image = Path("models/samples/tomato_late_blight__1.jpg").read_bytes()
    seen = []
    original = gate.evaluate
    def evaluate(*args, **kwargs):
        seen.append(kwargs.get("allow_v10", False))
        return original(*args, **kwargs)
    monkeypatch.setattr(gate, "evaluate", evaluate)
    payload = {"weather_mode": "manual", "temp": "20", "humidity": "90", "rain_mm":"1"}
    def analyze(crop=""):
        r = client.post("/api/analyze", files={"image": ("leaf.jpg", image, "image/jpeg")},
                        data={**payload, "crop": crop})
        assert r.status_code == 200, r.text
        return r.json()
    default = analyze()
    assert seen and not any(seen)
    seen.clear()
    manually_selected = analyze("tomato")
    assert seen and not any(seen)
    seen.clear()
    opt_in = analyze("__v10__")
    assert any(seen)
    h = client.get("/api/health").json()
    assert h["crop_v10_available"] and h["crop_v10_loaded"] and not h["crop_v10_error"]
    assert opt_in["diagnosis"]["crop"] == "tomato"
    # Default and manually selected crop outputs must be identical after V10 is initialized.
    seen.clear()
    assert analyze() == default
    assert analyze("tomato") == manually_selected
    assert not any(seen)
    assert opt_in["diagnosis"]["disease_id"] == default["diagnosis"]["disease_id"]
    assert opt_in["simulation"] == default["simulation"]
    assert opt_in["recommendation"] == default["recommendation"]
    assert opt_in["primary_preview"] == default["primary_preview"]


def test_failed_v10_does_not_disable_v7(monkeypatch):
    from pathlib import Path
    from backend.main import classifier
    gate = classifier.crop_gate
    if not getattr(gate, "v10_available", False):
        pytest.skip("V10 assets not installed")
    def broken():
        raise ValueError("test V10 download failure")
    monkeypatch.setattr(gate, "ensure_v10", broken)
    p = Path("models/samples/tomato_late_blight__1.jpg")
    def analyze(crop):
        return client.post("/api/analyze", files={"image": (p.name, p.read_bytes(), "image/jpeg")},
                           data={"weather_mode": "manual", "crop": crop})
    assert analyze("__v10__").status_code == 400
    assert analyze("").status_code == 200
