"""CropCurve API.

Run from the project root:
    uvicorn backend.main:app --reload --port 8000
Then open http://localhost:8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, data_store, vision_fallback
from .classifier import Classifier, ImageError
from .recommend import recommend
from .simulation import DiseaseParams, Treatment, growth_rate, risk_level, run_scenarios
from .weather import WeatherError, live_weather, manual_days

log = logging.getLogger("uvicorn.error")
classifier = Classifier()

Extent = Literal["few", "several", "widespread"]


def _startup_checks():
    for w in data_store.check_consistency(classifier.classes if classifier.loaded else None):
        log.warning("Data check: %s", w)
    if not classifier.loaded:
        log.warning("No trained model found at %s. Running in DEMO MODE. %s",
                    config.MODEL_PATH, classifier.load_error or "")
    if not config.OPENWEATHER_API_KEY:
        log.warning("OPENWEATHER_API_KEY not set. Live weather disabled; manual weather only.")


@asynccontextmanager
async def lifespan(_app):
    _startup_checks()
    yield


app = FastAPI(title="CropCurve API", version="0.1.0", lifespan=lifespan)


def build_forecast(disease_id: str, extent: str, weather: dict) -> dict:
    """Disease + weather -> recommendation + simulated curves. Shared by /analyze and /simulate.
    `simulation` is None for healthy leaves and for diseases without forecast parameters yet."""
    disease = data_store.get_disease(disease_id)
    days = weather["days"]

    sim, risk = None, "unknown"
    params = DiseaseParams.from_row(disease) if disease["has_forecast"] else None
    if params:
        risk = risk_level(growth_rate(params, days[0]["temp"], days[0]["humidity"], days[0].get("rain_mm", 0)))
    rec = recommend(disease_id, extent, risk, days)
    if params:
        treatment = Treatment.from_product(rec["primary"]) if rec["primary"] else None
        sim = run_scenarios(params, days, config.EXTENT_SEVERITY[extent], treatment,
                            max_delay=config.MAX_SPRAY_DELAY)

    return {
        "disease": {
            **data_store.summary(disease),
            "pathogen": disease["pathogen"], "symptoms": disease["symptoms"],
            "favoured_by": disease["favoured_by"],
        },
        "extent": extent,
        "recommendation": rec,
        "simulation": sim,
    }


def build_candidate_plans(candidates: list[dict], extent: str, weather: dict | None) -> list[dict]:
    """Hypothetical crop-by-crop plans; never turn uncertainty into spray advice."""
    plans = []
    for candidate in candidates:
        if candidate["crop_score"] <= config.CROP_PLAN_THRESHOLD:
            continue
        plan = {**candidate, "provisional": True, "disease": None, "simulation": None,
                "care_if_confirmed": None, "recommendation": None}
        did = candidate.get("disease_id")
        disease = data_store.diseases().get(did) if did else None
        if disease is not None and did.split("_")[0] == candidate["crop"]:
            plan["disease"] = {**data_store.summary(disease), "pathogen": disease["pathogen"],
                               "symptoms": disease["symptoms"], "favoured_by": disease["favoured_by"]}
            plan["care_if_confirmed"] = disease["cultural_practices"]
            if weather and disease["has_forecast"]:
                plan["simulation"] = run_scenarios(
                    DiseaseParams.from_row(disease), weather["days"],
                    config.EXTENT_SEVERITY[extent], None, max_delay=0)
        plans.append(plan)
    return plans


def primary_preview_for(candidate: dict, diagnosis: dict, extent: str, weather: dict | None) -> dict | None:
    """Full existing weather/treatment scenario, explicitly conditional on a plausible diagnosis."""
    if not weather or diagnosis.get("mode") != "model":
        return None
    if diagnosis.get("crop_method") != "user_selected" and candidate.get("crop_score", 0) <= config.CROP_PLAN_THRESHOLD:
        return None
    did = candidate.get("disease_id")
    if not did or did not in data_store.diseases():
        return None
    if did.split("_")[0] != candidate.get("crop"):
        return None
    preview = build_forecast(did, extent, weather)
    # A crop-review rejection remains a rejection in the API. For the conditional
    # main result only, reflect the strongest supported candidate without asserting certainty.
    display = dict(diagnosis)
    if diagnosis.get("rejected"):
        score = candidate.get("disease_score") or 0
        display.update(rejected=False, original_rejected=True, crop=candidate["crop"],
                       crop_score=candidate["crop_score"], disease_id=did,
                       disease_method=candidate.get("disease_method"), confidence=score,
                       top=[{"disease_id": did, "confidence": score}], low_confidence=True,
                       guidance_blocked=True, crop_needs_confirmation=True)
    preview["diagnosis"] = display
    preview["provisional"] = True
    return preview


async def resolve_weather(mode, lat, lon, city, temp, humidity, rain_mm) -> dict:
    horizon = config.FORECAST_DAYS
    warning = None
    if mode == "auto":
        try:
            return await live_weather(lat, lon, city, horizon)
        except WeatherError as e:
            warning = f"{e} Using manual weather instead."
    t = temp if temp is not None else config.MANUAL_DEFAULTS["temp"]
    h = humidity if humidity is not None else config.MANUAL_DEFAULTS["humidity"]
    r = rain_mm if rain_mm is not None else config.MANUAL_DEFAULTS["rain_mm"]
    return {"source": "manual", "location": None, "days": manual_days(t, h, r, horizon),
            "live_days": 0, "warning": warning}


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": classifier.loaded,
        "model_error": classifier.load_error,
        "n_classes": len(classifier.classes),
        "crops": classifier.crops,
        "crop_model_loaded": classifier.crop_head is not None,
        "crop_v3_loaded": classifier.crop_gate is not None,
        "crop_v3_error": classifier.crop_gate_error,
        "crop_plan_threshold": config.CROP_PLAN_THRESHOLD,
        "crop_v10_available": bool(classifier.crop_gate and getattr(classifier.crop_gate, "v10_available", False)),
        "crop_v10_loaded": bool(classifier.crop_gate and getattr(classifier.crop_gate, "v10", None)),
        "crop_v10_error": getattr(classifier.crop_gate, "v10_error", None),
        "crop_v7_foreground_loaded": bool(classifier.crop_gate and getattr(classifier.crop_gate, "v7_foreground", None)),
        "crop_v6_loaded": bool(classifier.crop_gate and getattr(classifier.crop_gate, "v6", None)),
        "crop_v5_loaded": bool(classifier.crop_gate and getattr(classifier.crop_gate, "v5", None)),
        "crop_v5_targets": classifier.crop_gate.v5[1]["targets"] if classifier.crop_gate and getattr(classifier.crop_gate, "v5", None) else [],
        "disease_v4_loaded": classifier.disease_gate is not None,
        "disease_v4_crops": classifier.disease_gate.enabled if classifier.disease_gate is not None else [],
        "disease_v4_error": classifier.disease_gate_error,
        "vision_fallback_available": vision_fallback.available(),
        "field_crops": classifier.crop_head["field_crops"] if classifier.crop_head else [],
        "crop_model_error": classifier.crop_model_error,
        "weather_key_configured": bool(config.OPENWEATHER_API_KEY),
        "forecast_days": config.FORECAST_DAYS,
        "max_spray_delay": config.MAX_SPRAY_DELAY,
    }


@app.get("/api/diseases")
def list_diseases():
    return [data_store.summary(d) for d in data_store.diseases().values()]


@app.get("/api/samples")
def list_samples():
    """Reference leaf photos written by ml/train.py into models/samples/ (named <disease_id>__<n>.jpg)."""
    out = []
    if config.SAMPLES_DIR.is_dir():
        for f in sorted(config.SAMPLES_DIR.iterdir()):
            if f.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            did = f.stem.split("__")[0]
            d = data_store.diseases().get(did)
            if d:
                out.append({"url": f"/samples/{f.name}", "file": f.name, **data_store.summary(d)})
    return out


@app.post("/api/analyze")
async def analyze(
    image: UploadFile = File(...),
    crop: str = Form(""),
    vision_consent: bool = Form(False),
    extent: Extent = Form("few"),
    weather_mode: Literal["auto", "manual"] = Form("auto"),
    lat: float | None = Form(None),
    lon: float | None = Form(None),
    city: str | None = Form(None),
    temp: float | None = Form(None),
    humidity: float | None = Form(None),
    rain_mm: float | None = Form(None),
):
    data = await image.read()
    if not data:
        raise HTTPException(400, "No photo received. Choose a photo of the affected leaf.")
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The photo is larger than 10 MB. Use a smaller photo.")
    try:
        diagnosis = classifier.predict(data, image.filename or "", crop.strip().lower() or None)
    except ImageError as e:
        raise HTTPException(400, str(e))

    if diagnosis.get("rejected"):
        if vision_consent and diagnosis.get("crop_review") and vision_fallback.available():
            suggestion = await vision_fallback.suggest(data, classifier.crops)
            if suggestion:
                diagnosis["suggested_crop"] = suggestion
        candidates = diagnosis.get("crop_plan_candidates", [])
        # A rejected non-plant or unknown condition never gets a treatment plan.
        # An ambiguous but plausible crop can show a conditional scenario.
        weather = None
        if any(c.get("disease_id") in data_store.diseases() and
               c["crop_score"] > config.CROP_PLAN_THRESHOLD for c in candidates):
            weather = await resolve_weather(weather_mode, lat, lon, (city or "").strip() or None, temp, humidity, rain_mm)
        plans = build_candidate_plans(candidates, extent, weather)
        preview = None
        if diagnosis.get("crop_review") and plans:
            # Use only the highest-scoring supported crop. Never silently skip
            # an unknown condition to act on a less likely alternative.
            preview = primary_preview_for(plans[0], diagnosis, extent, weather)
        return {"diagnosis": diagnosis, "weather": weather, "disease": None, "extent": extent,
                "recommendation": None, "simulation": None,
                "candidate_plans": plans, "primary_preview": preview}

    weather = await resolve_weather(weather_mode, lat, lon, (city or "").strip() or None, temp, humidity, rain_mm)
    preview = None
    # A manually selected crop is not an automatic confidence estimate.
    below_threshold = (diagnosis.get("crop_method") != "user_selected" and
                       diagnosis.get("crop_score", 0) <= config.CROP_PLAN_THRESHOLD)
    if below_threshold:
        diagnosis["guidance_blocked"] = True
        diagnosis["crop_needs_confirmation"] = True
    try:
        if diagnosis["guidance_blocked"]:
            disease = data_store.get_disease(diagnosis["disease_id"])
            forecast = {"disease": {**data_store.summary(disease), "pathogen": disease["pathogen"],
                        "symptoms": disease["symptoms"], "favoured_by": disease["favoured_by"]},
                        "extent": extent, "recommendation": None, "simulation": None}
            preview = primary_preview_for(diagnosis, diagnosis, extent, weather)
        else:
            forecast = build_forecast(diagnosis["disease_id"], extent, weather)
    except KeyError as e:
        raise HTTPException(500, f"Diagnosis returned a disease with no parameter data: {e}")
    return {"diagnosis": diagnosis, "weather": weather, **forecast,
            "candidate_plans": build_candidate_plans(diagnosis.get("crop_plan_candidates", []), extent, weather),
            "primary_preview": preview}


class WeatherDay(BaseModel):
    date: str
    temp: float
    humidity: float
    rain_mm: float = 0.0
    temp_max: float | None = None
    extrapolated: bool = False


class SimulateRequest(BaseModel):
    disease_id: str
    extent: Extent = "few"
    weather_days: list[WeatherDay] = Field(min_length=2)


@app.post("/api/simulate")
def simulate(req: SimulateRequest):
    """Re-run the forecast for another disease (e.g. the farmer picks the second guess)
    without re-uploading the photo."""
    try:
        weather = {"days": [d.model_dump() for d in req.weather_days]}
        return build_forecast(req.disease_id, req.extent, weather)
    except KeyError as e:
        raise HTTPException(404, str(e))


# Sample leaf photos and the frontend (mounted last so /api routes win)
config.SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/samples", StaticFiles(directory=config.SAMPLES_DIR), name="samples")
app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
