# V7 crop identification: narrow foreground correction (experimental)

## What changed
The original V5/V6 crop detector sees the full photo first. When a cereal prediction
is ambiguous and a distinctive blue background covers at least 40% of the image,
the app tries a second, automatically isolated elongated plant region. It switches
crop only when:
- The alternate crop already had more than 15% on the original crop model.
- The existing crop model on the foreground view agrees.
- Three separately fitted crop heads (joint, BioCLIP, MobileNet+CLIP) corroborate
  the same alternate crop with at least 80% model score.
- The original crop was not a confidently different crop or an obviously nonplant photo.

No image crop is required from the user. Disease inference uses the original photo
and existing disease model exactly as manual crop selection does. The V6 tomato
verifier and V5/V4 prior routes remain installed. No UI change, no additional dropdown.
The full-image V7 cereal reranker is **disabled**: it corrected one and lost one
on the separate fresh cereal test. Do not mistake it for a general accuracy gain.

## Verified exact example (local API)
The user's screenshot leaf was held separate from model training. The V6 baseline
automatically selected maize, northern leaf blight (4.48% disease score). V7 automatic
selected wheat, yellow rust (41.47% disease score), matching V7 manual wheat selection
exactly. The primary conditional forecast and treatment preview were present.
This does not establish the field pathology ground truth of the screenshot.

## Validation limits
Training used 5,330 older and new examples (including 172 augmented cereal
photographs from development only). Source-balanced head fitting used 1,855
development validation rows. A separate 415-photo test included 268 cereal photos
(wheat 165, rice 63, maize 40), 52 other supported-crop photos and 95 look-alike
grass photos. V6 and the disabled full-image reranker both identified 260/268
cereals correctly at top-1. This benchmark does not establish overall field
accuracy and does not imply disease accuracy.

None of those 415 raw photos met the narrow dominant-sky foreground trigger;
therefore their existing results are preserved, but the trigger's field accuracy
has not been established. In a separate 48-image synthetic sky-padding stress
check, the narrow rule corrected one supported wheat image and changed no
correct supported image to an incorrect label. It also changed an already
incorrect rice guess on an unsupported oat into wheat: unsupported-grass
rejection remains imperfect. Synthetic padding is a stress test, not a
natural field evaluation. Further independent naturally photographed, dominant-sky
images are needed before claiming broad reliability.

## Sources
Additional licensed crop-only development and evaluation data (no user photos
included): Digital Green Crop Disease Expert Annotations, CC BY 4.0;
InriaXagriscienceFM/wheatphenology (Kushwah, 2026, doi:10.17632/8335wpvd7r.1);
PaddyNet original photographs (Siddique et al., 2023, doi:10.17632/ksz57tk5vc.2);
Long et al. wheat disease realistic-growth leaf dataset, CC BY 4.0;
Field Rice Disease and Pest Dataset (Zhu, 2026, doi:10.6084/M9.FIGSHARE.33717316;
Zhu et al., 2025, Lightweight State-Space YOLO for Field Rice Disease and Pest
Detection: Statistical Evaluation, Robustness Analysis, and Edge-NPU Deployment);
iNaturalist CC BY, CC BY-SA and CC0 observations. See v7-field-attributions.csv.
Raw additional photos are not redistributed.
