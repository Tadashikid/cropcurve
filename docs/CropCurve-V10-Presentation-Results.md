# CropCurve V10: crop identification improvements
**December 29, 2026, 12:41 IST. Experimental local version; V7 remains deployed.**

## What changed
- DINOv2-small vision backbone (Apache 2.0): first ten transformer blocks frozen and cached using quantized ONNX, final two blocks actually fine-tuned using labelled crop images. A learned patch-attention pooling layer helps concentrate on crop features.
- Training-only augmentation simulates varied lighting, blur, orientation and partial patch visibility; no user-submitted photo was used to train or select the model.
- Source-separated data: 1,337 sampled training views, 501 development photos, 225 previously evaluated regression photos. Trained for three completed epochs on cloud CPU after Google Colab could not allocate a GPU.
- V10 selectively combines its crop identity scores with the existing V7 detector when V7 is uncertain. It never changes disease model weights or manual-crop diagnosis.

## Training progress
| Epoch | Four-crop macro recall on development |
|---|---:|
| 1 | 48.2% |
| 2 | 70.1% |
| 3 | 77.3% |

**Development route comparison:** 329/376 → 334/376 correct. Route fixed before blind evaluation.

## Independent blind field comparison
381 photos from new data sources/photographers, six near-duplicate exclusions; 375 retained (278 priority crops and 97 other/unsupported controls).

| Crop | V7 | V10 |
|---|---:|---:|
| Maize | 110/110 (100.0%) | 110/110 (100.0%) |
| Rice | 50/55 (90.9%) | 52/55 (94.5%) |
| Tomato | 67/67 (100.0%) | 67/67 (100.0%) |
| Wheat | 46/46 (100.0%) | 46/46 (100.0%) |

**Overall priority crop top-1: 273/278 (98.20%) → 275/278 (98.92%).** Two rice errors fixed, zero new priority crop errors, no extra errors on other crop controls.
After pruning similar fresh photos, 241/246 → 243/246. The gain remains two corrections.

## Independent wheat stress test
A separate preselected stress cohort was held out from all V10 training and model selection, including isolated narrow wheat leaves and mature wheat plants. One near-duplicate was excluded; 65 retained.

| Wheat cohort | V7 | V10 |
|---|---:|---:|
| Isolated narrow leaves (Yellow Rust 19, controlled backgrounds) | 8/40 (20.0%) | 33/40 (82.5%) |
| Mature wheat / field views (new iNaturalist photographers) | 25/25 (100.0%) | 25/25 (100.0%) |
| **Stress cohort overall** | **33/65 (50.8%)** | **58/65 (89.2%)** |

**All retained priority crop photos across main and stress sets:** 306/343 (89.2%) → 333/343 (97.1%): 27 corrected images, no newly incorrect priority crop classifications. Across all retained wheat photos (field + isolated + mature), 79/111 (71.2%) → 104/111 (93.7%). The biggest gain is the isolated-leaf wheat cohort; it is an additional stress benchmark, not a general field accuracy claim. After more aggressive within-source similarity pruning, the stress set improved 26/38 → 35/38; all priority photos improved 267/284 (94.0%) → 278/284 (97.9%), 11 corrections and zero losses. This confirms the gain is not merely from repeated similar views.

## Other crops and limitations
- Other supported crop controls (apple, blueberry, cherry, grape, peach, pepper, raspberry, soybean, squash, strawberry): 57/59 → 57/59 correct; no regressions on this test.
- Unsupported sorghum/barley controls: baseline and routed V10 each misidentified 38 as priority crops. This remains an open-set problem; the standalone fine-tuned model did recognize 25/38 unsupported plants but was less accurate on priority crops.
- V10 did not meet the predeclared conservative production-release criterion of at least five net corrections. The independently prespecified stress benchmark nevertheless showed a large wheat improvement. It is an experimental local test build, not a claim of universally higher field accuracy. Diagnosis and treatment recommendations must remain conditional on correct crop/disease identification.

## One-minute presentation statement
We improved the automatic crop-identification pipeline by adapting the final two layers of a pretrained DINOv2 vision transformer to diverse labelled crop photographs. The new model operates as a selective verifier for V7, preserving its strong predictions. On 278 new primary field photos, crop recognition rose from 98.2% to 98.9%, correcting two additional rice photos without introducing any new crop errors. More importantly, a separate 65-image wheat stress set improved from 50.8% to 89.2%; the combined new priority-crop benchmark improved from 89.2% to 97.1%, recovering 27 errors with no regressions. The largest gain was on isolated narrow wheat leaves, rather than typical whole-plant images. The disease prediction and weather-driven treatment components were unchanged. These dataset-specific results show meaningful improvement for difficult wheat inputs, while further field testing and unsupported-plant rejection remain future work.

## Software verification
43 backend tests and frontend upload/threshold tests passed. Actual ONNX/API checks reproduced the two rice corrections and three wheat corrections; manual rice disease output and original disease logits were unchanged. Live V7 health was HTTP 200 with all existing model assets loaded at 12:40 IST. No live or GitHub edits.
