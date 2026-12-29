# V6 experimental tomato crop verifier

Separate test build, based on production V5 with the single-result UI. No additional dropdown.
This release does not retrain the tomato disease model. It adds independent visual-evidence
verification of tomato crop identity to the existing V5 crop route. A positive rescue needs
two matching heads. A negative veto requires both heads to disagree with V5 tomato;
it does not automatically promote a different crop.

## Previously unseen external photos

- 87 tomato photos (83 greenhouse plants, 4 iNaturalist observations): 70/87 correct, unchanged.
- 28 hard negative photos (24 black nightshade, 4 potato): 17 → 4 false tomato identifications.
- Actual FastAPI results exactly matched feature-based predictions for all 115 photos.
- 42 automated backend tests and frontend regression tests passed.
- Earlier V5C control: 179 → 178 accepted correct, 5 → 3 false tomato identifications.
- Older held-out control: 1575 → 1579 accepted correct.
- The test cohorts are limited and do not establish general field accuracy. Greenhouse
  images can be correlated. The wheat disease head, baseline disease models, and treatment logic
  are unchanged.

## Source attribution

Original training sources are listed in model-data-sources.md. See
v6-tomato-source-attributions.csv for the additional licensed sources and public attribution details.
Source names and test-only versus development splits are recorded in the model metadata.
No raw additional third-party or user-submitted photos are redistributed in the build.

## New source: farmers' actual photos in India

Independent crop-identity check on 336 screened, deduplicated expert-labelled images from
[Digital Green Crop Disease Expert Annotations](https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images)
(CC BY 4.0, Digital Green). Crop label used; disease labels were not evaluated here.

- 38 tomato photos: 35 correctly accepted in both V5 and V6.
- 298 other crop/eggplant control photos: false tomato acceptances, 43 → 23.
- Total correctly accepted supported crops: 220 in both versions.
- These were not used in fitting or tuning V6. Metrics are frozen-feature comparisons; the
  earlier 115-photo test was also verified through the full API.
