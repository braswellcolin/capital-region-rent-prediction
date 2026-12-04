# Rental Price Prediction

Colin Braswell  
MANE 4961 Engineering With Machine Learning

Predict monthly asking rent for single family homes around the Capital Region of New York using listing details, ZIP level housing statistics and interior photos. A pretrained CLIP network converts the photos to numbers. Eight kernel ridge models predict rent, and their estimates are averaged.

## Run from Windows Command Prompt

Use Python 3.12. Check it with `py -3.12 --version`. If it is not installed, run:

```cmd
winget install -e --id Python.Python.3.12
```

Close and reopen Command Prompt after installation. Open the folder containing this README and run:

```cmd
py -3.12 -m pip install -r requirements.txt
py -3.12 run_project.py
```

The script prints progress. Wait for `Finished`. No OpenAI account, API key, subscription, GPU, Anaconda or Spyder is needed. CLIP runs locally on the CPU. The full run can take several minutes or longer on a slower computer.

Every run clears `results` and recreates its contents. Keep anything you want to preserve outside that folder.

## Automatic Google Drive download

Public data ZIP: https://drive.google.com/file/d/1cPY_y96jgCnCfI2M5qh7jm_fhUFLGi66/view?usp=sharing

1. `run_project.py` calls `src/raw_clip.py`.
2. That code reads the public ZIP link and expected SHA256 checksum from `data/download.json`.
3. If source photos and CLIP weights are missing locally, `gdown` downloads the ZIP into `data/downloaded/sources.zip`. The code checks its checksum and extracts it under `data/downloaded`. No Google sign in is required for this public file.
4. `raw_clip.py` opens the JPG photos in `data/downloaded/data/photos`. It matches filenames such as `prop10_007_kitchen.jpg` to property IDs such as `prop10`.
5. ONNX Runtime loads the pretrained image encoder and text encoder from `data/downloaded/data/clip_weights`. The tokenizer converts the fixed written descriptions to tokens. CLIP processes all 1,827 photos for the final 150 homes, compares them with the descriptions, and builds the property photo summaries.
6. New photo vectors and scores are saved under `results`. The rent model uses those newly computed values, not saved image features supplied in the repository.

The downloaded ZIP also includes the original Word collection documents and raw research downloads. Those preserve the sources; they are not model inputs read during training. The selected housing research values are already included in `data/Housing research.xlsx` as described below.

Later runs reuse the downloaded source files, but compute CLIP features again. If `data/photos` and `data/clip_weights` already exist, those folders are used instead. If Google Drive blocks the automatic download, download the public ZIP manually and extract it into the project folder so those two paths exist, then run the same command.

## Data files and how they are imported

All paths are relative to the folder containing `run_project.py`.

| File | Contents and use |
|---|---|
| `data/rental_data.xlsx` | Original listing workbook. `pandas.read_excel` reads the Properties sheet containing IDs, rent, ZIP, bedrooms, bathrooms, living area, heating, cooling and garage. |
| `data/Housing research.xlsx` | Prepared HUD rent benchmarks, Zillow ZHVI home values, Zillow ZORI rents and GeoNames coordinates. `pandas.read_excel` reads ZIP research, and `workbook_data.py` joins its rows to listings by ZIP code. The bedroom count selects the HUD benchmark. Sources identifies the source websites. Raw research CSVs in the Drive ZIP are not automatically refreshed or parsed again. |
| `data/listing_text.csv` | The final 150 property IDs in evaluation order, with five description flags. Read with `pandas.read_csv` and joined by property ID. This selects the modeling cohort from the original workbook. |
| `data/amenities.csv` | The 38 prepared description keyword flags. Read with `pandas.read_csv` and matched by property ID. |
| `data/equipment.csv` | The 17 prepared listing equipment and amenity flags used by the final model. Read with `pandas.read_csv` and matched by property ID. |
| `data/clip/room_labels.csv` | ChatGPT reviewed room labels for all 1,827 photos from the final 150 homes. Used only to check room classification, not to train CLIP or predict rent. |
| `data/counties.json` | County boundaries for the listing location map. |
| `data/example_kitchen.jpeg` | The Property 10 kitchen image displayed in the report. |
| `data/download.json` | Public Google Drive ZIP link and checksum. |

The modeling dataset has 150 homes and 1,827 photos. The original listing workbook has 153 rows; `listing_text.csv` selects the final cohort. The text and amenity flags were prepared from the collected listing text. They are needed inputs, not outputs of an old model. Adding a new spreadsheet row alone is not enough to add a new home: the matching prepared flags and photos are also needed.

## Model and evaluation

The image and text encoders use frozen pretrained CLIP ViT-B/32 weights. Each photo produces 512 numbers. Room scores weight the interior summaries and the relevant appearance comparisons. All photo vectors, text comparison vectors and property photo summaries are rebuilt during each run.

The kernel compares homes using listing characteristics, housing research, location, photo summaries and description flags. Inner validation compares 24 combinations of starting rent, ridge penalty, adjustment type and description weight. The best eight predict separately, and their dollar estimates are averaged.

Rent evaluation uses five folds repeated with seeds 42, 127, 309, 2027 and 731. Each fold trains on 120 homes and tests on 30. Three inner folds select settings using only the training homes. A square footage linear regression is evaluated on the same splits. The training size experiment retains the same test homes while reducing training data, with ten subsets per smaller size. The one home example uses fixed settings because inner validation is not possible.

The established rent results are approximately $328 monthly MAE, $419 RMSE and R2 0.687. The square footage benchmark has approximately $434 MAE. Rebuilding image features can produce small numerical differences. The output files always report the measured results of the current run. Results describe a selected dataset after extensive experimentation.

Room classification is checked on all 1,827 available photos from the 150 modeling homes. This is agreement with ChatGPT reviewed labels, not independent expert verification. CLIP was not trained or tuned on those labels. The full check matched 1,646 of 1,827 labels (90.1%). The confusion matrix and metrics are regenerated from the photos.

## Code

| File | Purpose |
|---|---|
| `run_project.py` | Executes downloading, photo processing, model evaluation, the training size experiment and figures. |
| `src/raw_clip.py` | Downloads sources and computes CLIP features. |
| `src/clip_encoder.py` | Image preparation, text tokens and pretrained weight checks. |
| `src/workbook_data.py` | Loads and joins listing details, research and new photo features. |
| `src/model.py` | Builds the final kernels, fits ridge models and scores candidate settings. |
| `src/final_pipeline.py` | Cross validation, model saving and training size experiment. |
| `src/equipment_model.py` | Predicts from a saved final ensemble and compatible prepared inputs. |
| `src/report_figures.py` | Produces the report figures. Other figure scripts handle dataset charts and CLIP results. |

## Outputs in results

| File or folder | Contents |
|---|---|
| `predictions.csv` | Actual rent and final/baseline predictions by property, fold and repeat. |
| `individual_predictions.csv` | Eight separate rent estimates and selected settings. |
| `repeat_metrics.csv`, `summary_metrics.csv` | MAE, RMSE and R2. |
| `tuning.csv`, `full_fit_settings.csv`, `alpha_matched_settings.csv` | Validation errors and settings. |
| `equipment.joblib` | Trained final ensemble and reference data. |
| `learning_curve_predictions.csv`, `learning_curve_repeat_mae.csv` | Training size results. |
| `rebuilt_photo_features.npz` | Newly computed photo summaries used by the rent model. |
| `clip/` | Newly computed photo vectors, text comparison vectors and reference room labels. |
| `clip_processing.json` | Number of photos processed and encoder details. |
| `figures/`, `figure_inventory.csv` | Report plots, diagrams, the source kitchen image and room classification metrics. |

## Sources

Zillow listings: https://www.zillow.com/  
HUD: https://www.huduser.gov/portal/datasets/fmr/smallarea/index.html  
Zillow Research: https://www.zillow.com/research/data/  
GeoNames: https://download.geonames.org/export/zip/  
CLIP weights: https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523  
Download helper: https://github.com/wkentaro/gdown
