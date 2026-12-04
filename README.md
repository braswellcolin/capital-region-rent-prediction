# Rental Price Prediction

Colin Braswell
MANE 4961 Engineering With Machine Learning

This project predicts monthly rent for homes around the Capital Region of New York. It combines listing details, local housing market data and CLIP photo features using eight kernel ridge regression models. Their predictions are averaged.

## Run from Command Prompt

Install Python 3.12 with the Python launcher enabled. You can keep other Python versions installed. Open Command Prompt in this project folder. Confirm Python 3.12 is available with `py -3.12 --version`.

If Python 3.12 is not installed, run this Windows command first, then close and reopen Command Prompt:

```cmd
winget install -e --id Python.Python.3.12
```

Install the required packages once:

```cmd
py -3.12 -m pip install -r requirements.txt
```

Run the project:

```cmd
py -3.12 run_project.py
```

On the first run, the script automatically downloads the large data ZIP from Google Drive and extracts it into `data/downloaded`. You do not need to download or unzip it yourself. Later runs reuse the downloaded data but run CLIP again. If the original photos and weights are already present under `data`, the download is skipped.

The code prints brief progress, trains and tests the model, runs the training size experiment and saves all report figures in results. Wait for the final Finished message. The complete run can take several minutes or longer on a slow CPU. CLIP progress is printed during photo processing.

Use the commands above to select Python 3.12 explicitly. These package versions were tested with Python 3.12. Using Python 3.14 can cause slow source builds or installation failures. Python 3.12 installs the available ready made packages instead. No Anaconda, Spyder, VS Code or OpenAI account is required.

## Files

`run_project.py` runs training, evaluation and plotting in order.

`src` contains the model, data loading and plotting code.

`data` contains the prepared data needed to reproduce the results. The original listing workbook has 153 rows. The saved modeling IDs select the final 150 homes and their 1,827 interior photos.

`results` receives predictions, metrics, tuning records, the saved final model and figures. Every run first deletes all existing contents of results, then generates new outputs. Keep anything you want to preserve outside that folder. Input data files are not changed.

Large raw materials are separate from the small prepared dataset. Supplementary raw data.zip contains the original photos, Word documents, CLIP model weights and research downloads. The run downloads this archive when the photos and model weights are missing, then processes the photographs with CLIP before training. Adding new properties still requires preparing matching listing features first.

## Data files and locations

All paths below are relative to the folder containing run_project.py. The run reads these listing and research files, then rebuilds the photo features from the original photographs and pretrained CLIP weights.

| Location and file | Purpose | Required for the normal run |
|---|---|---|
| `data/rental_data.xlsx` | Original listing details and monthly asking rents. The Properties sheet contains property IDs, ZIP codes, bedrooms, bathrooms, area, heating, cooling, garage and listing links. | Yes |
| `data/Housing research.xlsx` | ZIP research sheet contains HUD rent benchmarks, Zillow home values and rents, and geographic coordinates. The Sources sheet identifies the research sources. | Yes |
| `data/Feature archive.xlsx` | Prepared features and the final 150 property IDs in their original training order. Photo and text scores supplies property IDs and text flags. Amenities and Equipment and Census supply prepared listing features. The saved photo values, Appearance, mean photo vector and inside photo vector are replaced in memory with newly computed CLIP features during the run. Assessments supports loading the historical feature table; not every archived feature is used by the final predictor. | Yes |
| `data/clip/per_photo.npz` | Saved CLIP image vectors and phrase similarities for individual photographs. Historical photo vectors. Only reviewed photos absent from the raw archive retain these vectors in the historical room accuracy audit. Model photo features are rebuilt from source photos. | Yes, for figures |
| `data/clip/prompt_vectors.npz` | Archived text comparison vectors and names; the run regenerates these from the text encoder. | Yes, for figures |
| `data/clip/photo_manifest.csv` | Links photo IDs to reviewed room labels and original or labeled filenames. | Yes, for figures |
| `data/clip/review_test_labels.csv` | The 684 reviewed test photo labels from 57 properties, plus the earlier local classifier predictions. Used to check CLIP room classification on the same photos. | Yes, for figures |
| `data/counties.json` | Geographic county boundaries used to draw the listing map. | Yes, for the map |
| `data/example_kitchen.jpeg` | The Property 10 kitchen photograph shown in the report. | Yes, for the example figure |

The frozen photo files include some earlier properties outside the final 150. The loader uses the final IDs from Feature archive.xlsx, so those extra properties are not added to rent model training. Property IDs connect the listing rows with all saved features. ZIP codes connect listing rows with housing research. Keep both identifiers unchanged.

## Supplementary source data

The working project has these folders under data. The submission downloads them from the public ZIP link, or they can be extracted manually from Supplementary raw data.zip.

| Folder or file | Purpose |
|---|---|
| `data/photos/` | Original extracted listing photos. Filenames such as `prop100_001_kitchen.jpg` identify the property, photo number and reviewed room. Needed if processing the original images again. |
| `data/raw_listing_documents/props1.docx` through `props11.docx` | Original Word batches containing copied listing text, screenshots and photographs. These document how the dataset was collected. |
| `data/clip_weights/vision_model_quantized.onnx` | The saved pretrained CLIP image encoder. |
| `data/clip_weights/text_model_quantized.onnx` | The saved pretrained CLIP text encoder. |
| `data/clip_weights/tokenizer.json` | Converts written phrases into the numerical tokens used by the CLIP text encoder. |
| `data/clip_weights/preprocessor_config.json` | Image preparation settings for the pretrained encoder. |
| `data/external_research/HUD2026.xlsx` | Downloaded HUD source rent benchmarks. |
| `data/external_research/ZHVI.csv` | Downloaded Zillow home value data. |
| `data/external_research/ZORI.csv` | Downloaded Zillow rent index data. |
| `data/external_research/GeoNames_US.zip` | Downloaded postal coordinate data. |

The run uses the selected research values from the workbook and rebuilds the photo features. Raw research downloads and Word documents are included for provenance. New listings need the same photo and listing features prepared before prediction or retraining; adding a spreadsheet row alone is not enough.

## Method and results

The model uses five folds repeated with random seeds 42, 127, 309, 2027 and 731. Each fold uses 120 training homes and 30 test homes. Three inner folds choose eight configurations using only the training homes. The selected models can use different ridge penalties, starting rents and description weights. Predictions are converted to dollars before averaging.

The final model achieved MAE $327.72 per month, RMSE $419.42 and R2 0.687. The square footage benchmark achieved MAE $434.41, RMSE $558.35 and R2 0.446. Results describe the selected dataset after extensive experimentation. See the methods notes for selection history and limitations.

The training size experiment keeps the same test homes at each size. Each smaller size uses ten random training subsets per fold. The one home example uses fixed settings because it cannot use inner validation.

## Main outputs

`predictions.csv` contains property IDs, actual rents and predictions for each fold and repeat.

`individual_predictions.csv` contains the eight separate model estimates and settings.

`repeat_metrics.csv` and `summary_metrics.csv` contain MAE, RMSE and R2.

`tuning.csv` and `full_fit_settings.csv` contain candidate errors and the selected final settings.

`equipment.joblib` stores the final trained model and its reference data.

`learning_curve_predictions.csv` and `learning_curve_repeat_mae.csv` contain the training size experiment.

`figures` contains every report figure, including the source kitchen photo, diagrams and extra diagnostics. `figure_inventory.csv` lists the images.

## Data sources

Zillow listings: https://www.zillow.com/

HUD rent benchmarks: https://www.huduser.gov/portal/datasets/fmr/smallarea/index.html

Zillow housing research: https://www.zillow.com/research/data/

GeoNames coordinates: https://download.geonames.org/export/zip/

CLIP checkpoint: https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523

The research workbook includes source links. Room labels were assigned using ChatGPT and were not independently verified by experts.



## Download and CLIP processing

The public ZIP link is stored in `data/download.json`. Public data archive: https://drive.google.com/file/d/1cPY_y96jgCnCfI2M5qh7jm_fhUFLGi66/view?usp=sharing The checksum identifies the original archive. No Google or OpenAI sign in is needed for a public download. If Drive blocks automated downloads or reaches its quota, download the ZIP in a browser and extract it into this project folder so `data/photos` and `data/clip_weights` exist, then run the same command again.

`py -3.12 run_project.py` clears results, downloads missing sources, processes the photos with the frozen pretrained CLIP image and text encoders on the CPU, rebuilds the property photo summaries, trains and cross validates the rent model, and creates the figures. CLIP is used for inference; it is not trained again. No GPU or OpenAI subscription is required.

Automatic downloads are kept in `data/downloaded`. Existing `data/photos` and `data/clip_weights` are used when available. The archive is downloaded once; CLIP photo features are rebuilt on every run. Original Excel files and archived feature files are not overwritten.

`results/rebuilt_photo_features.npz` contains the newly computed property vectors and scores actually used for rent prediction. `results/clip` contains the photo and prompt vectors used for the figures. `results/clip_processing.json` records the processing counts. Some historical reviewed photos are no longer in the raw archive; their saved vectors are retained only for the historical room accuracy audit. All photos used by the final 150 home rent model are processed again.

Download helper: https://github.com/wkentaro/gdown

The historical archived feature run gave MAE $327.72. Local verification rebuilding features from the supplied raw photos gave MAE $327.83, which also rounds to $328. Small differences can occur when regenerating quantized image features or using revised source images. Outputs always report the newly measured results.
