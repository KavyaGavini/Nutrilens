# PlateBrief

Open this folder in VS Code. PlateBrief recognizes a food photo inside the existing ExecuTorch Android demo. The app asks the user to confirm the label and enter a serving weight. Kotlin computes the estimate from the local nutrition catalog and passes the confirmed details to Llama for follow-up chat.

## Dataset and evaluation

The [MyFoodRepo Food Recognition Benchmark 2022](https://www.aicrowd.com/challenges/food-recognition-benchmark-2022) provides photographs contributed by users. The [publisher's rules](https://www.aicrowd.com/challenges/food-recognition-benchmark-2022/challenge_rules) list CC BY 4.0 for the data. PlateBrief uses the Kaggle v2.0 mirror registered in `data/sources.toml` and caches the archive locally. The pipeline reads photos directly from that archive.

The manifest retains photos where the annotations agree on one dish, groups closely related labels such as pizza toppings, and filters low-support labels. A coarse thumbnail fingerprint groups duplicates before splitting and drops groups with conflicting labels. It does not cover strongly edited variants, mixed plates, or independent phone-photo field performance. The held-out fold contains 2,474 photographs from the same source. The publisher's unlabelled test fold is excluded.

## Reproduce the food benchmark

Training used Apple MPS and Python with PyTorch 2.15.0, torchvision 0.29.2, and Pillow 13.0.0. Export used ExecuTorch 1.5.1 with PyTorch 2.14.0 and torchvision 0.29.0.

```sh
mkdir -p .cache
curl -fL 'https://www.kaggle.com/api/v1/datasets/download/awsaf49/food-recognition-2022-dataset' -o .cache/myfoodrepo.zip
python vision/prepare_myfoodrepo.py .cache/myfoodrepo.zip artifacts/myfoodrepo-dishes/folds.json --minimum 90
python vision/train.py .cache/myfoodrepo.zip artifacts/myfoodrepo-dishes/folds.json artifacts/myfoodrepo-dishes --epochs 4
python vision/ensemble.py .cache/myfoodrepo.zip artifacts/myfoodrepo-dishes/folds.json artifacts/myfoodrepo-dishes
```

Select checkpoints using validation macro-F1. The ensemble averages the two models' class probabilities. It qualifies for deployment consideration if it improves validation macro-F1 by at least two percentage points. Use `vision/export.py CHECKPOINT OUTPUT_DIRECTORY` in the export environment. Pass `--ensemble-with SECOND_CHECKPOINT` for the ensemble. Reports include the confusion matrices and macro-F1 for the fixed test fold.

## Android and local Llama

The existing app ID is `com.example.executorchllamademo`. The food model, labels and shape metadata go under `executorch-demo/app/src/main/assets/platebrief/`. Build with JDK 21 and the Android SDK using `./gradlew :app:assembleDebug` from `executorch-demo`. Updating an existing install requires a matching signing certificate.

The chat model uses Llama 3.2 1B weights with a fresh ExecuTorch 1.5.1 XNNPACK export, 8da4w linear layers, 4-bit embeddings and a 1,024-token context. Load `platebrief-llama.pte` and `platebrief-llama-tokenizer.model` under **Load local model** and select **Llama 3**. Keep both files together. The app's classifier handles photos, while Llama receives the confirmed dish and serving data as text. This release covers Android chat and food photos. Voice and WhatsApp are later stages.

To reproduce the Llama export, supply the authorized Llama 3.2 1B source checkpoint, parameters, and matching tokenizer at the paths in `models/llama-android.yaml`. In the Llama export environment, run `python -m executorch.extension.llm.export.export_llm --config models/llama-android.yaml`. Use its matching tokenizer as the model's companion file. The original Llama checkpoint is required to regenerate the export. The included export and tokenizer are sufficient to run chat on the phone.

### Release selection

EfficientNet-B0 is the Android classifier. On the 2,474-photo held-out split it scored 74.49% top-1, 96.52% top-5 and 71.19% macro-F1. The ensemble improved validation macro-F1 by 0.42 percentage points and approximately doubled the exported size. The Android catalog provides portion estimates for four of the classifier's 58 labels: apple pie, French fries, ice cream and pizza.

## Additional Food-101 dishes

The 66-class experiment appends hamburger, club sandwich, chicken curry, samosa,
sushi, ramen, tacos, and dumplings to the original label order. The manifest
keeps all MyFoodRepo splits fixed, uses 650 training and 100 validation images
per additional class from the official Food-101 training split, and keeps all
250 official test photos per added class for evaluation. It reads the existing
Food-101 images in place. See the [Food-101 dataset card and image terms](https://huggingface.co/datasets/ethz/food101#licensing-information).

```sh
python vision/expand_food101.py artifacts/myfoodrepo-dishes/folds.json /path/to/food-101 artifacts/food101-expansion/folds.json
python vision/train.py .cache/myfoodrepo.zip artifacts/food101-expansion/folds.json artifacts/food101-expansion --models efficientnet_b0 --epochs 2 --initialize-from artifacts/myfoodrepo-dishes/efficientnet_b0.pth
```

Use the fixed 2,474 original test photos to measure any change for the old
classes. Report the additional 2,000 Food-101 test photos separately, since
the two sets come from different sources.

The 66-class candidate scored 91.75% top-1 on the 2,000 new-class test
photos and 74.45% on the original 2,474 photos (74.49% before expansion).
Its ExecuTorch export matched the PyTorch top prediction on 330 held-out
photos sampled across all 66 categories. The Android app assets are under
`executorch-demo/app/src/main/assets/platebrief/`. The comparison and
export are under `artifacts/food101-expansion/`, while
`artifacts/release-food/` retains the original 58-class export.

## Regional food expansion

The 80-class experiment appends Indian dishes from the local NutriLens-V5
multicuisine archive and adds Food-101 classes for fish and chips, bread
pudding, Greek salad, and cheesecake. The same multicuisine archive adds a
second source for hamburger photographs. The existing 66-class splits and
label order stay fixed. Added images use the publisher's Food-101 test split
or a reserved part of the multicuisine validation manifest. A coarse thumbnail
fingerprint removes matches encountered among the additions, and excludes
additional burger images matching any original Food-101 burger fold.

```sh
python vision/expand_regional_foods.py artifacts/food101-expansion/folds.json /path/to/NutriLens-V5 artifacts/regional-expansion/folds.json
python vision/train.py .cache/myfoodrepo.zip artifacts/regional-expansion/folds.json artifacts/regional-expansion --models efficientnet_b0 --epochs 2 --initialize-from artifacts/food101-expansion/efficientnet_b0.pth
```

The local multicuisine image archive is used for this classroom experiment.
Its redistribution terms have not been verified. The benchmark measures
top-1 classification from single food photos; the score displayed for an
individual photo is not a measured accuracy rate.

The regional Android candidate blends the prior 66-class model into the
original classes using weight 0.25, selected on validation. The 14 additional
classes retain their probability mass from the expanded model. The regional
export lives under `artifacts/regional-expansion/export-blend/`.

```sh
python vision/regional_blend.py .cache/myfoodrepo.zip artifacts/regional-expansion artifacts/food101-expansion/efficientnet_b0.pth
python vision/export.py artifacts/regional-expansion/efficientnet_b0.pth artifacts/regional-expansion/export-blend --regional-previous artifacts/food101-expansion/efficientnet_b0.pth --regional-weight 0.25 --logit-atol 0.001
```

### Regional demo nutrition coverage

The Android build recognizes 80 categories. 63 of those categories have a
complete per-100 g record for calories, protein, carbohydrate, and fat.
Values come from the existing USDA catalog, UK CoFID 2021, or the Indian
Nutrient Databank. Generic categories use the representative preparation
named in their source field. Recipes and portions vary. After attaching a
photo, choose a numbered prediction or type a known dish to correct the
classification, then enter the serving weight in grams.

- [UK CoFID 2021](https://www.gov.uk/government/publications/composition-of-foods-integrated-dataset-cofid)
- [Indian Nutrient Databank](https://github.com/lindsayjaacks/Indian-Nutrient-Databank-INDB-)

### Six additional dishes

The next experiment appends chole bhature, dhokla, pakode, carrot cake,
pancakes, and omelette. The original 80 dish labels and photos keep their
existing split assignments. Local multicuisine photos supply the three
Indian classes. Food-101 supplies the other three. Dhokla and mixed
vegetable pakode use recipe estimates from the Indian Nutrient Databank;
carrot cake, pancakes, and omelette already have USDA catalog entries.
Chole bhature has image recognition coverage and still needs a recipe record.

```sh
python vision/expand_regional_foods.py artifacts/regional-expansion/folds.json /path/to/NutriLens-V5 artifacts/food86-expansion/folds.json --local-dishes chole_bhature dhokla pakode --food101-dishes carrot_cake pancakes omelette --skip-extra-burgers
python vision/train.py .cache/myfoodrepo.zip artifacts/food86-expansion/folds.json artifacts/food86-expansion --models efficientnet_b0 --epochs 1 --initialize-from artifacts/regional-expansion/efficientnet_b0.pth
```

The 86-class Android build uses a validation-selected blend with weight
0.75 for the earlier model on its original categories. The build estimates
nutrition for 68 of the 86 recognized categories. Test top-1 was 83.7%
overall on 6,764 photos and 83.7% on the original category set, compared
with 84.7% for the 80-class build on the same original photos.

### Portion analysis and assessment in Android chat

Confirm a food, then enter a measured weight such as `150 g`, or a
fraction of a known total such as `1/2 of 300 g`. The app calculates
the portion weight before applying the catalog's per-100 g values.
The photo supplies the dish prediction. The weight input comes from
the user.

Type `set targets 2000 kcal 75 g protein` with your own targets in place
of the example numbers. Type `save` after estimating a portion, then
`assessment` to compare today's saved energy and protein with those
targets. Type `clear targets` to remove the locally stored goals.

### Nutrition dashboard and profile

Open **Nutrition** from the chat toolbar. **Overview** shows today’s logged
nutrients, progress toward saved energy and protein targets, and seven days
of energy totals. **Meal history** lists saved meals with timestamps and
nutrition breakdowns and asks for confirmation before removing a meal.
**Profile** saves an optional display name and user-entered targets on the
device. It uses the same target settings as the chat assessment.

After confirming masala dosa, dhokla, samosa, idli, or chapati, the app also
accepts a count or a fraction of a reference serving. It shows the source
and approximate grams, then waits for `use estimate` or an entered weight.
The Indian Nutrient Databank weight equivalents are rounded from the ratio
of energy per reported unit to energy per 100 g. The samosa reference is
the 35 g example in the UK Food Portion Sizes Photographic Atlas, G13E.
The app uses the user's count and a reference weight for this feature.

Profile also supports optional daily carbohydrate and fat targets in grams.
Overview displays the logged totals and progress for all configured targets.
Chat can set all four with the format
`set targets 2000 kcal 75 g protein 250 g carbs 70 g fat`; those values are
examples. The original two-target command still works and keeps any saved
carbohydrate and fat targets.
