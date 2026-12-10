# Dataset Pipeline — How to Run

## Full pipeline (recommended, best accuracy):

```
Step 1: python dataset_pipeline/step1_download.py
Step 2: python dataset_pipeline/step2_augment.py
Step 3: python dataset_pipeline/step3_train.py
Step 4: python dataset_pipeline/step4_evaluate.py  (optional live test)
        python main.py                              (run full app)
```

## Quick pipeline (no internet, webcam only):

```
Step 2: python dataset_pipeline/step2_augment.py   (skips online, does webcam)
Step 3: python dataset_pipeline/step3_train.py
        python main.py
```

## What each step does:

| Step | Script | What it does | Time |
|------|--------|-------------|------|
| 1 | step1_download.py | Downloads free ASL landmark CSV from GitHub | ~10 sec |
| 2 | step2_augment.py  | Collects YOUR webcam samples + synthetic augmentation | ~20 min |
| 3 | step3_train.py    | Trains MLP + RF ensemble, saves model.pkl | ~2 min |
| 4 | step4_evaluate.py | Tests model live on your webcam | as long as you want |

## Files created:

```
dataset_pipeline/
  raw_data/
    kinivi_landmarks.csv     ← downloaded online data
    dataset_X.npy            ← processed features
    dataset_y.npy            ← labels
  augmented_data/
    webcam_hello.npy         ← your webcam samples
    webcam_yes.npy
    ... (one per gesture)
    augmented_X.npy          ← combined + augmented features
    augmented_y.npy          ← combined labels

ml_model/
  model.pkl                  ← trained model (auto-loaded by main.py)
```
