# Dataset Description

**Added by:** Afid Mostakim Ony

## What the data is
Hand-drawn images of two drawing types, used to tell people with Parkinson's disease apart from healthy people (tremor and shaky strokes show up in the drawing):

| Type | Task | Image size used in the project |
|------|------|--------------------------------|
| Spiral | Draw a spiral | 128 x 128 pixels |
| Wave | Draw a wave | 256 x 128 pixels |

Each image belongs to one of two classes:
- `healthy`
- `parkinson`

## Folder layout
The images are stored in `data.zip` in the repository. `ensure_data` in `common.py` unzips it into a `data/` folder when that folder is missing (`.gitignore` excludes the extracted `data/` folder).

```
data/
  spiral/
    training/
      healthy/*.png
      parkinson/*.png
    testing/
      healthy/*.png
      parkinson/*.png
  wave/
    training/ ...
    testing/ ...
```

## Dataset size (checked against `data.zip`)
| Type | Split | Healthy images | Parkinson images |
|------|-------|----------------|------------------|
| Spiral | training | 36 | 36 |
| Spiral | testing | 15 | 15 |
| Wave | training | 36 | 36 |
| Wave | testing | 15 | 15 |

**Total:** 204 images (102 spiral + 102 wave), balanced between `healthy` and `parkinson` in every split.

**Source of the dataset:** Parkinson's hand-drawn spiral and wave dataset (Kaggle) - <paste dataset name and link here>

## Subjects (people) and data leakage
The first 3 characters of each file name are the subject (person) ID, for example `V01`. One person contributes several drawings.

The provided `training` and `testing` folders are **not** separated by person:

| Type | Subjects in training | Subjects in testing | Subjects in both |
|------|----------------------|---------------------|------------------|
| Spiral | 16 | 14 | 14 |
| Wave | 16 | 13 | 13 |

Because the same person can appear on both sides, the plain test accuracy can be too optimistic (the model may partly recognize the person instead of the disease pattern). To avoid this, `train.py` also reports **subject-wise accuracy** using `GroupKFold`, which keeps all drawings of one person in the same fold. This subject-wise score is the more realistic result and is used as the main measure of performance.

## Notes
- The dataset is small (204 images), so models can overfit; results are checked on people the model has not seen.
- This is an educational demo, not a medical diagnosis tool.
