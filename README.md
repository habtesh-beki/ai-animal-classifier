# AI Animal Classifier

Upload an animal photo and get the predicted animal, a confidence score, the top five guesses and
a Grad-CAM heatmap. Built with PyTorch transfer learning and Streamlit, running locally on Fedora.

> **Status: work in progress.** The pipeline code is written but the model has **not been trained
> or evaluated yet**, and most of the code has not been run end to end. There are no accuracy
> results to report.

## Plan

- **Classes:** about 100 animals (list in [config.py](config.py)). Classes with too few photos
  are dropped, so the final number may differ.
- **Data:** CC0 and CC-BY photos from [iNaturalist](https://www.inaturalist.org), with the licence
  and attribution recorded per photo. Images are not stored in this repository.
- **Splits:** 70 / 15 / 15, grouped by photographer to prevent leakage, with duplicates removed.
- **Model:** ImageNet-pretrained CNN (EfficientNet-B0 by default; `src.compare` checks it against
  MobileNetV3, ResNet50 and ConvNeXt-Tiny). The head is trained first, then the last blocks are
  fine-tuned.
- **Rejection:** an ImageNet "is this an animal?" check plus a calibrated confidence threshold.
- **Hardware:** written to run on a CPU (developed on an Intel i5-10210U with 8 GB RAM).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run the pipeline

```bash
.venv/bin/python -m src.dataset collect    # photo metadata (resumable)
.venv/bin/python -m src.dataset download   # fetch and resize images
.venv/bin/python -m src.dataset split      # de-duplicate, split, plot distribution and samples
.venv/bin/python -m src.compare            # compare architectures
.venv/bin/python -m src.train --search     # train the head, then fine-tune
.venv/bin/python -m src.evaluate           # test metrics and confusion matrix
.venv/bin/python -m src.ood                # fit and test non-animal rejection
.venv/bin/python -m src.external_test      # images from outside the dataset
.venv/bin/streamlit run app.py
```

## Known limitations

- Only the trained classes can be named.
- Some classes are groups (Shark, Spider, Frog or Toad) rather than species.
- Community photos contain some label noise.
- Non-animal rejection is a heuristic and can fail.
- Not for safety decisions, such as judging whether a snake is dangerous.
