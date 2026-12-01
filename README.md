# Acute Lymphoblastic Leukemia Classifier

Flask web app with two image classifiers for blood-smear cells: one tells leukemic (ALL) from healthy (HEM) cells, the other predicts the ALL subtype (Benign, Early, Pre or Pro). I built it in my last year of high school (2023-2024) as a first end-to-end computer-vision project, from training to a working web interface.

![Upload and prediction](docs/images/upload-all.jpeg)

## How it works

```mermaid
flowchart LR
    U[Doctor uploads a cell image] --> R1["/upload"]
    U --> R2["/upload_diagnostico"]
    R1 --> S["Resize 100x100, flatten<br/>SVM (scikit-learn)"] --> O1[ALL or HEM]
    R2 --> K["Resize 224x224, VGG19 preprocessing<br/>Keras CNN"] --> O2[Benign / Early / Pre / Pro]
    O1 --> DB[("SQLite: patient, image, result")]
    O2 --> DB
```

1. **ALL vs. HEM** (`/upload`). Each image is resized to 100x100, flattened and classified by a scikit-learn SVM (`model_svm.py`).
2. **Subtype** (`/upload_diagnostico`). A Keras CNN on 224x224 inputs with VGG19 preprocessing predicts Benign, Early, Pre or Pro. The training code (transfer learning with VGG19, ResNet50 and ResNet101 feature extractors) is in `model.py`, `model2.py` and `modelo2_kaggle_2ds.py`.
3. **Records.** Each classification is stored with a patient name and the image path in SQLite through Flask-SQLAlchemy, with Alembic migrations.

Model write-ups (Spanish) are in [`documentation/`](documentation/) and the project notes in [Notion](https://blossom-rayon-fd7.notion.site/Tesis-leucemia-8c9f204848e64724a6d60bef59e76a95?pvs=74).

## Limits

The subtype model still confuses neighboring stages on held-out images, and no per-class metrics are stored in the repository yet. This is a learning project, not a diagnostic tool.

## Run it

```bash
git clone https://github.com/nicolasvargaszz/acute-lymphoblastic-leukemia-classifier.git
cd acute-lymphoblastic-leukemia-classifier
pip install -r requirements.txt
unrar x img_model.rar          # extracts img_model.pkl, the ALL vs. HEM model (tar -xf works on macOS)
export DEMO_PASSWORD=choose-one # the login screen is a demo, not access control
python app.py                   # http://localhost:5000
```

The subtype model `modelokaggle1.h5` is not included in the repository. Train it with the scripts above and save it with that name before starting the app.

## What I would do next

- Ship both trained models with the repo (or download them on first run) so a clean clone works.
- Replace the flattened-pixel SVM with the CNN features already used for subtypes.
- Add real sessions so the diagnosis pages require login, and report precision and recall per class.

## Tech

Python, Flask, TensorFlow/Keras, scikit-learn, scikit-image, SQLite, Flask-SQLAlchemy, Alembic.
