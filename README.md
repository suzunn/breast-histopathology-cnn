# Breast histopathology patch classifier

A small CNN that classifies 50×50 px breast tissue patches as containing invasive ductal carcinoma (IDC) or not, with a Streamlit page for trying single images. Prototype prepared for TEKNOFEST in 2024.

**This is a learning project, not a medical device. Do not use it for diagnosis.**

## Data

Public "Breast Histopathology Images" dataset (`IDC_regular_ps50_idx5`): 50×50 px patches cut from whole-slide images, labelled IDC-negative (0) or IDC-positive (1). No images are included in this repo.

Download it and unpack it so that patches sit at `data/IDC_regular_ps50_idx5/<patient_id>/<0 or 1>/*.png`.

## Method

- Patches are resized to 50×50, converted to RGB and scaled to 0-1.
- Each class is split 80/20 into training and test sets.
- Two Keras models are compared: a baseline with one convolution layer, and a second model with two convolution layers (32 and 64 filters), max pooling and two dense layers.

## Results

Accuracy on the held-out 20% of patches:

| Model | Accuracy |
|---|---:|
| Baseline, 1 convolution layer, 15 epochs | 84.1% |
| **2 convolution layers, 5 epochs** | **86.4%** |

![Training curves of the second model](docs/accuracy_curve.png)

### How to read these numbers

- The split is by patch, not by patient, so patches from one patient can appear in both sets. Accuracy on unseen patients is probably lower.
- The classes are imbalanced, so accuracy alone says little. Recall on IDC-positive patches was not measured.
- The test set was also used as validation data while training the second model.

A next version should start with a patient-level split and report recall.

## Run it

Use Python 3.10 or 3.11.

```bash
pip install -r requirements.txt
jupyter lab notebooks/      # trains the model and writes app/kanser.h5
cd app
streamlit run app.py
```

The trained model (41 MB) is not in the repo, so run the notebook before starting the app.

## Structure

```
notebooks/idc_patch_classifier.ipynb   loading, training, evaluation
app/app.py                             Streamlit page for single images
```

## Stack

Python, TensorFlow/Keras, OpenCV, Streamlit

---

## Türkçe özet

50×50 piksellik meme dokusu görüntülerinde invaziv duktal karsinom olup olmadığını sınıflandıran küçük bir CNN ve Streamlit arayüzü. 2024'te TEKNOFEST için hazırlanan bir prototip. Test doğruluğu %86,4; ancak ayrım hasta bazında değil görüntü bazında yapıldığı için yeni hastalarda sonuç muhtemelen daha düşük olur. Tıbbi amaçla kullanılamaz.
