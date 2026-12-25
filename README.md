# Fracture and Pneumonia Detection

Two custom CNNs (one per task) for X-ray classification, with a Streamlit dashboard.
Educational project. **Not for clinical use.**

## 1. Install
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

TensorFlow supports only certain Python versions; if the install fails, try Python 3.11 or 3.12.

## 2. Get the data (free Kaggle account)
- Pneumonia: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- Fracture: https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data

Arrange the folders like this (folder names are case-sensitive):

    data/pneumonia/{train,val,test}/{NORMAL,PNEUMONIA}/
    data/fracture/{train,val,test}/{not fractured,fractured}/

## 3. Train
    python train.py --task pneumonia
    python train.py --task fracture

No GPU? Upload the project to Google Colab or a Kaggle notebook and train there,
then copy the `models/` folder back.

## 4. Benchmark and run
    python benchmark.py --task pneumonia
    streamlit run app.py

## Limitations
- The chest images are from children aged 1 to 5, so results do not carry over to adults.
- Only exact duplicate images are removed. Near-duplicates or several images of one patient
  across splits can inflate scores, so inspect the data before trusting a very high result.
- The latency figure depends on your hardware.
