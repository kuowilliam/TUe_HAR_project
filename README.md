# Human Activity Recognition for Healthy Lifestyle Monitoring

## Project Description
This project implements a **Human Activity Recognition (HAR)** pipeline using smartphone sensor data.  
We collected accelerometer, gyroscope, and gravity signals with a **100 Hz sampling rate**, then applied:

- **Windowing & Segmentation**: fixed-length sliding windows with overlap, balanced across activities.  
- **Feature Engineering**: time-domain, frequency-domain, and derived posture/motion features.  
- **Supervised Models**: Logistic Regression, KNN, Naive Bayes, Decision Tree with nested cross-validation.  
- **Unsupervised Models**: KMeans, GMM, Fuzzy C-Means with clustering evaluation (ARI, NMI, Silhouette).  

The goal is to classify 5 activities:

1. Sitting down  
2. Standing up  
3. Walking  
4. Jogging  
5. Climbing stairs  

---

## Setup Instructions

### Requirements
- **Python**: >= 3.11  
- **Dependencies**:  
  - ipykernel >= 6.30.1  
  - matplotlib >= 3.10.6  
  - numpy >= 2.3.3  
  - pandas >= 2.3.2  
  - scikit-fuzzy >= 0.5.0  
  - scikit-learn >= 1.7.2  
  - seaborn >= 0.13.2  

### Install dependencies

**Option 1: Using uv (recommended)**
```bash
uv sync
```

**Option 2: Using requirements.txt**
```bash
pip install -r requirements.txt
```

**Option 3: Inside Jupyter**
At the top of the notebook, run:

```
%pip install ipykernel>=6.30.1 \
             matplotlib>=3.10.6 \
             numpy>=2.3.3 \
             pandas>=2.3.2 \
             scikit-fuzzy>=0.5.0 \
             scikit-learn>=1.7.2 \
             seaborn>=0.13.2
````

---

## Dataset Description

**Important: Please unzip the data.zip file first!**

```bash
unzip data.zip
```

All raw data must be placed in the same directory as the notebook under the folder **`data/`**.

```
project_root/
│── group22_activity_recognition.ipynb
│── data/
│    ├── walking/
│    │    ├── trial01/
│    │    │    ├── Accelerometer.csv
│    │    │    ├── Gyroscope.csv
│    │    │    └── Gravity.csv
│    │    └── ...
│    ├── jogging/
│    ├── climbing/
│    ├── sitting down/
│    └── standing up/
```

* Each activity folder contains **20 trials per participant**.
* **Data collection protocol**:
  * **Continuous activities** (walking, climbing stairs, jogging): 20 trials, each lasting 10 seconds
  * **Instantaneous activities** (standing up, sitting down): 20 trials, each lasting 4 seconds
* Each trial has **three sensor files**:

  * `Accelerometer.csv`
  * `Gyroscope.csv`
  * `Gravity.csv`
* All signals sampled at **100 Hz** using the Sensor Logger app.
* Phone placement: right front pocket, screen out, head up.

---

## Running the Project

1. Clone or download this repository.
2. Place the dataset under `data/` as described above.
3. Open the Jupyter Notebook (`group22_activity_recognition.ipynb`).
4. Run all cells to reproduce:

   * Data preprocessing & feature extraction
   * Exploratory analysis (boxplots, KDEs, PCA, t-SNE)
   * Supervised model training & evaluation (confusion matrices, metrics)
   * Unsupervised clustering (KMeans, GMM, FCM)

---

## Outputs

* **Feature table**: `all_windows_features.csv` (exported features per window).
* **Visualizations**:

  * Feature distributions (time, frequency, derived features)
  * PCA & t-SNE embeddings
  * Confusion matrices for supervised models
  * PCA scatter plots for unsupervised clustering