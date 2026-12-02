# 🦁 Kenyan Wildlife Spotter

### An AI-powered wildlife classification and monitoring system using Deep Learning, Computer Vision and Geospatial Data.

\<p align="center">   \<a href="[https://wildlife-spotter-i6zdjr2pgrdpy3ju5appu9f.streamlit.app/](https://wildlife-spotter-i6zdjr2pgrdpy3ju5appu9f.streamlit.app/)">     \<img src="[https://img.shields.io/badge/Live%20Dashboard-Open%20Application-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white](https://img.shields.io/badge/Live%20Dashboard-Open%20Application-FF4B4B?style=for-the-badge\&logo=streamlit\&logoColor=white)" alt="Live Dashboard"/>   \</a>   \<img src="[https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge\&logo=python\&logoColor=white)" alt="Python"/>   \<img src="[https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge\&logo=pytorch\&logoColor=white)" alt="PyTorch"/>   \<img src="[https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge\&logo=streamlit\&logoColor=white)" alt="Streamlit"/> \</p>



**Author:** Halima Mahdi Mohammed
**Institution:** USIU-Africa
**Programme:** BSc Data Science and Analytics
**Course:** DSA 4050 – Deep Learning Term Project

---

## 📌 1. Project Overview

Kenyan Wildlife Spotter is a deep learning and computer vision project developed to automatically identify wildlife species from photographs.

The project explores how traditional machine learning and deep learning architectures can be applied to wildlife image classification, with particular attention to challenging environmental conditions encountered in wildlife monitoring.

The system focuses on eight Kenyan wildlife species and combines image classification with geographical information collected from wildlife observations.

It also investigates model robustness under simulated environmental conditions such as low lighting, infrared imaging, distant animals and dusty haze.

The trained models are integrated into an interactive Streamlit dashboard where users can explore wildlife observations, compare model performance, upload photographs for classification and investigate model behaviour under challenging conditions.

### Project Objectives

- Develop an automated wildlife image classification system.
- Compare traditional machine learning algorithms with deep learning architectures.
- Evaluate pretrained convolutional neural networks.
- Investigate model robustness under challenging environmental conditions.
- Explore geographical patterns in wildlife sightings across Kenya.
- Develop an interactive dashboard for wildlife exploration and image prediction.

---

## ⚙️ 2. How It Works

Wildlife Spotter follows an end-to-end machine learning workflow, starting with wildlife image collection and ending with an interactive species prediction.

The system is organised into seven main stages.

### System Workflow Diagram

```mermaid
flowchart TD
    A["1. DATA COLLECTION<br/>iNaturalist API<br/>Wildlife images and metadata"]

    B["2. DATA PREPROCESSING<br/>Image cleaning and resizing<br/>Labels and metadata"]

    C["3. DATA SPLITTING<br/>70% Training<br/>15% Validation<br/>15% Testing"]

    D["4A. CLASSICAL MACHINE LEARNING<br/>HOG + Colour Histograms<br/>Logistic Regression, SVM,<br/>Random Forest and K-NN"]

    E["4B. DEEP LEARNING<br/>Simple CNN, ResNet18,<br/>MobileNetV2 and EfficientNet-B0"]

    F["5. ROBUSTNESS TRAINING<br/>Night, infrared, distance<br/>and haze augmentation"]

    G["6. MODEL EVALUATION<br/>Accuracy, Macro F1,<br/>Confusion Matrices<br/>and Robustness Testing"]

    H["7. STREAMLIT DASHBOARD<br/>Interactive Visualisation<br/>and Model Comparison"]

    I["WILDLIFE PREDICTION<br/>Upload an image<br/>Get predicted species<br/>Confidence and Grad-CAM"]

    A --> B --> C
    C --> D
    C --> E
    E --> F
    D --> G
    E --> G
    F --> G
    G --> H --> I

    style A fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20
    style B fill:#e3f2fd,stroke:#1565c0,color:#0d47a1
    style C fill:#fff3e0,stroke:#ef6c00,color:#e65100
    style D fill:#ede7f6,stroke:#673ab7,color:#311b92
    style E fill:#ede7f6,stroke:#673ab7,color:#311b92
    style F fill:#fff3e0,stroke:#ef6c00,color:#e65100
    style G fill:#e0f2f1,stroke:#00796b,color:#004d40
    style H fill:#e3f2fd,stroke:#1565c0,color:#0d47a1
    style I fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20
```

### Detailed Workflow

**Stage 1: Data Collection**

Wildlife observations and photographs are collected from the iNaturalist API. The collected information includes species names, observation identifiers, geographical coordinates, observation dates and image URLs.

**Stage 2: Data Preprocessing**

The photographs are organised according to species. Images are prepared for model training through resizing, normalisation and label preparation.

**Stage 3: Dataset Splitting**

The dataset is divided into three subsets:

- 70% Training data
- 15% Validation data
- 15% Testing data

**Stage 4: Model Development**

Two approaches are investigated:

- Traditional machine learning using handcrafted image features.
- Deep learning using convolutional neural networks and transfer learning.

**Stage 5: Robustness Training**

A MobileNetV2 model is additionally trained using environmental-condition augmentation to improve its performance under challenging image conditions.

**Stage 6: Model Evaluation**

Models are compared using accuracy, macro F1-score, confusion matrices and robustness evaluation.

**Stage 7: Deployment**

The trained models and evaluation results are integrated into a Streamlit dashboard, allowing users to explore wildlife data and classify uploaded photographs.

---

## 🐘 3. Wildlife Species

The classification system recognises eight Kenyan wildlife species.

| Common Name  | Scientific Name          |
| ------------ | ------------------------ |
| Elephant     | *Loxodonta africana*     |
| Lion         | *Panthera leo*           |
| Giraffe      | *Giraffa camelopardalis* |
| Zebra        | *Equus quagga*           |
| Buffalo      | *Syncerus caffer*        |
| Cheetah      | *Acinonyx jubatus*       |
| Hippopotamus | *Hippopotamus amphibius* |
| Wildebeest   | *Connochaetes taurinus*  |

---

## 🗂️ 4. Dataset and Data Collection

The primary data source is [iNaturalist](https://www.inaturalist.org/), accessed through its open API.

The project collects research-grade wildlife observations from Kenya.

### Collected Information

- Wildlife photographs.
- Species identification.
- Geographical coordinates.
- Observation dates.
- Observation identifiers.
- Image URLs and licensing information.

### Data Preparation

The data preparation process involves:

1. Collecting wildlife observations.
2. Filtering observations to the selected eight species.
3. Organising photographs by species.
4. Preparing image labels and metadata.
5. Creating training, validation and testing splits.
6. Generating exploratory visualisations.

### Dataset Visualisation



*Distribution of the wildlife classes used in the project.*

### Data Licensing

Original wildlife photographs are not redistributed through this repository. Each photograph remains subject to its respective iNaturalist licence.

The raw image collection is excluded from GitHub, while the metadata, trained model checkpoints and evaluation outputs are included.

---

## 🧠 5. Methodology and Model Development

The project investigates two main machine learning approaches.

### A. Traditional Machine Learning

Traditional machine learning models are trained using handcrafted image features.

Feature extraction combines:

- Histogram of Oriented Gradients (HOG) for shape and texture information.
- Colour histograms for colour distribution.

The following algorithms are evaluated:

| Algorithm              | Description                    |
| ---------------------- | ------------------------------ |
| Logistic Regression    | Linear classification baseline |
| Support Vector Machine | RBF kernel classification      |
| Random Forest          | Ensemble-based classification  |
| K-Nearest Neighbours   | Distance-based classification  |

### B. Deep Learning

Convolutional Neural Networks are used to learn visual features directly from wildlife photographs.

The architectures include:

| Architecture       | Approach                                              |
| ------------------ | ----------------------------------------------------- |
| Simple CNN         | Custom network trained from scratch                   |
| ResNet18           | Pretrained residual network                           |
| MobileNetV2        | Lightweight transfer learning                         |
| EfficientNet-B0    | Efficient convolutional architecture                  |
| Robust MobileNetV2 | MobileNetV2 retrained with environmental augmentation |

The pretrained architectures use transfer learning, with staged fine-tuning of the classification head and underlying network.

### Model Training Process

1. Load and preprocess wildlife images.
2. Extract handcrafted features for traditional machine learning.
3. Train classical machine learning baselines.
4. Fine-tune pretrained CNN architectures.
5. Evaluate models on held-out test images.
6. Generate confusion matrices and training history plots.
7. Retrain MobileNetV2 using robustness-oriented augmentation.
8. Evaluate performance under simulated environmental conditions.

---

## 📊 6. Experimental Results

The models are evaluated using the same held-out test dataset.

The evaluation metrics include:

- Accuracy.
- Macro F1-score.
- Confusion matrices.
- Training time.

### 6.1 Model Comparison

| Model               |   Accuracy |  Macro F1 |
| ------------------- | ---------: | --------: |
| Logistic Regression |     35.69% |     0.355 |
| SVM (RBF)           |     42.76% |     0.422 |
| Random Forest       |     39.39% |     0.379 |
| K-NN (k=5)          |     21.89% |     0.197 |
| Simple CNN          |     45.79% |     0.457 |
| ResNet18            |     88.55% |     0.884 |
| MobileNetV2         |     89.90% |     0.898 |
| EfficientNet-B0     | **92.26%** |     0.921 |
| Robust MobileNetV2  | **92.26%** | **0.921** |

### Key Findings

- Pretrained deep learning architectures substantially outperform the traditional machine learning baselines.
- EfficientNet-B0 achieves 92.26% test accuracy.
- Robust MobileNetV2 achieves the same test accuracy, with a slightly higher macro F1-score.
- ResNet18 and MobileNetV2 also achieve strong classification performance.
- The custom CNN performs better than the traditional machine learning approaches but remains below the pretrained architectures.
- Transfer learning provides a significant advantage for wildlife image classification in this experiment.

### 6.2 Evaluation Visualisations

The repository contains the generated experimental graphs and evaluation outputs.

**Class Distribution**



**EfficientNet-B0 Confusion Matrix**



**ResNet18 Confusion Matrix**



**MobileNetV2 Confusion Matrix**



**Training History**

The training history files for the deep learning models are available in the `outputs/` directory.

---

## 🌙 7. Robustness Evaluation

Wildlife monitoring systems may encounter photographs captured under different environmental conditions.

To investigate this challenge, the project evaluates model performance under simulated environmental transformations.

### Environmental Conditions

| Condition   | Description                                           |
| ----------- | ----------------------------------------------------- |
| Clean       | Original test images                                  |
| Night       | Simulated low-light photographs                       |
| Infrared    | Simulated infrared camera-trap images                 |
| Far         | Animals reduced to approximately 40% of original size |
| Very Far    | Animals reduced to approximately 22% of original size |
| Far + Night | Combined distance and low-light effects               |
| Haze        | Simulated dusty conditions                            |
| Golden Hour | Simulated warm lighting conditions                    |

### 7.1 Baseline vs Robust MobileNetV2

| Condition   | Baseline MobileNetV2 | Robust MobileNetV2 |
| ----------- | -------------------: | -----------------: |
| Clean       |               89.90% |         **92.26%** |
| Night       |               64.31% |         **84.51%** |
| Infrared    |               76.43% |         **82.83%** |
| Far         |               55.56% |         **71.04%** |
| Very Far    |               32.32% |         **52.53%** |
| Far + Night |               30.30% |         **51.18%** |
| Haze        |               78.11% |         **85.52%** |
| Golden Hour |               88.55% |         **91.58%** |

### Robustness Visualisation



### Key Observations

- Robust training improves performance across all evaluated environmental conditions.
- The largest improvements occur under night-time and distant-animal conditions.
- Combining distance and low lighting remains particularly challenging.
- Environmental augmentation improves the model's ability to handle variations in image quality and visibility.

**Important:** These environmental conditions are simulated transformations of existing test photographs. They should not be interpreted as results from a real-world night-time or infrared camera-trap dataset.

### 7.2 Geographical Generalisation

The project also investigates model performance across different Kenyan wildlife regions.

The regions include:

- Maasai Mara.
- Amboseli.
- Laikipia-Samburu.
- Nairobi National Park.
- Nakuru-Naivasha.
- Tsavo.

The regional evaluation provides additional insight into how model performance varies across geographical areas.

### 7.3 Unseen Region Evaluation

An additional Maasai Mara holdout experiment investigates how the model performs on a region excluded from training.

| Evaluation                | Accuracy |
| ------------------------- | -------: |
| Unseen Maasai Mara region |   86.87% |
| Seen regions              |   91.46% |

This experiment provides an additional assessment of geographical generalisation.

---

## 🌐 8. Interactive Streamlit Dashboard

The project includes a publicly deployed Streamlit dashboard.

### [🚀 Launch Wildlife Spotter Dashboard](https://wildlife-spotter-i6zdjr2pgrdpy3ju5appu9f.streamlit.app/)

The dashboard provides six main sections.

| Dashboard Section | Functionality                                                                         |
| ----------------- | ------------------------------------------------------------------------------------- |
| Overview          | Project statistics and wildlife dataset summaries                                     |
| Sightings Map     | Geographical visualisation of wildlife observations                                   |
| Species Explorer  | Explore wildlife species and sample photographs                                       |
| Model Comparison  | Compare model performance, training curves and confusion matrices                     |
| Spot an Animal    | Upload a wildlife photograph and obtain a classification prediction                   |
| Stress Test       | Investigate predictions under simulated night, infrared, distance and haze conditions |

### Image Classification

Users can upload a wildlife photograph and obtain:

- Predicted wildlife species.
- Model confidence and class probabilities.
- Grad-CAM visualisation for model interpretability.

### Stress Testing

The dashboard provides an interactive environment for testing uploaded photographs under simulated challenging conditions and comparing model predictions.

The distant-animal scanning functionality is experimental.

---

## 🛠️ 9. Technologies and Tools

| Technology     | Application                                        |
| -------------- | -------------------------------------------------- |
| Python         | Main programming language                          |
| PyTorch        | Deep learning and model training                   |
| TorchVision    | Pretrained CNN architectures                       |
| Scikit-learn   | Traditional machine learning and evaluation        |
| Scikit-image   | Image feature extraction                           |
| NumPy          | Numerical computation                              |
| Pandas         | Data processing                                    |
| Matplotlib     | Evaluation visualisations                          |
| Seaborn        | Statistical visualisations                         |
| Plotly         | Interactive charts and geographical visualisations |
| Streamlit      | Interactive web dashboard                          |
| Pillow         | Image processing                                   |
| Google Colab   | GPU-assisted model training                        |
| Git and GitHub | Version control and project hosting                |

---

## 📁 10. Repository Structure

```text
Wildlife-Spotter/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── metadata.csv
│   ├── splits.csv
│   └── raw/                     # Excluded from GitHub
│
├── models/
│   ├── classes.json
│   ├── efficientnet_b0.pt
│   ├── holdout_maasai_mara.pt
│   ├── mobilenet_v2.pt
│   ├── mobilenet_v2_robust.pt
│   ├── resnet18.pt
│   └── simple_cnn.pt
│
├── outputs/
│   ├── class_balance.png
│   ├── confusion matrices
│   ├── training history JSON files
│   ├── results.json
│   ├── robustness.json
│   ├── robustness.png
│   ├── sightings_by_month.png
│   └── stress_examples.png
│
├── report/
│   └── build_report.py
│
├── src/
│   ├── 01_fetch_inaturalist.py
│   ├── 01b_fetch_kaggle_alternative.py
│   ├── 02_explore_data.py
│   ├── 03_train_classical.py
│   ├── 04_train_deep.py
│   ├── 05_robustness_eval.py
│   ├── 06_train_robust.py
│   ├── config.py
│   ├── data.py
│   ├── regions.py
│   ├── results_io.py
│   ├── robustness.py
│   └── robust_data.py
│
├── .streamlit/
│   └── config.toml
│
├── .gitignore
├── PRESENTATION_OUTLINE.md
├── requirements.txt
├── run_all.py
└── README.md
```

The trained model checkpoints, metadata, evaluation results and generated visualisations are included in the GitHub repository.

The original wildlife photographs are excluded because they remain subject to their individual licensing conditions.

---

## 💻 11. Running the Project Locally

### Requirements

- Python 3.10–3.12.
- Git.
- Internet connection.

### Step 1: Clone the Repository

```bash
git clone https://github.com/halima-04/Wildlife-Spotter.git

cd Wildlife-Spotter
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Launch the Dashboard

```bash
python -m streamlit run dashboard/app.py
```

The dashboard will open in your browser.

### Step 5: Train the Models (Optional)

To execute the complete training pipeline:

```bash
python run_all.py --robust
```

Alternatively, execute the scripts individually:

```bash
python src/01_fetch_inaturalist.py --per-species 250

python src/02_explore_data.py

python src/03_train_classical.py

python src/04_train_deep.py

python src/06_train_robust.py

python src/05_robustness_eval.py
```

Model training is recommended on Google Colab with GPU acceleration.

**Note:** Running the complete training pipeline requires the original wildlife photographs, which are not included in the GitHub repository. The committed model checkpoints and results allow the deployed dashboard to operate without rerunning training.

---

## ☁️ 12. Training on Google Colab

Google Colab is recommended for GPU-assisted training.

### Instructions

1. Open Google Colab.
2. Select Runtime → Change runtime type.
3. Choose a GPU runtime, such as T4 when available.
4. Clone the repository and install the additional dependencies.

```python
!git clone https://github.com/halima-04/Wildlife-Spotter.git

%cd Wildlife-Spotter

!pip install -q scikit-image plotly tqdm python-docx
```

### Data Collection and Exploration

```python
!python src/01_fetch_inaturalist.py --per-species 250

!python src/02_explore_data.py
```

### Train Classical and Deep Learning Models

```python
!python src/03_train_classical.py

!python src/04_train_deep.py
```

### Robust Training and Evaluation

```python
!python src/06_train_robust.py

!python src/05_robustness_eval.py
```

### Optional Geographical Holdout Experiment

```python
!python src/06_train_robust.py --holdout-region "Maasai Mara"
```

Download the generated model files and evaluation results before ending the Colab session.

Colab temporary storage is cleared when the session ends.

---

## ⚠️ 13. Limitations and Future Improvements

Although the project demonstrates promising classification performance, several limitations remain.

### Current Limitations

- Classification is restricted to eight wildlife species.
- The dataset primarily contains citizen-science photographs rather than dedicated camera-trap imagery.
- Environmental robustness conditions are simulated.
- The classifier does not contain a dedicated unknown-species or non-animal class.
- Geographical coverage and image quality vary across species and regions.
- The distant-animal scanning functionality is experimental.
- Simulated robustness results may not fully represent real-world environmental conditions.

### Future Improvements

Potential improvements include:

1. Expanding the dataset to cover more African wildlife species.
2. Incorporating real night-time and infrared camera-trap photographs.
3. Exploring object detection architectures such as YOLO.
4. Improving classification of distant animals.
5. Incorporating more diverse geographical datasets.
6. Improving confidence calibration and unknown-species detection.
7. Exploring real-time wildlife monitoring applications.

---

## 📚 14. Data Credits and References

### Dataset

- [iNaturalist](https://www.inaturalist.org/) – Wildlife observations and photographs accessed through its open API.

Photographs retain their respective Creative Commons licences. Original photographs are not redistributed in this repository.

### Research References

- Dalal, N. and Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection.
- He, K. et al. (2016). Deep Residual Learning for Image Recognition.
- Sandler, M. et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks.
- Tan, M. and Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks.
- Norouzzadeh, M. S. et al. (2018). Automatically Identifying, Counting, and Describing Wild Animals in Camera-Trap Images with Deep Learning.
- Tabak, M. A. et al. (2019). Machine Learning to Classify Animal Species in Camera Trap Images: Applications in Ecology.

---

## 👩‍💻 15. Author

**Halima Mahdi Mohammed**

BSc Data Science and Analytics
USIU-Africa

- **GitHub:** [halima-04](https://github.com/halima-04)
- **LinkedIn:** [Halima Mahdi](https://linkedin.com/in/halima-mahdi-33a915405/)
- **Project Repository:** [Wildlife Spotter](https://github.com/halima-04/Wildlife-Spotter)
- **Live Application:** [Wildlife Spotter Dashboard](https://wildlife-spotter-i6zdjr2pgrdpy3ju5appu9f.streamlit.app/)

---

*Developed as an academic deep learning project exploring the application of artificial intelligence and computer vision to wildlife monitoring and conservation.*
