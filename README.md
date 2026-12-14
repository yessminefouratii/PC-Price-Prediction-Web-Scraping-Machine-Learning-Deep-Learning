# PC Price Prediction: Web Scraping, Machine Learning & Deep Learning

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Selenium](https://img.shields.io/badge/Selenium-Web_Scraping-43B02A?style=flat&logo=selenium&logoColor=white)](https://www.selenium.dev/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Regression-337AB7?style=flat)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)

> An end-to-end data science project that scrapes PC listings from Tayara.tn, performs comprehensive data preprocessing and feature engineering, trains multiple ML/DL regression models, and deploys the best model via an interactive web application.

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Project Objectives](#-project-objectives)
- [Project Workflow](#-project-workflow)
- [Technologies & Libraries](#-technologies--libraries)
- [Dataset Description](#-dataset-description)
- [Project Structure](#-project-structure)
- [Machine Learning Models](#-machine-learning-models)
- [Deep Learning Approach](#-deep-learning-approach)
- [Model Evaluation](#-model-evaluation)
- [Visualizations & Results](#-visualizations--results)
- [Web Application](#-web-application)
- [Installation & Setup](#-installation--setup)
- [How to Run](#-how-to-run)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 🎯 Project Overview

The Tunisian second-hand PC market on **Tayara.tn** exhibits significant price heterogeneity. Identical models can vary by a factor of two depending on condition, configuration, location, and seller. This project addresses this challenge by building a **regression model** to predict fair PC prices based on technical specifications and listing characteristics.

The pipeline covers:
- **Data Collection**: Web scraping 2,039 raw PC listings from Tayara.tn
- **Data Preprocessing**: Cleaning, feature extraction, and engineering resulting in 775 valid listings
- **Exploratory Data Analysis**: Statistical analysis and visualizations
- **Machine Learning**: Training and comparing 6 regression models
- **Deep Learning**: Multi-layer Perceptron (MLP) neural networks
- **Deployment**: Interactive Streamlit web application with TreeSHAP explanations

---

## 🎯 Project Objectives

1. **Automate data collection** from Tayara.tn using Selenium-based web scraping
2. **Extract meaningful features** from unstructured text (brand, CPU, RAM, GPU, storage, etc.)
3. **Build predictive models** using both classical ML and Deep Learning approaches
4. **Evaluate and compare** model performance using rigorous cross-validation
5. **Deploy a user-friendly web interface** for real-time price estimation
6. **Provide transparency** through SHAP explanations and comparable listings

---

## 🔄 Project Workflow

```mermaid
graph TD
    A[Web Scraping<br/>Tayara.tn] --> B[Raw Data<br/>2,039 listings]
    B --> C[Data Cleaning<br/>Deduplication & Validation]
    C --> D[Feature Extraction<br/>Brand, CPU, RAM, GPU, etc.]
    D --> E[Feature Engineering<br/>54 features created]
    E --> F[Exploratory Data Analysis<br/>Visualizations & Statistics]
    F --> G[Data Preprocessing<br/>Imputation & Encoding]
    G --> H[Train/Test Split<br/>620 / 155 samples]
    H --> I[Machine Learning<br/>Linear, RF, XGBoost, HistGB]
    H --> J[Deep Learning<br/>MLP Neural Networks]
    I --> K[Model Evaluation<br/>5-Fold Cross-Validation]
    J --> K
    K --> L[Model Selection<br/>XGBoost - MAE 480 DT]
    L --> M[Web Deployment<br/>Streamlit App]
    M --> N[Price Prediction<br/>+ Explanations + Confidence Interval]
```

**Key Stages:**

1. **Data Collection** - Selenium scraper with incremental saving and resume capability
2. **Web Scraping** - Extracting structured JSON-LD product data from HTML pages
3. **Data Cleaning** - Removing duplicates, accessories, and invalid listings
4. **Data Preprocessing** - Text normalization, missing value imputation, feature engineering
5. **Exploratory Data Analysis** - Distribution analysis, correlation studies, price patterns
6. **Feature Engineering** - Creating 54 features including boolean flags, ratios, and ordinal encodings
7. **Machine Learning Regression** - Linear Regression, Random Forest, HistGradientBoosting, XGBoost
8. **Deep Learning Regression** - MLP on raw prices and log-transformed prices
9. **Model Evaluation** - 5-fold cross-validation on training set, single evaluation on test set

---

## 🛠️ Technologies & Libraries

**Programming Language:**
- Python 3.11

**Web Scraping:**
- Selenium (Chrome WebDriver)
- BeautifulSoup4
- Requests

**Data Processing:**
- Pandas
- NumPy

**Machine Learning:**
- scikit-learn (LinearRegression, RandomForest, HistGradientBoosting)
- XGBoost

**Deep Learning:**
- TensorFlow / Keras (MLP neural networks)

**Visualization:**
- Matplotlib
- Seaborn
- Altair

**Web Application:**
- Streamlit
- SHAP (TreeSHAP explanations)

**Development Tools:**
- Jupyter Notebook
- Joblib (model serialization)

---

## 📊 Dataset Description

**Data Source:** Tayara.tn - Ordinateurs category (laptops, desktops, servers, parts)

**Collection:**
- **2,039 raw listings** scraped from Tayara.tn
- **775 valid listings** after filtering and cleaning
- **620 training samples** (80%) / **155 test samples** (20%)

**Target Variable:**
- `prix_final` (final price in Tunisian Dinars - DT)
- Distribution: Median 1,200 DT | Mean 1,502 DT | Max 15,550 DT
- 10th percentile: 299 DT | 90th percentile: 2,990 DT

**Features (54 raw features → 169 encoded features):**

| Feature Type | Count | Examples |
|---|---:|---|
| Categorical | 11 | PC type, brand, range, CPU family, GPU series, storage type, condition, OS, region, location |
| Numerical | 20 | CPU generation, RAM (GB), SSD/HDD capacity, screen size, refresh rate, GPU model number, seller ID, listing age |
| Boolean | 12 | Touchscreen, dead battery, defect, screen included, warranty, professional seller, dedicated GPU, gaming, pro, Apple |
| Missing Indicators | 11 | Flags for missing values in key features |

**Key Feature Engineering:**
- `est_gaming`: Gaming PC detection (brand, GPU, keywords)
- `est_pro`: Professional workstation detection
- `est_apple`: Apple product flag
- `a_gpu_dedie`: Dedicated GPU presence
- `ratio_stockage_ram`: Storage to RAM ratio
- `etat_ordinal`: Ordinal encoding of condition (new → used → defective)
- `age_jours`: Listing age in days (0-365, capped)
- `log_*`: Log transformations of numerical features

**Data Exclusions:**
- Accessories (keyboards, mice, chargers, monitors)
- Listings without valid prices
- Duplicate entries
- Price variables excluded from features to prevent data leakage

---

## 📁 Project Structure

```
scrap 3/
│
├── config.py                      # Scraping configuration (categories, delays, paths)
├── logger.py                      # Logging setup (console + file)
├── scraper.py                     # Selenium scraper (listing pages + item pages)
├── extractor.py                   # JSON-LD extraction from HTML
├── storage.py                     # CSV storage with deduplication
├── main.py                        # CLI orchestration for scraping
├── preprocess.py                  # Complete preprocessing pipeline
├── analyze.py                     # Statistical analysis script
│
├── data/
│   ├── raw.csv                    # Scraped listings (2,039 entries)
│   ├── dernierversion_ml.csv      # Cleaned dataset (775 entries)
│   ├── X_train.csv / X_test.csv   # Encoded features (620 / 155 samples)
│   ├── y_train.csv / y_test.csv   # Target variable splits
│   ├── preprocessor.pkl           # Fitted ColumnTransformer
│   ├── feature_names.json         # Feature names list
│   └── rapport_pretraitement.md   # Preprocessing report
│
├── models/
│   ├── best_model.pkl             # XGBoost final model (400 trees, depth 4)
│   ├── best_model_meta.json       # Model metadata and metrics
│   ├── model_comparison.csv       # Comparison of all 6 models
│   ├── app_config.json            # Web app configuration
│   ├── scaler.pkl                 # StandardScaler for numerical features
│   └── encoder.pkl                # OneHotEncoder for categorical features
│
├── notebooks/
│   └── tayara2.ipynb              # Complete analysis notebook (63 cells)
│
├── reports/
│   ├── rapport_final.md           # Comprehensive project report
│   ├── rapport_modelisation.md    # Modeling report
│   ├── preprocessing_report.md    # Preprocessing details
│   └── figures/                   # Visualization outputs
│       ├── hist_prix_final.png
│       ├── feature_importance.png
│       ├── model_diagnostics.png
│       ├── scatter_prix_features.png
│       └── ...
│
├── web/
│   ├── app.py                     # Streamlit web application (4 pages)
│   ├── inference.py               # Feature engineering + prediction + SHAP
│   ├── requirements.txt           # Web app dependencies
│   └── README.md                  # Web app documentation
│
├── scripts/
│   └── prepare_web_artifacts.py   # Regenerate app_config.json
│
├── logs/
│   └── scraping.log               # Scraping execution logs
│
├── .streamlit/
│   └── config.toml                # Streamlit theme configuration
│
├── README_SCRAPING.md             # Scraping module documentation
└── run_web.bat                    # Quick launch script for Windows
```

---

## 🤖 Machine Learning Models

Six regression models were trained and evaluated:

### Classical ML Models

1. **Linear Regression**
   - Baseline model assuming linear relationships
   - Simple, interpretable, fast training
   - Limited capacity for non-linear patterns

2. **Random Forest**
   - Ensemble of 100 decision trees
   - Captures non-linear relationships
   - Robust to outliers and missing values

3. **HistGradientBoosting**
   - scikit-learn's histogram-based gradient boosting
   - Native support for missing values
   - Fast training on medium-sized datasets

4. **XGBoost** ⭐ **[SELECTED]**
   - Extreme Gradient Boosting (version 3.2.0)
   - 400 trees, max depth 4, learning rate 0.1
   - Regularization to prevent overfitting
   - Best performance: MAE 428.2 ± 28.1 DT (5-fold CV)

### Deep Learning Models

5. **MLP (raw prices)**
   - Multi-layer Perceptron with 2 hidden layers
   - Architecture: 169 → 64 → 32 → 1
   - ReLU activation, Dropout for regularization
   - Adam optimizer, MSE loss

6. **MLP (log-transformed prices)**
   - Same architecture as MLP (raw)
   - Log transformation applied to target variable
   - Improves RMSE but degrades MAE
   - Suitable for capturing relative errors

---

## 🧠 Deep Learning Approach

**Architecture:**
```
Input Layer (169 features)
    ↓
Dense Layer (64 neurons, ReLU activation)
    ↓
Dropout (20%)
    ↓
Dense Layer (32 neurons, ReLU activation)
    ↓
Dropout (20%)
    ↓
Output Layer (1 neuron, Linear activation)
```

**Training Configuration:**
- Optimizer: Adam (learning rate 0.001)
- Loss Function: Mean Squared Error (MSE)
- Batch Size: 16
- Epochs: 100
- Early Stopping: Patience 10 on validation loss
- Validation Split: 20% of training data

**Two Variants Tested:**

| Variant | Target Transform | MAE (DT) | RMSE (DT) | R² | CV MAE (DT) |
|---|---|---:|---:|---:|---:|
| MLP (raw) | None | 554.9 | 1,125.2 | 0.623 | 514.2 ± 84.3 |
| MLP (log) | log(price) | 571.8 | 1,041.7 | 0.677 | 632.7 ± 47.5 |

**Findings:**
- MLPs underperform compared to gradient boosting on this dataset
- Limited training data (620 samples) insufficient for deep learning to shine
- High variance in cross-validation (σ = 84.3 DT for raw MLP)
- Tree-based models better suited for tabular data at this scale

---

## 📈 Model Evaluation

### Test Set Performance (155 samples, never used for selection)

| Model | MSE (DT²) | MAE (DT) | RMSE (DT) | R² |
|---|---:|---:|---:|---:|
| **XGBoost** ⭐ | **1,071,832** | **480.0** | **1,035.3** | **0.681** |
| Random Forest | 1,306,230 | 487.2 | 1,142.9 | 0.611 |
| MLP (raw prices) | 1,265,976 | 554.9 | 1,125.2 | 0.623 |
| HistGradientBoosting | 1,378,991 | 556.7 | 1,174.3 | 0.590 |
| MLP (log prices) | 1,085,045 | 571.8 | 1,041.7 | 0.677 |
| Linear Regression | 1,403,164 | 572.7 | 1,184.6 | 0.582 |

### 5-Fold Cross-Validation on Training Set (620 samples)

| Model | MAE CV (DT) | Std Dev (DT) |
|---|---:|---:|
| **XGBoost** ⭐ | **428.2** | **28.1** |
| Random Forest | 440.3 | 44.0 |
| HistGradientBoosting | 472.0 | 24.6 |
| MLP (raw prices) | 514.2 | 84.3 |
| Linear Regression | 537.7 | 39.7 |
| MLP (log prices) | 632.7 | 47.5 |

### Model Selection Rationale

**Selection Criterion (defined before evaluation):**
> Select the model with the **lowest 5-fold cross-validation MAE on the training set**.

**XGBoost** was selected with:
- **CV MAE: 428.2 ± 28.1 DT** (best among all models)
- **Test MAE: 480.0 DT** (68.1% variance explained)
- **Median Absolute Percentage Error: 22.9%**
- **Stability**: Low standard deviation across folds

**Why XGBoost outperforms Deep Learning:**
- Limited dataset size (620 training samples) favors tree-based models
- Tabular data with mixed feature types (categorical + numerical)
- XGBoost handles missing values natively
- Regularization prevents overfitting
- MLPs require more data to learn complex patterns

---

## 📊 Visualizations & Results

### Price Distribution Analysis
![Price Distribution](reports/figures/hist_prix_final.png)
- Right-skewed distribution with long tail
- Median: 1,200 DT | Mean: 1,502 DT
- 90th percentile: 2,990 DT (high-end gaming/workstation PCs)

### Feature Importance (XGBoost)
![Feature Importance](reports/figures/feature_importance.png)
- **Top predictors**: CPU generation, RAM, GPU series, brand, condition
- **Storage and screen size**: Moderate importance
- **Location and listing age**: Weak predictors

### Model Diagnostics
![Model Diagnostics](reports/figures/model_diagnostics.png)
- Residual plot shows homoscedastic errors
- Slight underestimation for high-end PCs (>5,000 DT)
- Q-Q plot confirms near-normal residual distribution

### Correlation Heatmap
![Correlations](reports/figures/heatmap_correlations.png)
- Strong correlation between RAM and price (0.52)
- CPU generation and price (0.48)
- Weak correlation with listing age (-0.11)

---

## 🌐 Web Application

An interactive **Streamlit** web application provides real-time price estimation with full transparency.

### Application Features

**🎯 Estimation Page:**
- Complete form with dropdowns for all PC components
- Quick presets: Bureautique, Gaming, Professional, Apple
- **Estimated price** with 80% confidence interval
- **TreeSHAP explanations** showing feature contributions
- **Comparable listings** from training data
- **Export to CSV** functionality

**📊 Market Page:**
- Price distribution visualization
- Median price by brand
- Price trends by RAM, storage, and condition
- Monthly price evolution

**🧠 Model Page:**
- Model comparison table (ML vs DL)
- XGBoost selection justification
- Global feature importance
- Cross-validation procedure
- Model limitations

**ℹ️ About Page:**
- Complete project pipeline
- Technical stack
- Methodology and reproducibility

### Launch the Application

```powershell
# From project root
.venv-ds\Scripts\python.exe -m streamlit run web\app.py
```

Or double-click `run_web.bat`, then navigate to: **http://localhost:8501**

### Prediction Contract

The application constructs **54 raw features** → **169 encoded features** via the fitted preprocessor, then feeds them to the XGBoost model. No retraining occurs at inference time.

**Confidence Interval:**
- 80% prediction interval computed from test set residuals
- 10th percentile: -542 DT | 90th percentile: +559 DT
- Example: Estimated price 1,500 DT → Interval [958 DT, 2,059 DT]

---

## 🚀 Installation & Setup

### Prerequisites

- **Python 3.11** or higher
- **Google Chrome** browser (for Selenium web scraping)
- **pip** package manager

### Step 1: Clone the Repository

```bash
git clone https://github.com/yessminefouratii/PC-Price-Prediction-Web-Scraping-ML-DL.git
cd PC-Price-Prediction-Web-Scraping-ML-DL
```

### Step 2: Create Virtual Environment

```bash
python -m venv .venv-ds
```

**Activate virtual environment:**

**Windows:**
```powershell
.venv-ds\Scripts\activate
```

**Linux/Mac:**
```bash
source .venv-ds/bin/activate
```

### Step 3: Install Dependencies

**For web application only:**
```bash
pip install -r web/requirements.txt
```

**For full project (scraping + ML/DL):**
```bash
pip install selenium beautifulsoup4 requests pandas numpy scikit-learn xgboost tensorflow matplotlib seaborn streamlit jupyter joblib altair shap
```

---

## ▶️ How to Run

### 1. Web Scraping (Optional - data already collected)

```bash
python main.py
```

**Options:**
```bash
python main.py --pages 50           # Limit to 50 pages
python main.py --max-ads 500        # Stop after 500 listings
python main.py --no-headless        # Show browser window
python main.py --reset              # Start from scratch
```

**Output:** `data/raw.csv` (2,039 listings)

### 2. Data Preprocessing

```bash
python preprocess.py
```

**Output:** 
- `data/dernierversion_ml.csv` (775 valid listings)
- `data/preprocessor.pkl` (fitted transformer)
- `data/rapport_pretraitement.md` (preprocessing report)

### 3. Model Training & Evaluation

Open and run the Jupyter notebook:
```bash
jupyter notebook notebooks/tayara2.ipynb
```

**Notebook sections:**
1. Data loading and exploration
2. Feature engineering
3. Train/test split (80/20)
4. ML model training (Linear, RF, HistGB, XGBoost)
5. DL model training (MLP raw + log)
6. 5-fold cross-validation
7. Test set evaluation
8. Model selection
9. Feature importance analysis
10. SHAP explanations
11. Artifact verification

**Outputs:**
- `models/best_model.pkl` (XGBoost final model)
- `models/model_comparison.csv` (all metrics)
- `reports/rapport_modelisation.md` (modeling report)

### 4. Launch Web Application

```bash
python -m streamlit run web/app.py
```

Or use the quick launch script:
```bash
run_web.bat
```

Navigate to: **http://localhost:8501**

---

## 🔮 Future Improvements

### Data Collection
- **Expand dataset**: Scrape additional sources (Facebook Marketplace, Jumia, Zoom)
- **Temporal tracking**: Monitor price evolution over time for trend analysis
- **Image analysis**: Add computer vision to extract condition from product photos

### Feature Engineering
- **Text embeddings**: Use BERT/Word2Vec for title and description
- **Interaction features**: CPU × RAM, GPU × Screen, Brand × Condition
- **External data**: CPU benchmark scores, GPU performance ratings

### Modeling
- **Ensemble methods**: Stack XGBoost + Random Forest + MLP
- **Hyperparameter optimization**: Bayesian optimization with Optuna
- **Transfer learning**: Pre-trained models on similar e-commerce datasets
- **Quantile regression**: Predict price distribution instead of point estimate

### Deployment
- **Cloud hosting**: Deploy on Streamlit Cloud / Heroku / AWS
- **API service**: REST API for mobile app integration
- **User feedback loop**: Collect actual sale prices to retrain model
- **A/B testing**: Compare different model versions in production

### Application Features
- **User accounts**: Save favorite configurations and history
- **Price alerts**: Notify when similar listings appear below estimated price
- **Negotiation advisor**: Suggest optimal counteroffer based on market data
- **Seller dashboard**: Optimize listing to maximize sale probability

---

## 👤 Author

**Yessmine Fourati**

Data Science & Machine Learning Enthusiast

This project demonstrates end-to-end data science skills including web scraping, data engineering, statistical analysis, machine learning, deep learning, and web deployment. It was developed as part of a comprehensive data science portfolio.

---

## 📝 License

This project is for educational and portfolio purposes. The data was collected from publicly available listings on Tayara.tn in accordance with their terms of service.

---

## 🙏 Acknowledgments

- **Tayara.tn** for providing a rich dataset of PC listings
- **XGBoost** and **scikit-learn** communities for excellent documentation
- **Streamlit** for the intuitive web framework
- **SHAP** library for model explainability

---

**⭐ If you find this project useful, please consider giving it a star on GitHub!**
