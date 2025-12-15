# 🌍 Air Quality Index (AQI) Prediction System

A comprehensive Machine Learning project for predicting Air Quality Index using ensemble learning methods, featuring an interactive Streamlit dashboard for visualization and real-time predictions.

## 📋 Project Overview

This Masters-level ML project predicts AQI values and categorizes air quality using multiple pollutant measurements. The system includes:

- **Regression Model**: Predicts continuous AQI values
- **Classification Model**: Categorizes air quality (Good, Moderate, Unhealthy, etc.)
- **Interactive Dashboard**: Web-based interface for exploration and predictions
- **Comprehensive Analytics**: Historical trends, correlations, and insights

## 🎯 Features

### 1. Data Explorer
- Dataset overview and statistics
- Pollutant distribution analysis
- Correlation heatmaps
- Time series visualization

### 2. Predictions
- **Single Prediction**: Input pollutant values for instant AQI prediction
- **Batch Prediction**: Upload CSV files for bulk predictions
- Visual gauges and health impact indicators

### 3. Dashboard & Analytics
- Key performance indicators
- AQI trends over time
- Pollutant comparisons by category
- Monthly heatmaps

### 4. Model Performance
- Detailed metrics (MAE, RMSE, R², Accuracy, F1-Score)
- Model comparison
- Feature importance analysis

## 🛠️ Technology Stack

- **Python 3.8+**
- **Machine Learning**: scikit-learn, imbalanced-learn
- **Data Processing**: pandas, numpy
- **Visualization**: plotly, matplotlib, seaborn
- **Web App**: Streamlit
- **Models**: Random Forest, Logistic Regression, Gradient Boosting

## 📦 Installation

1. **Clone or download this project**

2. **Install required packages**:
```bash
pip install -r requirements.txt
```

3. **Train and save models**:
```bash
python train_and_save_models.py
```

This will:
- Download data from Google Drive
- Train regression and classification models
- Save models to `models/` directory

4. **Run the Streamlit app**:
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📊 Dataset

The dataset contains air quality measurements including:

- **Pollutants**: PM2.5, PM10, NO2, NH3, CO, SO2, O3, Benzene, Toluene
- **Temporal Features**: Year, Month, Day
- **Target Variables**: 
  - AQI (continuous value)
  - AQI_Bucket (categorical: Good, Moderate, Unhealthy, etc.)

Data is automatically fetched from Google Drive when running the training script.

## 🚀 Usage

### Training Models

Run the training script to create model files:
```bash
python train_and_save_models.py
```

### Running the Dashboard

Start the Streamlit application:
```bash
streamlit run app.py
```

### Making Predictions

**Single Prediction:**
1. Navigate to "Make Predictions" page
2. Enter pollutant values
3. Specify date information
4. Click "Predict AQI"

**Batch Prediction:**
1. Prepare CSV with columns: PM2.5, PM10, NO2, NH3, CO, SO2, O3, Benzene, Toluene, Year, Month, Day
2. Upload file in "Batch Prediction" tab
3. Download results

## 📁 Project Structure

```
ML/
├── app.py                      # Streamlit web application
├── train_and_save_models.py   # Model training script
├── ML_Project.ipynb            # Jupyter notebook with analysis
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── models/                     # Saved models (created after training)
    ├── regression_model.pkl
    ├── classification_model.pkl
    ├── scaler.pkl
    ├── label_encoder.pkl
    └── feature_names.txt
```

## 🎓 Model Details

### Regression Model
- **Algorithm**: Random Forest Regressor
- **Features**: 12 (9 pollutants + 3 temporal)
- **Metrics**: MAE, RMSE, R² Score
- **Hyperparameters**: Tuned via validation split

### Classification Model
- **Algorithm**: Random Forest Classifier
- **Preprocessing**: SMOTE for class imbalance
- **Metrics**: Accuracy, Macro F1-Score
- **Classes**: Multiple AQI categories

## 📈 AQI Categories

| AQI Range | Category | Color | Health Impact |
|-----------|----------|-------|---------------|
| 0-50 | Good | Green | Satisfactory |
| 51-100 | Moderate | Yellow | Acceptable |
| 101-150 | Unhealthy for Sensitive | Orange | Sensitive groups affected |
| 151-200 | Unhealthy | Red | General health effects |
| 201-300 | Very Unhealthy | Purple | Serious health effects |
| 301+ | Hazardous | Maroon | Emergency conditions |

## 🔍 Key Insights

- PM2.5 and PM10 are strong predictors of AQI
- Temporal patterns show seasonal variations
- SMOTE significantly improves minority class prediction
- Random Forest outperforms linear models

## 🎯 Future Enhancements

- [ ] Real-time API integration
- [ ] Geographic mapping of AQI
- [ ] LSTM/GRU for time series forecasting
- [ ] Mobile application
- [ ] Alert system for unhealthy AQI
- [ ] Multi-city comparison

## 📝 Notes

- This is an educational project for Masters-level ML course
- Predictions should not be used for critical health decisions
- Always refer to official air quality monitoring agencies

## 📄 License

This project is for educational purposes.

## 👨‍💻 Author

Masters Student - Machine Learning Program (2024-2025)

---

**Built with ❤️ using Python, Streamlit, and Scikit-learn**
