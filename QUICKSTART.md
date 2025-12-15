# Quick Start Guide - AQI Prediction System

## Step-by-Step Instructions

### 1. Install Dependencies
Open PowerShell in this directory and run:
```powershell
pip install -r requirements.txt
```

### 2. Train and Save Models
This downloads data and creates model files:
```powershell
python train_and_save_models.py
```

Wait for completion (you'll see ✅ messages for each saved model)

### 3. Launch the Dashboard
```powershell
streamlit run app.py
```

Your browser will automatically open to http://localhost:8501

## Troubleshooting

**If streamlit command not found:**
```powershell
python -m streamlit run app.py
```

**If models not loading:**
Make sure you ran step 2 first. Check that `models/` folder was created.

**If data won't download:**
Check your internet connection. The data is fetched from Google Drive.

## For Your Presentation

### Key Highlights to Mention:
1. **Dual Approach**: Both regression (exact AQI) and classification (categories)
2. **SMOTE**: Handles class imbalance in classification
3. **Interactive Dashboard**: Professional visualization with Plotly
4. **Real-time Predictions**: Single and batch prediction capabilities
5. **Comprehensive EDA**: Multiple visualization types for insights

### Demo Flow Suggestion:
1. Start with Home page - explain project
2. Data Explorer - show data quality and patterns
3. Make Predictions - live demo with sample values
4. Dashboard - show KPIs and trends
5. Model Performance - discuss metrics
6. About - wrap up with methodology

### Sample Input Values for Demo:
- PM2.5: 75.0
- PM10: 150.0
- NO2: 45.0
- NH3: 25.0
- CO: 2.5
- SO2: 15.0
- O3: 60.0
- Benzene: 3.0
- Toluene: 8.0
- Year: 2024, Month: 12, Day: 1

This should give you a "Moderate" AQI around 100-120.

Good luck with your presentation! 🎓
