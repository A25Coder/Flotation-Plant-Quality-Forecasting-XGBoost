# Real-Time Flotation Plant Quality Forecasting Engine (XGBoost)

A high-performance machine learning regression pipeline engineered to forecast final chemical silica impurities from streaming industrial sensor operations. This system handles temporal synchronization across mixed data frequencies while mitigating data leakage configurations.

## 🚀 Key Performance Deliverables
* **Predictive Accuracy:** Mean Absolute Error (MAE) of **0.8829%** Silica Impurity.
* **Volume Scalability:** Processed **737,453 consecutive historical data records**.
* **Operational Value:** Provides plant control operators with an early **1-to-2-hour process optimization warning window**.

## 🛠️ Technical Stack & Frameworks
* **Core Language:** Python
* **Machine Learning Engine:** XGBoost Regressor
* **Data Orchestration:** Pandas, NumPy, Scikit-Learn
* **UI Visualization:** Streamlit, Matplotlib, Patches

## 📁 Repository Structure
* `scripts/train_xgboost.py`: Automated pipeline handler executing character sanitizations, multi-frequency mean temporal downsampling, feature isolation, and model training.
* `scripts/app_mining.py`: Interactive user dashboard allowing engineers to modify physical telemetry dials and watch predictive outputs render on screen.

## ⚙️ Data Engineering Highlights
1. **String Token Sanitization:** Automatically translates European comma decimal indicators and quote-wrapped telemetry values into operational floats.
2. **Temporal Downsampling:** Aggregates noisy 20-second mechanical telemetry pulses into stable hourly blocks using group mean-pooling to sync with manual lab logs.
3. **Data Leakage Shielding:** Programmatically strips the highly correlated final `% Iron Concentrate` columns, forcing the neural tree to map deep physical plant settings (air flow, cell pulp levels) natively.



<img width="1189" height="590" alt="image" src="https://github.com/user-attachments/assets/2333db56-633a-461c-a124-e5e8c9468f68" />
