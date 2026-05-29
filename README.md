# F1 Race Result Prediction

Predicts Formula 1 race results as a **5-class classification** problem using historical race data from 2014-2023, to predict results for each round of the 2024 season:

| Class | Outcome |
|-------|---------|
| 0 | Podium (top 3) |
| 1 | Points finish (4 - 10) |
| 2 | Midfield (11 - 15) |
| 3 | Backmarker (16+) |
| 4 | DNF |

The models are evaluated with **rolling prediction**, which retrains the model with all available data before each 2024 race round to simulate real-world usage. For example, the first round of 2024 would only need data from 2014-2023, but the fifth round would need data from 2014-2023 and the first 4 rounds of the 2024 season.

### Models

There are five classifiers that are trained and compared: SVM, Logistic Regression, Random Forest, XGBoost, and MLP. A stacking ensemble (RF + XGBoost + MLP → Logistic Regression meta-learner) is also included. All of the models use `TimeSeriesSplit` cross-validation and `RandomizedSearchCV` hyperparameter tuning.

### Features

Seven engineered features are used after permutation importance analysis:

- `grid` - qualifying position
- `driver_standing_position` - championship position entering the race
- `constructor_standing_position` - team championship position
- `pit_stop_count` - number of pit stops
- `rolling_avg_finish_3` - driver's average finish over previous 3 races
- `grid_historical_avg_finish` - historical average finish from this grid slot
- `season_points_prev` - driver's cumulative season points before this race

---

### Setup

```bash
pip install -r requirements.txt
```

### Notebooks

Run in this order:

```bash
jupyter notebook
```

1. `main/eda.ipynb` -- EDA, feature engineering, correlation analysis
2. `main/model_runs.ipynb` -- Model training, hyperparameter tuning, evaluation, visualizations

After running `model_runs.ipynb`, run the **Save Models** cell (which is located right after the final comparison cell) to write the trained models to `models/`. This has to be done before launching the Streamlit app.

### Streamlit App

Interactive dashboard for exploring predictions without having to run the notebook.

```bash
streamlit run app.py
```

**Tabs:**
- **2024 Season Results** - select any model, filter by race, view per-round accuracy
- **Custom Prediction** - set race conditions with sliders and get class probability predictions from all 6 models simultaneously
- **Model Comparison** - metrics table, bar chart, and confusion matrix for every model
