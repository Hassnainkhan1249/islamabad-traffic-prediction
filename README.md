# Islamabad Smart Traffic Prediction

A machine-learning dashboard (Streamlit) that predicts **traffic congestion (Low / Medium / High)** at six
Islamabad junctions from the time of day, day type and location, and compares three classifiers.

AI/ML course project, BS Computer Engineering, Bahria University Islamabad.

![Model comparison](figures/figure_model_comparison.png)

## Dataset

`dataset.csv`: hourly vehicle counts for six locations (Blue Area, Faizabad Interchange, Zero Point,
Islamabad Expressway, Peshawar Mor, Kashmir Highway).

| Column | Meaning |
|---|---|
| DateTime | Hourly timestamp |
| Junction / Location | Junction ID and name |
| Vehicles | Vehicle count in that hour |
| Weather | Weather flag |

The vehicle count is turned into a **Traffic** label (Low / Medium / High) using percentile thresholds,
and the features used are **hour of day**, **weekday/weekend** and **junction**.

## Models

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| K-Nearest Neighbours (k = 5) | 85.03 % | 85.14 % | 85.03 % | 85.06 % |
| Decision Tree | 86.77 % | 87.03 % | 86.77 % | 86.82 % |
| Random Forest (100 trees) | 86.77 % | 87.03 % | 86.77 % | 86.82 % |

80/20 stratified split, `random_state=42` (see `evaluation.py`). Decision Tree and Random Forest score
the same because the feature space is small (24 hours × 2 day types × 6 junctions), so both learn
the same splits.

## Dashboard

- Pick a time, weekday/weekend and location → predicted congestion level with travel advice
- Accuracy of each model side by side
- Analytics: hourly traffic trend and average traffic per location

## Figures

| Hourly trend | Average by location | Confusion matrix |
|---|---|---|
| ![](figures/figure_hourly_trend.png) | ![](figures/figure_location_average.png) | ![](figures/figure_confusion_matrix.png) |

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py          # dashboard
python evaluation.py          # regenerates model_metrics.csv and figures
```

## Files

```
app.py              Streamlit dashboard (training + prediction UI)
evaluation.py       Offline evaluation: metrics table and figures
dataset.csv         Hourly traffic data
model_metrics.csv   Saved evaluation results
figures/            Charts used in the report
```
