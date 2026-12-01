| Model | MAE | RMSE | R² | Skill vs persistence |
|---|---|---|---|---|
| Persistence | 14.2% | 17.7% | 0.398 | +0.0% |
| Smart persistence | 10.6% | 14.9% | 0.574 | +25.3% |
| Linear regression | 9.1% | 12.7% | 0.688 | +35.5% |
| **LightGBM (tuned)** | 9.1% | 12.8% | 0.684 | +36.0% |

| Nominal | Quantile regression coverage | Mean width | Conformal (CQR) coverage | Mean width |
|---|---|---|---|---|
| 90% | 89.5% | 36.4% | 94.9% | 42.5% |
| 80% | 78.0% | 27.6% | 81.7% | 28.6% |
| 50% | 50.1% | 14.6% | 51.9% | 15.2% |

| Regime | Share | Persistence MAE | LightGBM MAE | 90% coverage |
|---|---|---|---|---|
| clear | 12% | 17.2% | 7.5% | 86.3% |
| partly cloudy | 69% | 15.3% | 10.0% | 92.2% |
| overcast | 19% | 13.3% | 11.5% | 78.3% |
