# India's Monsoon Rainfall Prediction

Forecasting India's June–September monsoon rainfall from Pacific and Indian Ocean signals observed by the **end of May**, using 76 years of official data (1951–2026).

**Live website:** Overview · Database · Dataset Explorer · Algorithm (model, flowchart, pseudocode, run it live) · What-if Predictor · Model Comparison · Explain a Year (SHAP)

## Database

| Data | Organisation | Years | Link |
|---|---|---|---|
| All-India monsoon rainfall, June–September (% departure from LPA) | IMD | 1951–2025 | https://mausam.imd.gov.in/responsive/ismr_departure.php |
| 2026 season-end rainfall (87% of LPA) | IMD | 2026 | https://mausam.imd.gov.in/Forecast/marquee_data/Salient_Features_SW_MONSOON%20_2026_30_sep.pdf |
| Niño 3.4 SST anomaly, monthly (ERSST v6) | NOAA PSL | 1951–2026 | https://psl.noaa.gov/data/correlation/nina34.anom.data |
| Oceanic Niño Index (ONI) | NOAA CPC | 1951–2026 | https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt |
| Indian Ocean Dipole Mode Index (HadISST 1.1) | NOAA PSL | 1951–2026 | https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data |
| Southern Oscillation Index | NOAA CPC (via PSL) | 1951–2026 | https://psl.noaa.gov/data/correlation/soi.data |

The files in `raw/` are exact copies of these sources (checked with checksums). Nothing is typed in by hand, estimated, interpolated or calculated from rainfall. Every model input is known by the end of May, before the rain it predicts.

## Model

Ridge regression on 10 standardised end-of-May ocean signals (May value, March–May mean and February→May trend of Niño 3.4, IOD and SOI, plus the March–May ONI):

```
rainfall % = b + Σ βj · zj          zj = (xj − μj) / σj
drought risk = Φ((90 − rainfall) / s)   s = leave-one-year-out error
```

Tested with leave-one-year-out (1951–2025), a 1951–2010 / 2011–2025 time split, and a true 2026 forecast (trained on 1951–2025 only): **90.4% forecast vs 87.4% actual, 48% drought risk.**

## Run it yourself

```bash
pip install -r requirements.txt
python build_data.py       # raw/ -> data/monsoon_dataset_1951_2026.csv
python build_results.py    # validation tables -> results/results.json (about 1 minute)
streamlit run app.py
```

`notebook/monsoon_prediction_real_data.ipynb` is a self-contained Google Colab version that downloads the NOAA files live and reproduces the same results. The neural-network row can differ in the second decimal because that model is numerically unstable on 75 data points.
