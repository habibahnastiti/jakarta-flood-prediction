# Next-Day Flood Prediction in Jakarta From Satellite Rainfall

Task: predict whether DKI Jakarta floods on day d+1 from IMERG rainfall of the previous seven days.

## Team
- Mirza Azfar Faiz (5003241102)
- Nur Habibah Putri Nastiti (5003241158)  
Department of Statistics, Institut Teknologi Sepuluh Nopember

## Setup
Python 3.13. A GPU is recommended (we used an NVIDIA Tesla T4 on Google Colab).

    pip install -r requirements.txt

## Reproduce (run from the repository root)

    # Tables IV and V (and random-split results)
    python src/train_flood.py --data data --out results
    # Final Run sensitivity
    python src/train_flood.py --data data --out results_final --rain imerg_final_wib_daily.npz --splits temporal
    # Table VI
    python src/protocol_reeval.py --data data --out results_protocol
    # Section IV-D (Early vs Final on the same days) and IV-E (rain diagnostics)
    python src/secondary_analyses.py
    # Figures 1-4 (written to results/figures; needs no GPU)
    python src/make_figures.py

Table VII is taken from results/test_flood_days_detected.csv, the saved probabilities in results/runs and the rainfall data.

Fig. 1 draws the boundaries in data/geo/study_area.geojson. To rebuild that file from the raw
HydroBASINS level-12 shapefile and the OpenStreetMap city boundaries, see src/prepare_geo.py
(needs `pip install shapely pyshp`).

## Data sources
- Rainfall: NASA GPM IMERG V07 Early and Final Run, https://gpm.nasa.gov/data/imerg
- Flood records: BNPB DIBI, https://dibi.bnpb.go.id/ (accessed 21 December 2026)
- Catchment weights and Fig. 1 boundaries: OpenStreetMap (https://www.openstreetmap.org, © OpenStreetMap contributors, ODbL 1.0) and HydroBASINS level 12 (https://www.hydrosheds.org, Lehner & Grill 2013, CC BY 4.0)

The license in LICENSE covers the code only. The data keep the terms of their providers.

