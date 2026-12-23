# Experiment settings (values are set inside src/train_flood.py)
- Split by year: train 2008-2018, validation 2019-2020, test 2021-2025
- Random split: 70/15/15 by day
- Input: 7 daily 8x8 IMERG grids; seeds 0-4
- Neural nets: Adam, learning rate 1e-3, batch 32, max 200 epochs, early stopping patience 20
- Random forest: 500 trees, min_samples_leaf 5, sqrt features, balanced_subsample
- Logistic regression: balanced class weight, C = 1
