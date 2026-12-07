This project will investigate the vulnerability of sensor-based ML systems to short, attacker-selected bursts of impulsive interference. Students will evaluate two compact time-series classifiers using bounded perturbations generated from Gaussian and α-stable distributions. The threat model will explicitly limit affected sensor channels, burst duration, maximum amplitude, and model queries. Experiments will compare random disturbances with attacker-selected burstplacement and distribution parameters, followed by evaluation of a simple defense such as median filtering. Using subject-separated training and test data, the intended contribution is a clearly specified sensor-tampering threat model and an assessment of whether adversarial
selection creates additional vulnerability beyond random corruption.

We start by using the UCI Smartphone-Based Recognition of Human Activities and PosturalTransitions—raw accelerometer and gyroscope recordings from 30 participants at 50Hz. Use the RawData/ files to inject bursts before preprocessing.

The project is currently structured like this:

.
├── AGENTS.md
├── README.md
├── check_pipeline.py
├── dataset
├── environment.yml
├── featurize_perturbed.py
├── har_utils.py
├── logs
├── migrate_features_to_parquet.py
├── output
├── perturb_data.py
├── perturbed_data
├── pipeline_diagnostics.py
├── process_data_fixed.py
├── __pycache__
├── run_featurize_perturbed.sh
├── run_perturb_data.sh
├── run_process_data.sh # Emulates (not perfectly) the creation of features from the original feature processing
└── train_model.py

And within the subfolders:
.
├── dataset
│   ├── RawData
│   ├── Test
│   └── Train
├── logs
│   ├── featurize_logs
│   └── perturb_logs
├── output
│   ├── har_features_scaled.parquet
│   └── scaler_minmax.csv
└── perturbed_data
    ├── manifest.csv
    └── <config_id>
        ├── RawData
        ├── bursts.csv
        ├── config.json
        └── features
            └── har_features_scaled.parquet

RawData has accelerometer and gyroscopic data (3 axes each).