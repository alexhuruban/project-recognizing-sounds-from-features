# project-recognizing-sounds-from-features

## Sound Classification Pipeline (MMANPS)

### Architecture
The project is structured as a Python package under `src/sound_classifier/`, separating audio loading, feature extraction, and training/evaluation:

- `src/sound_classifier/audio_io.py`: loads WAV audio as mono `float32` at the requested sample rate (`load_wav_mono`, default `target_sr=16000`) and checks dataset size (`check_dataset_size`).
- `src/sound_classifier/features.py`: extracts a 6-feature time-domain and FFT vector (`RMS`, `Peak`, `Crest Factor`, `ZCR`, `Spectral Centroid`, `Band Energy`).
- `src/sound_classifier/classifier.py`: loads `data/train` and `data/test`, trains a `Pipeline` (`StandardScaler` + `LogisticRegression`), and prints test accuracy along with the `classification_report`.
- `data/train` and `data/test`: labeled `.wav` samples for `continuous` and `impulsive` classes. Train has 2 `continuous` and 3 `impulsive` samples; test has 2 `continuous` and 1 `impulsive` sample.

### Running with `uv`
From the project root (`Huruban_Alex`) in PowerShell:

```powershell
$env:PYTHONPATH="src"
uv run --locked --link-mode=copy python -m sound_classifier.classifier
```

### Results and Observations
On the current split (**5 train**, **3 test**), the baseline reaches **66.67%** test accuracy (2/3 correct):

| File (`data/test`) | True label | Predicted |
| :--- | :---: | :---: |
| `car_x.wav` | `continuous` | `impulsive` |
| `disconnect_x.wav` | `continuous` | `continuous` |
| `glass_shatter_c.wav` | `impulsive` | `impulsive` |

- **Metrics:** `macro avg F1 = 0.67`, `weighted avg F1 = 0.67` (`continuous`: precision `1.00`, recall `0.50`; `impulsive`: precision `0.50`, recall `1.00`).
- **Limitations:** `car_x.wav` has a high `Crest Factor` (`13.32`), `ZCR` (`0.2978`), and `Band Energy` (`0.4400`) closer to `impulsive` after `StandardScaler`, and a 5/3 split has high variance. Larger datasets, cross-validation, and model comparisons are left for future work.