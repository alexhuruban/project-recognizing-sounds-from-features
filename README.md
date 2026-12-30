# project-recognizing-sounds-from-features

## Sound Classification Pipeline (MMANPS)

### Architecture
The project is structured as a Python package under `src/sound_classifier/`, separating audio loading, feature extraction, and training/evaluation:

- `src/sound_classifier/audio_io.py`: loads mono 8-bit PCM `.wav` files (`load_wav_mono`, `target_sr=16000`) and validates dataset size (`check_dataset_size`).
- `src/sound_classifier/features.py`: extracts a 6-feature time-domain and FFT vector (`RMS`, `Peak`, `Crest Factor`, `ZCR`, `Spectral Centroid`, `Band Energy`).
- `src/sound_classifier/classifier.py`: loads `data/train` and `data/test`, trains a `Pipeline` (`StandardScaler` + `LogisticRegression`), and prints test accuracy along with the `classification_report`.
- `data/train` and `data/test`: labeled `.wav` samples for `continuous` and `impulsive` classes.

### Running with `uv`
From the project root (`Huruban_Alex`) in PowerShell:

```powershell
$env:PYTHONPATH="src"
uv run --no-sync --link-mode=copy python -m sound_classifier.classifier