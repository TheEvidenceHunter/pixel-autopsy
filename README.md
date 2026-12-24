# PIXEL AUTOPSY
[![DOI](https://zenodo.org)](https://doi.org)

AI MEDIA FORENSICS • TAMPERING DETECTION
## Screenshots
### 1. Multi-Channel & Luminance Gradient Inspection
![PIXEL AUTOPSY Channel Splitter](photo_2026-12-24_22-13-15.jpg)

### 2. Grad-CAM AI Tampering Heatmap (`Blink` Mode)
![PIXEL AUTOPSY AI Heatmap](photo_2026-12-24_22-13-26.jpg)

### 3. Interactive Forensic X-Ray Loupe
![PIXEL AUTOPSY X-Ray Lens](photo_2026-12-24_22-13-35.jpg)

## Read this first
This is a working screening tool, **not a validated or court-accredited system**.
- Thresholds are heuristic. No false-positive or false-negative rates are established.
- The 0-100 figure is an indicator score, **not a probability**.
- "No tampering indicators detected" does **not** mean authentic.
- The AI detector is a public pretrained model (Community Forensics ViT-S/384, MIT), downloaded once by
  `get_model.py`. In an independent benchmark (arXiv:2602.07814) it ranked first of those tested but
  still caught only about 35-42% of images from the newest commercial generators. A low score proves nothing.
- SynthID is not checked (it needs Google's detector).
- PRNU here is a noise-consistency test. It cannot attribute an image to a camera from a single file
  (`prnu.build_fingerprint` / `correlate` are there for reference-image work, not wired into the UI).

## Setup (Python 3.10+)
```bash
./run.sh                      # creates .venv, installs, serves http://127.0.0.1:8000
```
Windows:
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
`ffmpeg`/`ffprobe` on PATH is optional; without it video frames are sampled uniformly instead of at I-frames.
The UI loads its two fonts from Google Fonts and falls back to system fonts when offline.

## Structure
```
backend/main.py              API routes
backend/config.py            settings
backend/forensics/
  evidence.py                hashing, read-only isolation, hash-chained custody log
  pipeline.py                concurrent layer execution
  ela.py  prnu.py  fft_dct.py  cmfd.py  cfa_wavelet.py  luminance.py
  dl_classifier.py           EfficientNet-B0 / ResNet-50 + Grad-CAM
  video_analyzer.py          temporal consistency
  metadata_c2pa.py           EXIF, C2PA, generator markers, DQT, hex
  verdict.py                 rule-based fusion
  report_pdf.py              PDF export
frontend/                    vanilla HTML/CSS/JS (no build step)
training/train_classifier.py
tests/
```

## API
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/evidence` (`file`, `investigator`) | hash, isolate, lock |
| POST | `/api/evidence/{id}/analyze` | run all layers |
| GET | `/api/evidence/{id}/verify` | re-hash and check log chain |
| GET | `/api/evidence/{id}/custody` | custody record and log |
| GET | `/api/evidence/{id}/report.pdf` | PDF report |

## Verdict rules
- **Tampering / AI indicators**: a strong layer (declared provenance, copy-move, neural) flags, or two
  independent layer families flag.
- **Inconclusive**: one weaker indicator, or fewer than three layers applicable.
- **No indicators**: otherwise.

Correlated layers (PRNU and wavelet noise) count once. FFT alone can only reach "review".
Editing software in metadata is "review", not proof of deception.

## Neural detector
By default `python get_model.py` fetches the public detector (Windows: `run.bat` does this for you).
To replace it with your own model:
```bash
python training/train_classifier.py data --out weights.pt   # data/{train,val}/{authentic,manipulated}/
PA_WEIGHTS=weights.pt uvicorn backend.main:app
```
The first training run downloads ImageNet backbone weights. CUDA or Apple MPS is used when available.

## Configuration
| Variable | Default |
|---|---|
| `PA_DATA_DIR` | `./evidence_store` |
| `PA_MAX_UPLOAD_MB` | 300 |
| `PA_MAX_MEGAPIXELS` | 60 |
| `PA_WEIGHTS`, `PA_ARCH` | none, `efficientnet_b0` |
| `PA_ALLOWED_HOSTS` | `localhost,127.0.0.1` |

## Tests
```bash
pip install -r requirements-dev.txt && python -m pytest -q tests
python -m tests.make_samples samples      # known-answer files to try in the UI
```
The samples are small and synthetic. Passing them shows the code works, not that it is accurate on casework.
Tested on Linux, Python 3.13, CPU. GPU, macOS and Windows were not tested, and neither was a full training run.

## Reference comparison
Expert mode, "Reference" tab: add original photos from the suspected camera (30+ recommended, same pixel size).
Reports PRNU PCE, JPEG table and EXIF agreement. It cannot prove which camera took a picture.

## Measuring error rates
`python -m tests.benchmark DATA` with `DATA/authentic` and `DATA/manipulated` (100+ each, from sources like your
casework). Results appear in the UI and every later PDF report.

## Docker and Windows executable
`docker compose up --build` serves http://127.0.0.1:8000. `build_exe.bat` (after one `run.bat`) builds
`dist\\PixelAutopsy\\PixelAutopsy.exe` (a folder, not a single file). Neither build has been tested.

## Before any real casework
1. Add authentication and TLS (there is none; the server is meant for localhost).
2. Copy custody log hashes to external write-once storage. File permissions do not stop an administrator.
3. Validate every layer on a labelled dataset that resembles your cases, and record error rates.
4. Pin exact dependency versions and record them in your validation file.
