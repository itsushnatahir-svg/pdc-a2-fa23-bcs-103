# pdc-a2-fa23-bcs-103 — Food-101 classifier (PDC Assignment 2)

ResNet-50 fine-tuned on Food-101 with DistributedDataParallel on Kaggle GPU T4 x2,
served by a Flask app in Docker on AWS EC2, retrained and redeployed by Jenkins
whenever a new `data/batch_XX.csv` is pushed.

| Path | What |
|---|---|
| `config/FA23-BCS-103.json` | my split config |
| `split.py` | instructor's split script (unchanged) |
| `kaggle/train.py`, `kaggle/kernel-metadata.json` | Kaggle training (first run + retrain) |
| `app/` | Flask service: `GET /accuracy`, `POST /predict` |
| `Dockerfile` | CPU image with model.pt + metrics.json |
| `jenkins/build.sh` | Jenkins Execute-shell step |
| `data/` | data batches (`image_id,label`) |

Docker Hub: `<user>/fa23-bcs-103-food101` (tags `latest`, `build-N`).
