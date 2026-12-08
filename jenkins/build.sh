#!/usr/bin/env bash
# Jenkins "Execute shell" step (paste this whole file into the job).
# Needs bindings: KAGGLE_JSON (secret file), DOCKERHUB_USER / DOCKERHUB_TOKEN (username+password).
set -euo pipefail

ROLL=fa23-bcs-103
APP_URL="${APP_URL:-http://localhost:8000}"
CONTAINER=food101-app
KERNEL_SLUG=${ROLL}-food101-train
BATCH_DS=${ROLL}-batches
CKPT_DS=${ROLL}-ckpt
DOCKER_REPO="${DOCKERHUB_USER}/${ROLL}-food101"
TIMEOUT_MIN=40

export KAGGLE_CONFIG_DIR="$(mktemp -d)"
W="$(mktemp -d)"
trap 'rm -rf "$KAGGLE_CONFIG_DIR" "$W"' EXIT
cp "$KAGGLE_JSON" "$KAGGLE_CONFIG_DIR/kaggle.json"
chmod 600 "$KAGGLE_CONFIG_DIR/kaggle.json"
KUSER=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["username"])' "$KAGGLE_CONFIG_DIR/kaggle.json")

meta() {  # meta <dir> <slug>
  printf '{"title": "%s", "id": "%s/%s", "licenses": [{"name": "CC0-1.0"}]}\n' "$2" "$KUSER" "$2" > "$1/dataset-metadata.json"
}

echo "== 1. Look for a new batch file"
BATCH=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' | tail -n 1 || true)
if [ -z "$BATCH" ]; then
  echo "No new or changed batch in data/ - nothing to do."
  exit 0
fi
BATCH_NAME=$(basename "$BATCH" .csv)
echo "Batch: $BATCH ($BATCH_NAME)"

mkdir -p "$W/batch"
cp "$BATCH" "$W/batch/"
echo "$BATCH_NAME" > "$W/batch/latest.txt"
meta "$W/batch" "$BATCH_DS"
kaggle datasets version -p "$W/batch" -m "$BATCH_NAME (Jenkins build $BUILD_NUMBER)"
sleep 20
for i in $(seq 1 60); do
  S=$(kaggle datasets status "$KUSER/$BATCH_DS" 2>&1 || true)
  echo "dataset status: $S"
  echo "$S" | grep -qi ready && break
  echo "$S" | grep -qi error && { echo "Dataset upload failed"; exit 1; }
  sleep 15
done

echo "== 2. Start retraining on Kaggle (GPU T4 x2)"
cp -r kaggle "$W/kernel"
sed -i "s/YOUR_KAGGLE_USERNAME/$KUSER/g" "$W/kernel/kernel-metadata.json"
kaggle kernels push -p "$W/kernel" --accelerator NvidiaTeslaT4

echo "== 3. Wait for the run (timeout ${TIMEOUT_MIN} min)"
DEADLINE=$(( $(date +%s) + TIMEOUT_MIN * 60 ))
while true; do
  sleep 30
  S=$(kaggle kernels status "$KUSER/$KERNEL_SLUG" 2>&1 || true)
  L=$(echo "$S" | tr 'A-Z' 'a-z')
  echo "$(date +%T) $S"
  if echo "$L" | grep -qE 'status "?([a-z]+\.)?complete'; then break; fi
  if echo "$L" | grep -qE 'status "?([a-z]+\.)?(error|cancel)'; then echo "Kaggle run failed"; exit 1; fi
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then echo "Kaggle run timed out"; exit 1; fi
done

echo "== 4. Download model.pt and metrics.json"
mkdir -p "$W/out"
kaggle kernels output "$KUSER/$KERNEL_SLUG" -p "$W/out" -o
test -f "$W/out/model.pt" && test -f "$W/out/metrics.json" || { echo "Kaggle output missing"; exit 1; }
python3 - "$W/out/metrics.json" "build-$BUILD_NUMBER" "$BATCH_NAME" <<'PY'
import json, sys
p = sys.argv[1]; m = json.load(open(p))
m["model_version"] = sys.argv[2]; m["trained_on_batch"] = sys.argv[3]
json.dump(m, open(p, "w"), indent=2); print("new metrics:", json.dumps(m))
PY

echo "== 5. Gate"
NEW_ACC=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["accuracy"])' "$W/out/metrics.json")
OLD_ACC=$(curl -s --max-time 15 "$APP_URL/accuracy" | python3 -c '
import sys, json
try: print(float(json.load(sys.stdin)["accuracy"]))
except Exception: print(0)')
echo "new accuracy = $NEW_ACC, running app accuracy = $OLD_ACC"
if ! python3 -c "import sys; sys.exit(0 if float('$NEW_ACC') > float('$OLD_ACC') else 1)"; then
  echo "model rejected"
  exit 0
fi

mkdir -p "$W/ckpt"
cp "$W/out/model.pt" "$W/out/metrics.json" "$W/ckpt/"
meta "$W/ckpt" "$CKPT_DS"
kaggle datasets version -p "$W/ckpt" -m "build-$BUILD_NUMBER acc=$NEW_ACC" || echo "WARNING: checkpoint upload failed"

rm -rf model && mkdir model
cp "$W/out/model.pt" "$W/out/metrics.json" model/
docker build -t "$DOCKER_REPO:build-$BUILD_NUMBER" -t "$DOCKER_REPO:latest" .
echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
docker push "$DOCKER_REPO:build-$BUILD_NUMBER"
docker push "$DOCKER_REPO:latest"
docker logout

docker rm -f "$CONTAINER" || true
docker run -d --name "$CONTAINER" --restart always -p 8000:8000 "$DOCKER_REPO:build-$BUILD_NUMBER"
for i in $(seq 1 40); do
  curl -sf "$APP_URL/accuracy" | grep -q "build-$BUILD_NUMBER" && break
  sleep 3
done
curl -s "$APP_URL/accuracy"; echo
echo "model deployed"
