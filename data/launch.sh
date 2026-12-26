#!/usr/bin/env bash
# RecZoo downloads. Bash 3.2+, curl, python3. No Hugging Face account needed.
set -euo pipefail
cd "$(dirname "$0")"
endpoint="${HF_ENDPOINT:-https://huggingface.co}"
python="${PYTHON:-python3}"
action=download
extract=0
prepare=0
names=()
usage() {
  cat <<'HELP'
bash data/launch.sh [amazon|taobaoads|kuaivideo|all ...] [options]
  default         download and verify all three archives (4.84 GB)
  --check         verify existing ZIPs without using the network
  --extract       also unpack the raw archives into data/raw/<dataset>
  --prepare       also build LoopCTR's data/processed/<dataset>/*.pkl
  --help          print this message
Optional environment variables: HF_ENDPOINT, PYTHON
HELP
}
for arg in "$@"; do
  case "$arg" in
    amazon|taobaoads|kuaivideo) names+=("$arg");;
    taobao|taobaoad|taobao_ads) names+=("taobaoads");;
    kuai) names+=("kuaivideo");;
    all) names=(amazon taobaoads kuaivideo);;
    --check) action=check;;
    --extract) extract=1;;
    --prepare) prepare=1;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown argument: $arg" >&2; usage >&2; exit 2;;
  esac
done
if [[ ${#names[@]} == 0 ]]; then names=(amazon taobaoads kuaivideo); fi
verify() {
  "$python" - "$1" "$2" <<'PY'
import hashlib,sys
digest=hashlib.sha256()
with open(sys.argv[1],'rb') as f:
    for b in iter(lambda:f.read(4194304),b''):
        digest.update(b)
sys.exit(0 if digest.hexdigest()==sys.argv[2] else 1)
PY
}
for name in "${names[@]}"; do
  case "$name" in
    amazon) id=AmazonElectronics_x1;;
    taobaoads) id=TaobaoAd_x1;;
    kuaivideo) id=KuaiVideo_x1;;
  esac
  file="$id.zip"
  hash="$(awk -v file="$file" '$2==file {print $1}' SHA256SUMS)"
  [[ ${#hash} == 64 ]] || { echo "Missing checksum for $file" >&2; exit 1; }
  if [[ -f "$file" ]]; then
    verify "$file" "$hash" || { echo "Checksum mismatch: $file. Move it aside and retry." >&2; exit 1; }
  elif [[ "$action" == check ]]; then
    echo "Missing archive: $file" >&2; exit 1
  else
    url="${endpoint%/}/datasets/reczoo/$id/resolve/main/$file"
    echo "Downloading $url"
    part="$file.part"
    if [[ ! -f "$part" ]] || ! verify "$part" "$hash"; then
      curl --fail --location --show-error --retry 5 --retry-delay 3 --connect-timeout 30 \
        --continue-at - --output "$part" "$url" || {
          rc=$?
          if [[ "$rc" != 33 && "$rc" != 36 ]]; then exit "$rc"; fi
          echo "Server does not support resume. Retrying from the beginning."
          curl -fL --retry 5 --retry-delay 3 --connect-timeout 30 --output "$part" "$url"
        }
      if ! verify "$part" "$hash"; then
        mv "$part" "$part.invalid.$(date +%s)"
        echo "Checksum mismatch for $file, moved download aside. Retry with the original HF_ENDPOINT." >&2
        exit 1
      fi
    fi
    mv "$part" "$file"
  fi
  echo "SHA256 OK  $file"
  if [[ $extract == 1 ]]; then
    mkdir -p "raw/$name"
    "$python" -m zipfile -e "$file" "raw/$name"
    echo "Unpacked raw/$name/"
  fi
  if [[ $prepare == 1 ]]; then
    "$python" -u prepare.py "$name"
  fi
done
