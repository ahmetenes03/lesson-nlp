#!/usr/bin/env bash
# Monday 4090 queue (Emre): two BERTurk runs, 5 seeds each, same settings as the "ana" plan
# (berturk_temiz.sh). Repo code is not changed: each variant folder is the cwd, `sikayet` comes from PYTHONPATH.
#   1) rastgele_py0.3 : random-removal control (rastgele_ayiklama.py)
#   2) yz_egitim      : AI training labels (yz_varyant.py, needs yz_train_etiket.jsonl next to this script)
# Usage:  bash rastgele_kuyruk.sh            (~1 h per variant on the 4090)
set -u -o pipefail
PY=~/anaconda/envs/nlp/bin/python
B=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=~/lesson-nlp HF_HUB_DISABLE_IMPLICIT_TOKEN=1

[ -d ~/nlp-ek/rastgele_py0.3 ] || $PY "$B/rastgele_ayiklama.py" --repo ~/lesson-nlp --cikti ~/nlp-ek/rastgele_py0.3 || exit 1
if [ -f "$B/yz_train_etiket.jsonl" ] && [ ! -d ~/nlp-ek/yz_egitim ]; then
  $PY "$B/yz_varyant.py" --repo ~/lesson-nlp --etiket "$B/yz_train_etiket.jsonl" --cikti ~/nlp-ek/yz_egitim || exit 1
fi

for v in rastgele_py0.3 yz_egitim; do
  [ -d ~/nlp-ek/$v ] || { echo "skip $v (folder missing)"; continue; }
  for s in 1 2 3 4 5; do
    cd ~/nlp-ek/$v || exit 1
    ad=berturk_metin_markasiz_L512_yz_ce_s$s
    [ -f outputs/$ad/test_tahmin.jsonl ] && { echo "skip $v $ad"; continue; }
    echo "=== $v seed $s $(date +%H:%M) ==="
    $PY -m sikayet.model_berturk --model dbmdz/bert-base-turkish-cased --alan metin_markasiz --max-len 512 \
      --epoch 4 --lr 3e-5 --batch 16 --birikim 1 --kayip ce --secim yz --seed $s --agirlik-yok 2>&1 \
      | grep -v "batch .*/" || exit 1
  done
done
echo "done: $(date). Bring back ~/nlp-ek/{rastgele_py0.3,yz_egitim}/outputs/ and rastgele_ayiklama.json (no text inside)."
