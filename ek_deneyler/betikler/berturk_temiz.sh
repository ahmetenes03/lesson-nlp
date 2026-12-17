#!/usr/bin/env bash
# Temiz varyantlarda BERTurk (repodaki "ana" planıyla aynı ayarlar), 5 seed. Repo koduna dokunmaz:
# her varyant klasöründe cwd olarak çalışır, sikayet paketini PYTHONPATH'ten alır.
# Önce kullanıcının deney_gpu işinin bitmesini bekler (GPU belleği paylaşılmasın).
set -u -o pipefail
PY=~/anaconda/envs/nlp/bin/python
export PYTHONPATH=~/lesson-nlp HF_HUB_DISABLE_IMPLICIT_TOKEN=1
while pgrep -f "sikayet.deney_gpu calistir" >/dev/null; do sleep 60; done
echo "GPU işi bitti, başlıyorum: $(date)"
for v in temiz_cl temiz_py0.3 temiz_py0.5; do
  for s in 1 2 3 4 5; do
    cd ~/nlp-ek/$v || exit 1
    ad=berturk_metin_markasiz_L512_yz_ce_s$s
    [ -f outputs/$ad/test_tahmin.jsonl ] && { echo "atla $v $ad"; continue; }
    echo "=== $v seed $s $(date +%H:%M) ==="
    $PY -m sikayet.model_berturk --model dbmdz/bert-base-turkish-cased --alan metin_markasiz --max-len 512 \
      --epoch 4 --lr 3e-5 --batch 16 --birikim 1 --kayip ce --secim yz --seed $s --agirlik-yok 2>&1 \
      | grep -v "batch .*/" || exit 1
  done
done
echo "hepsi bitti: $(date)"
