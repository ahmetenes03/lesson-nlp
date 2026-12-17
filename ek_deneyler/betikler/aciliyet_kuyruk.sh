#!/usr/bin/env bash
# Temiz verili BERTurk sırası (ve kullanıcının deney_gpu işi) bitince aciliyet BERTurk'ü çalıştırır.
set -u -o pipefail
while pgrep -f "berturk_temiz.sh" >/dev/null || pgrep -f "sikayet.deney_gpu calistir" >/dev/null; do sleep 60; done
echo "başlıyorum: $(date)"
cd ~/lesson-nlp || exit 1
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 ~/anaconda/envs/nlp/bin/python -I ~/nlp-ek/betikler/aciliyet_berturk.py \
  --cikti ~/nlp-ek/sonuc/aciliyet_berturk 2>&1 | grep -v -i "warning\|UNEXPECTED\|MISSING\|Notes:\|^- \|LOAD REPORT\|^Key \|^---\|^classifier\|^bert\.pooler"
echo "bitti: $(date)"
