#!/usr/bin/env bash
# Yerel LLM sıfır atış: Qwen3-8B ve Llama-3.1-8B-Instruct (ikisi de makinede indirilmiş), dev + test.
#   nohup bash ~/nlp-ek/betikler/llm_kuyruk.sh > ~/nlp-ek/sonuc/llm.log 2>&1 &
# Ayıklama işi sürüyorsa onun bitmesini bekler. Biten model atlanır. Repo koduna dokunmaz.
set -u -o pipefail
PY=~/anaconda/envs/nlp/bin/python
E=~/nlp-ek
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1

while pgrep -f "betikler/bagimsiz_temizlik[.]sh" >/dev/null; do sleep 60; done
bos=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
echo "başlangıç $(date); GPU boş bellek ${bos} MiB"
[ "$bos" -lt 20000 ] && { echo "GPU'da 20 GB boş yer yok (başkası kullanıyor olabilir), çıkıyorum"; exit 1; }

# Ön ek model başına yalnız biçime uyumla seçildi (llm_sifir_atis.py başındaki nota bakın)
for m in "Qwen/Qwen3-8B qwen3_8b" "meta-llama/Llama-3.1-8B-Instruct llama31_8b Cevap:"; do
  set -- $m
  on_ek=${3:-}
  [ -f $E/sonuc/llm/$2/meta.json ] && { echo "atla $2"; continue; }
  echo "=== $2 $(date +%H:%M) ==="
  $PY -I $E/betikler/llm_sifir_atis.py --repo ~/lesson-nlp --model $1 --cikti $E/sonuc/llm/$2 --on-ek "$on_ek" 2>&1 \
    | grep -v "Loading weights" || exit 1
done
echo "hepsi bitti: $(date)"
