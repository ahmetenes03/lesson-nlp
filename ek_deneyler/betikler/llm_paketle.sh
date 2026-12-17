#!/usr/bin/env bash
# LLM sıfır atış bittikten sonra: puanla, güven aralığını hesapla, metinsiz sonuçları tek zip'e koy.
#   bash ~/nlp-ek/betikler/llm_paketle.sh
# LLM işi sürüyorsa bitmesini bekler (terminal açık kalmalı). Çıktı: ~/Downloads/llm_sonuclari_<tarih_saat>.zip
# Zip'te şikayet metni yok: tahminler yalnız kayıt kimliği + olasılık; puan tabloları; log; betikler.
set -u -o pipefail
E=$HOME/nlp-ek
PY=$HOME/anaconda/bin/python  # pandas bu ortamda

if pgrep -f "betikler/llm_kuyruk[.]sh" >/dev/null; then
  echo "LLM işi sürüyor, bitmesini bekliyorum ($(date +%H:%M))..."
  while pgrep -f "betikler/llm_kuyruk[.]sh" >/dev/null; do sleep 60; done
fi
grep -E "^(===|dev:|test:|hepsi|atla)|Error|error" $E/sonuc/llm.log

M=""; G=""
for m in qwen3_8b llama31_8b; do
  if [ ! -f $E/sonuc/llm/$m/meta.json ]; then echo "UYARI: $m çıktısı yok, atlandı ($E/sonuc/llm.log'a bakın)"; continue; fi
  M="$M $m=$E/sonuc/llm/$m"
  G="$G $m=$E/sonuc/llm/$m/test_tahmin.jsonl ${m}_11secenek=$E/sonuc/llm/$m/test_tahmin11.jsonl"
done
[ -z "$M" ] && { echo "Hiç LLM çıktısı yok, çıkıyorum."; exit 1; }

B='berturk_metin_markasiz_L512_yz_ce_s?/test_tahmin.jsonl'
echo; echo "=== Puanlama ==="
$PY -I $E/betikler/llm_puanla.py --repo $HOME/lesson-nlp --paket $E/paket/dosyalar \
  --cikti $E/sonuc/llm_puan.json $M | tee $E/sonuc/llm_puan.txt || exit 1
echo; echo "=== Güven aralıkları (konu, TF-IDF'e göre) ==="
$PY -I $E/betikler/guven_araligi.py --repo $HOME/lesson-nlp --paket $E/paket/dosyalar --cikti $E/sonuc/guven_llm.json \
  "tfidf=$E/sonuc/tfidf/temel/test_tahmin.jsonl" "berturk_ana=$HOME/lesson-nlp/outputs/$B" \
  "berturk_tfidf_ayiklama=$E/temiz_py0.3/outputs/$B" $G | tee $E/sonuc/guven_llm.txt || exit 1

Z=$HOME/Downloads/llm_sonuclari_$(date +%Y%m%d_%H%M).zip
cd $E && zip -qr $Z sonuc/llm sonuc/llm.log sonuc/llm_puan.json sonuc/llm_puan.txt sonuc/guven_llm.json \
  sonuc/guven_llm.txt betikler/llm_sifir_atis.py betikler/llm_puanla.py betikler/llm_kuyruk.sh betikler/llm_paketle.sh \
  || exit 1
echo; echo "HAZIR: $Z"
echo "Şikayet metni içermez. Bu dosyayı Emre'ye gönderin."
