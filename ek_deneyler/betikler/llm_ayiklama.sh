#!/usr/bin/env bash
# LLM (Qwen3-8B, sıfır atış) üçüncü ayıklayıcı: train'de konu olasılığı -> aynı kurallarla ayıklama -> TF-IDF ve
# BERTurk (5 seed) yeniden eğitim -> puanlama -> metinsiz sonuçlar ~/Downloads/llm_ayiklama_<tarih_saat>.zip
#   nohup bash ~/nlp-ek/betikler/llm_ayiklama.sh > ~/nlp-ek/sonuc/llm_ayiklama.log 2>&1 &
# LLM sıfır atış işi (llm_kuyruk.sh) sürüyorsa bitmesini bekler. Yarıda kalırsa yeniden başlatılabilir: biten
# adımlar atlanır. Süre ~45 dk (Qwen train+dev ~12 dk, BERTurk 15 koşu ~20 dk, puanlama ~5 dk). Repo koduna dokunmaz.
# Kurallar: p<0,3 ve p<0,5 (diğer ayıklayıcılarla aynı) + "esit": TF-IDF p<0,3 ile aynı sayıda kayıt (eşit doz).
set -u -o pipefail
PY=$HOME/anaconda/envs/nlp/bin/python   # GPU işleri
PD=$HOME/anaconda/bin/python            # puanlama (pandas)
E=$HOME/nlp-ek
B=$E/betikler
R=$HOME/lesson-nlp
export PYTHONPATH=$R HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1

if pgrep -f "betikler/llm_kuyruk[.]sh" >/dev/null; then
  echo "LLM sıfır atış işi sürüyor, bekliyorum ($(date +%H:%M))"
  while pgrep -f "betikler/llm_kuyruk[.]sh" >/dev/null; do sleep 60; done
fi
bos=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
echo "başlangıç $(date); GPU boş bellek ${bos} MiB"
[ "$bos" -lt 20000 ] && { echo "GPU'da 20 GB boş yer yok (başkası kullanıyor olabilir), çıkıyorum"; exit 1; }

# 1) Qwen, train ve dev kayıtlarında yalnız konu (sıfır atışla aynı istem; olasılıklar yuvarlanmadan)
if [ ! -f $E/oof_llm/meta.json ]; then
  echo "=== 1) Qwen train + dev $(date +%H:%M) ==="
  $PY -I $B/llm_sifir_atis.py --repo $R --model Qwen/Qwen3-8B --cikti $E/oof_llm --bolum train dev --gorev konu 2>&1 \
    | grep -v "Loading weights" || exit 1
  [ -f $E/oof_llm/meta.json ] || { echo "Qwen tahmini yok"; exit 1; }
fi

# 2) Ayıklama
$PY -I $B/llm_oof_yap.py --repo $R --train $E/oof_llm/train_tahmin.jsonl --dev $E/oof_llm/dev_tahmin.jsonl \
  --cikti $E/oof_llm/oof_olasilik.jsonl || exit 1
N=$($PD -I -c "import json,sys;print(json.load(open(sys.argv[1]))['train']['cikan'])" $E/temiz_py0.3/temizlik.json)
for v in py0.3 py0.5 esit; do
  d=$E/temizL_$v
  [ -f $d/temizlik.json ] && continue
  case $v in py*) arg="--py-esik ${v#py}" ;; esit) arg="--en-dusuk $N" ;; esac
  $PY -I $B/temizle.py --repo $R --cikti $d --oof $E/oof_llm/oof_olasilik.jsonl $arg >/dev/null || exit 1
  $PD -I -c "import json,sys;t=json.load(open(sys.argv[1]));d=t['dev_dogrulama'];print(sys.argv[2],'train çıkan',t['train']['cikan'],f\"({t['train']['oran']:.1%})\",'dev isabet',round(d['isabet'],3),'yakalama',round(d['yakalama'],3))" $d/temizlik.json temizL_$v
done

# 3) TF-IDF (CPU)
echo "=== 3) TF-IDF $(date +%H:%M) ==="
$PY -I $B/tfidf_egit.py --repo $R --cikti $E/sonuc/tfidf \
  temizL_py0.3=$E/temizL_py0.3 temizL_py0.5=$E/temizL_py0.5 temizL_esit=$E/temizL_esit || exit 1

# 4) BERTurk, ana koşularla aynı ayarlar, 5 seed
for v in temizL_py0.3 temizL_py0.5 temizL_esit; do
  for s in 1 2 3 4 5; do
    cd $E/$v || exit 1
    ad=berturk_metin_markasiz_L512_yz_ce_s$s
    [ -f outputs/$ad/test_tahmin.jsonl ] && { echo "atla $v $ad"; continue; }
    echo "=== 4) $v seed $s $(date +%H:%M) ==="
    $PY -m sikayet.model_berturk --model dbmdz/bert-base-turkish-cased --alan metin_markasiz --max-len 512 \
      --epoch 4 --lr 3e-5 --batch 16 --birikim 1 --kayip ce --secim yz --seed $s --agirlik-yok 2>&1 \
      | grep -v "batch .*/" || exit 1
  done
done

# 5) Puanlama (CPU)
cd $E || exit 1
G='berturk_metin_markasiz_L512_yz_ce_s?/test_tahmin.jsonl'
echo; echo "=== 5) Ayıklayıcı karşılaştırması ==="
$PD -I $B/ayiklayici_karsilastir.py --repo $R --ek $E --cikti $E/sonuc/ayiklayici.json | tee $E/sonuc/ayiklayici.txt || exit 1
echo; echo "=== Güven aralıkları: BERTurk (ana'ya göre fark) ==="
$PD -I $B/guven_araligi.py --repo $R --paket $E/paket/dosyalar --cikti $E/sonuc/guven_llm_ayiklama_berturk.json \
  "berturk_ana=$R/outputs/$G" "berturk_tfidf_py0.3=$E/temiz_py0.3/outputs/$G" "berturk_berturk_py0.3=$E/temizB_py0.3/outputs/$G" \
  "berturk_llm_py0.3=$E/temizL_py0.3/outputs/$G" "berturk_llm_py0.5=$E/temizL_py0.5/outputs/$G" \
  "berturk_llm_esit=$E/temizL_esit/outputs/$G" | tee $E/sonuc/guven_llm_ayiklama_berturk.txt || exit 1
echo; echo "=== Güven aralıkları: TF-IDF (temele göre fark) ==="
$PD -I $B/guven_araligi.py --repo $R --paket $E/paket/dosyalar --cikti $E/sonuc/guven_llm_ayiklama_tfidf.json \
  "tfidf_temel=$E/sonuc/tfidf/temel/test_tahmin.jsonl" "tfidf_llm_py0.3=$E/sonuc/tfidf/temizL_py0.3/test_tahmin.jsonl" \
  "tfidf_llm_py0.5=$E/sonuc/tfidf/temizL_py0.5/test_tahmin.jsonl" "tfidf_llm_esit=$E/sonuc/tfidf/temizL_esit/test_tahmin.jsonl" \
  | tee $E/sonuc/guven_llm_ayiklama_tfidf.txt || exit 1
echo; echo "=== Zayıf≠YZ kayıtlarında zayıfa giden ==="
$PD -I $B/gurultu_izleme.py --repo $R --cikti $E/sonuc/gurultu_llm_ayiklama.json \
  "berturk_ana=$R/outputs/$G" "berturk_llm_py0.3=$E/temizL_py0.3/outputs/$G" "berturk_llm_py0.5=$E/temizL_py0.5/outputs/$G" \
  "berturk_llm_esit=$E/temizL_esit/outputs/$G" | tee $E/sonuc/gurultu_llm_ayiklama.txt || exit 1

# 6) Metinsiz sonuçları zip'le (temizL_*/data metin içerir, dışarıda)
Z=$HOME/Downloads/llm_ayiklama_$(date +%Y%m%d_%H%M).zip
zip -qr $Z sonuc/ayiklayici.json sonuc/ayiklayici.txt sonuc/guven_llm_ayiklama_*.json sonuc/guven_llm_ayiklama_*.txt \
  sonuc/gurultu_llm_ayiklama.json sonuc/gurultu_llm_ayiklama.txt sonuc/tfidf/temizL_* sonuc/llm_ayiklama.log \
  oof_llm temizL_py0.3 temizL_py0.5 temizL_esit betikler -x "*/data/*" "*__pycache__*" || exit 1
echo; echo "HAZIR: $Z"
echo "Şikayet metni içermez. Bu dosyayı Emre'ye gönderin. Bitti: $(date)"
