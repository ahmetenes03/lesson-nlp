#!/usr/bin/env bash
# Ekibin Pazartesi kuyruğunun (rastgele_kuyruk.sh) genişletilmiş hali. Eğitim ayarları ve klasör adları aynı;
# ekibin iki varyantı (rastgele_py0.3, yz_egitim) önce koşar, ekler sonra.
#   rastgele_py0.3            TF-IDF dozunda (462 kayıt, sınıf başına aynı sayı) rastgele çıkarma, çekiliş 2026
#   yz_egitim                 train etiketlerinin tamamı YZ'den (yz_varyant.py)
#   rastgele_py0.3_c2027/2028 aynı dozda iki ek çekiliş (tek çekilişin şansını görmek için)
#   rastgele_llm_c2026/27/28  LLM ayıklamasının dozunda (temizL_py0.3: 1377 kayıt) rastgele çıkarma, 3 çekiliş
# Sonra CPU'da puanlar ve metinsiz sonuçları ~/Downloads/cuma_sonuclari_<zaman>.zip'e koyar.
# Kullanım:  cd ~/nlp-ek && nohup bash betikler/cuma_kuyruk.sh > sonuc/cuma.log 2>&1 &
# Yarıda kalırsa aynı komut; hazır varyantı yeniden kurmaz, biten seed'leri atlar. Seed başına ~1,5 dk.
set -u -o pipefail
PY=~/anaconda/envs/nlp/bin/python   # eğitim (torch)
PD=~/anaconda/bin/python            # varyant kurma ve puanlama (pandas)
E=~/nlp-ek; B=$E/betikler; R=~/lesson-nlp
export PYTHONPATH=$R HF_HUB_DISABLE_IMPLICIT_TOKEN=1

bos=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
echo "başlangıç $(date); GPU boş bellek $bos MiB"
[ "$bos" -ge 12000 ] || { echo "GPU'da 12 GB boş yer yok; başkası kullanıyor olabilir. Çıkıyorum."; exit 1; }

# 1) Varyantlar (yalnız train etiketleri değişir; dev ve test aynı). Özet json en son yazıldığı için bitti işareti.
rastgele() {  # klasör özet çekiliş
  [ -f $E/$1/rastgele_ayiklama.json ] && return 0
  $PD -I $B/rastgele_ayiklama.py --repo $R --cikti $E/$1 --ozet $2 --ornek-seed $3 || exit 1
}
rastgele rastgele_py0.3       $E/temiz_py0.3/temizlik.json  2026
rastgele rastgele_py0.3_c2027 $E/temiz_py0.3/temizlik.json  2027
rastgele rastgele_py0.3_c2028 $E/temiz_py0.3/temizlik.json  2028
for c in 2026 2027 2028; do rastgele rastgele_llm_c$c $E/temizL_py0.3/temizlik.json $c; done
[ -f $E/yz_egitim/yz_varyant.json ] || \
  $PD -I $B/yz_varyant.py --repo $R --etiket $B/yz_train_etiket.jsonl --cikti $E/yz_egitim || exit 1

# 2) BERTurk, 5 seed, "ana" planla aynı ayar (berturk_temiz.sh ile birebir)
for v in rastgele_py0.3 yz_egitim rastgele_py0.3_c2027 rastgele_py0.3_c2028 \
         rastgele_llm_c2026 rastgele_llm_c2027 rastgele_llm_c2028; do
  for s in 1 2 3 4 5; do
    cd $E/$v || exit 1
    ad=berturk_metin_markasiz_L512_yz_ce_s$s
    [ -f outputs/$ad/test_tahmin.jsonl ] && { echo "atla $v $ad"; continue; }
    echo "=== $v seed $s $(date +%H:%M) ==="
    $PY -m sikayet.model_berturk --model dbmdz/bert-base-turkish-cased --alan metin_markasiz --max-len 512 \
      --epoch 4 --lr 3e-5 --batch 16 --birikim 1 --kayip ce --secim yz --seed $s --agirlik-yok 2>&1 \
      | grep -v "batch .*/" || exit 1
  done
done

# 3) Puanlama (CPU)
cd $E || exit 1
G='berturk_metin_markasiz_L512_yz_ce_s?/test_tahmin.jsonl'
GA="$PD -I $B/guven_araligi.py --repo $R --paket $E/paket/dosyalar"
echo; echo "=== Güven aralıkları, 10 sınıf (ana BERTurk'e göre fark) ==="
$GA --cikti sonuc/cuma_guven.json \
  "berturk_ana=$R/outputs/$G" "berturk_tfidf_py0.3=$E/temiz_py0.3/outputs/$G" \
  "rastgele_462=$E/rastgele_py0.3*/outputs/$G" "rastgele_462_c2026=$E/rastgele_py0.3/outputs/$G" \
  "rastgele_462_c2027=$E/rastgele_py0.3_c2027/outputs/$G" "rastgele_462_c2028=$E/rastgele_py0.3_c2028/outputs/$G" \
  "berturk_llm_py0.3=$E/temizL_py0.3/outputs/$G" "rastgele_1377=$E/rastgele_llm_c*/outputs/$G" \
  "rastgele_1377_c2026=$E/rastgele_llm_c2026/outputs/$G" "rastgele_1377_c2027=$E/rastgele_llm_c2027/outputs/$G" \
  "rastgele_1377_c2028=$E/rastgele_llm_c2028/outputs/$G" "berturk_yz_egitim=$E/yz_egitim/outputs/$G" \
  | tee sonuc/cuma_guven.txt || exit 1
echo; echo "=== Asıl soru: ayıklama, aynı dozda rastgele çıkarmadan iyi mi? (rastgeleye göre fark) ==="
$GA --cikti sonuc/cuma_guven_rastgele462.json \
  "rastgele_462=$E/rastgele_py0.3*/outputs/$G" "berturk_tfidf_py0.3=$E/temiz_py0.3/outputs/$G" \
  | tee sonuc/cuma_guven_rastgele462.txt || exit 1
$GA --cikti sonuc/cuma_guven_rastgele1377.json \
  "rastgele_1377=$E/rastgele_llm_c*/outputs/$G" "berturk_llm_py0.3=$E/temizL_py0.3/outputs/$G" \
  | tee sonuc/cuma_guven_rastgele1377.txt || exit 1
echo; echo "=== 11 sınıf (musteri_hizmetleri dahil) ==="
$GA --sinif11 --cikti sonuc/cuma_guven11.json \
  "berturk_ana=$R/outputs/$G" "tfidf_temel=$E/sonuc/tfidf/temel/test_tahmin.jsonl" \
  "berturk_yz_egitim=$E/yz_egitim/outputs/$G" | tee sonuc/cuma_guven11.txt || exit 1
echo; echo "=== Zayıf≠YZ kayıtlarında zayıfa giden ==="
$PD -I $B/gurultu_izleme.py --repo $R --cikti sonuc/cuma_gurultu.json \
  "berturk_ana=$R/outputs/$G" "berturk_tfidf_py0.3=$E/temiz_py0.3/outputs/$G" \
  "rastgele_462=$E/rastgele_py0.3*/outputs/$G" "berturk_llm_py0.3=$E/temizL_py0.3/outputs/$G" \
  "rastgele_1377=$E/rastgele_llm_c*/outputs/$G" "berturk_yz_egitim=$E/yz_egitim/outputs/$G" \
  | tee sonuc/cuma_gurultu.txt || exit 1

# 4) Metinsiz sonuçlar (varyantların data/ klasörü metin içerir, dışarıda)
Z=$HOME/Downloads/cuma_sonuclari_$(date +%Y%m%d_%H%M).zip
zip -qr $Z sonuc/cuma* rastgele_py0.3* rastgele_llm_c* yz_egitim \
  betikler/cuma_kuyruk.sh betikler/guven_araligi.py betikler/gurultu_izleme.py betikler/rastgele_ayiklama.py \
  betikler/yz_varyant.py -x "*/data/*" "*__pycache__*" || exit 1
echo; echo "HAZIR: $Z"
echo "Şikayet metni içermez (yalnız kimlik, etiket, skor). Bitti: $(date)"
