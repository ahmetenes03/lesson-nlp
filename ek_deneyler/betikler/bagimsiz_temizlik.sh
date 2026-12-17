#!/usr/bin/env bash
# Bağımsız ayıklayıcı deneyi: şüpheli zayıf etiketleri TF-IDF yerine BERTurk'ün katlar dışı olasılığıyla bul,
# sonra hem TF-IDF hem BERTurk'ü bu temiz veriyle yeniden eğit (2 ayıklayıcı × 2 model çapraz düzen).
#   nohup bash ~/nlp-ek/betikler/bagimsiz_temizlik.sh > ~/nlp-ek/sonuc/bagimsiz_temizlik.log 2>&1 &
# Yarıda kalırsa yeniden başlatılabilir: biten adımlar atlanır. Repo koduna dokunmaz.
set -u -o pipefail
PY=~/anaconda/envs/nlp/bin/python
E=~/nlp-ek
B=$E/betikler
export PYTHONPATH=~/lesson-nlp HF_HUB_DISABLE_IMPLICIT_TOKEN=1

bos=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
echo "başlangıç $(date); GPU boş bellek ${bos} MiB"
[ "$bos" -lt 12000 ] && { echo "GPU'da 12 GB boş yer yok (başkası kullanıyor olabilir), çıkıyorum"; exit 1; }

# 1) BERTurk ile katlar dışı olasılık (5 kat × 3 seed, 2 epoch)
if [ ! -f $E/oof_berturk/oof_olasilik.jsonl ]; then
  echo "=== 1) OOF BERTurk $(date +%H:%M) ==="
  $PY $B/oof_berturk.py --repo ~/lesson-nlp --cikti $E/oof_berturk 2>&1 || exit 1
  [ -f $E/oof_berturk/oof_olasilik.jsonl ] || { echo "OOF çıktısı yok"; exit 1; }
fi

# 2) Aynı üç kuralla ayıklama (CPU, saniyeler)
for v in cl py0.3 py0.5; do
  d=$E/temizB_$v
  [ -f $d/temizlik.json ] && continue
  arg=""; [ $v != cl ] && arg="--py-esik ${v#py}"
  $PY -I $B/temizle.py --repo ~/lesson-nlp --cikti $d --oof $E/oof_berturk/oof_olasilik.jsonl $arg >/dev/null || exit 1
  $PY -I -c "import json,sys;t=json.load(open(sys.argv[1]));d=t['dev_dogrulama'];print(sys.argv[2],'train çıkan',t['train']['cikan'],f\"({t['train']['oran']:.1%})\",'dev isabet',round(d['isabet'],3),'yakalama',round(d['yakalama'],3))" $d/temizlik.json temizB_$v
done

# 3) TF-IDF bu temiz verilerle (C dev-YZ'ye göre; CPU)
echo "=== 3) TF-IDF $(date +%H:%M) ==="
$PY -I $B/tfidf_egit.py --repo ~/lesson-nlp --cikti $E/sonuc/tfidf \
  temizB_cl=$E/temizB_cl temizB_py0.3=$E/temizB_py0.3 temizB_py0.5=$E/temizB_py0.5 || exit 1

# 4) BERTurk, ana koşularla aynı ayarlar, 5 seed
for v in temizB_cl temizB_py0.3 temizB_py0.5; do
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
echo "hepsi bitti: $(date)"
