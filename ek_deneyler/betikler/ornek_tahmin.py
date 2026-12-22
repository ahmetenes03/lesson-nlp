"""Run eight invented complaints through the report models (TF-IDF + LR); needs the local data. Usage: python ek_deneyler/betikler/ornek_tahmin.py ek_deneyler/sonuc/ornek_tahmin.json"""
import sys,json,glob
sys.path.insert(0,'.')
from concurrent.futures import ThreadPoolExecutor
from sikayet.model_tfidf import TfidfLR
from sikayet.maske import maskele_kisisel,maskele_marka
jl=lambda p:[json.loads(s) for s in open(p,encoding='utf8') if s.strip()]
O=[ # metin, beklenen konu, beklenen aciliyet (tahminden once yazildi)
("Kargom on gündür dağıtım şubesinde bekliyor, takip numaram 1234 5678 9012. Kurye kapıya hiç gelmedi ama sistemde adreste bulunamadı yazıyor.","kargo_teslimat","NORMAL"),
("Aldığım ayakkabıyı iki hafta önce geri gönderdim. İade onaylandı ama param hâlâ hesabıma yatmadı.","iade_iptal","NORMAL"),
("Kartımdan şu anda bilgim dışında art arda para çekiliyor. Bankaya ulaşamıyorum, kartımı hemen kapatın, param gidiyor!","odeme_bankacilik","ACIL"),
("Üç gündür evde internet yok. Arıza kaydı açtım, her aradığımda yarın düzelecek diyorlar.","teknik_ariza_hizmet","NORMAL"),
("Bu ay faturam geçen ayın iki katı geldi. Kullanmadığım bir hizmet için ek ücret yazılmış, düzeltilmesini istiyorum.","fatura_ucretlendirme","NORMAL"),
("Uygulamadaki üyeliğimi iptal edemiyorum, her ay kartımdan ücret almaya devam ediyorlar.","abonelik_taahhut","NORMAL"),
("Yeni aldığım buzdolabı bir haftada bozuldu, soğutmuyor. Servis geldi ama parça yok deyip gitti.","urun_ariza_kalite","NORMAL"),
("Müşteri temsilcisi telefonda benimle alay etti ve konuşmanın ortasında yüzüme kapattı.","musteri_hizmetleri","NORMAL"),
]
v={r['id']:r for r in jl('data/processed/veri.jsonl')}
yz={r['id']:r for r in jl('data/etiket/nihai.jsonl')}
for f in sorted(glob.glob('data/etiket/etiketler/A_train_*.jsonl')):
    for r in jl(f): yz[r['id']]=r
X=lambda R:[r['metin_markasiz'] for r in R]
tr=[r for r in v.values() if r['bolum']=='train' and not r['bozuk']]
a=[r for r in tr if r['id'] in yz]; w=[r for r in tr if r['etiket_zayif']]
d=[r for r in v.values() if r['bolum']=='dev' and r['id'] in yz and not r['bozuk'] and yz[r['id']]['aciliyet']!='BELIRSIZ']
esik=json.load(open('outputs/aciliyet/metrikler.json',encoding='utf8'))['metin_tfidf_lr']; print(esik)
with ThreadPoolExecutor(3) as p:
    fy=p.submit(lambda:TfidfLR(2).fit(X(a),[yz[r['id']]['konu'] for r in a]))
    fw=p.submit(lambda:TfidfLR(json.load(open('ek_deneyler/sonuc/tfidf_yz_egitim/metrikler.json',encoding='utf8'))['zayif']['C']).fit(X(w),[r['etiket_zayif'] for r in w]))
    fa=p.submit(lambda:TfidfLR(esik['C']).fit(X(d),[int(yz[r['id']]['aciliyet']=='ACIL') for r in d]))
    my,mw,ma=fy.result(),fw.result(),fa.result()
print(len(a),len(w),len(d))
M=[maskele_marka(maskele_kisisel(o[0])) for o in O]
P=my.predict_proba(M);out=[]
for o,m,p,z,s in zip(O,M,P,mw.predict(M),ma.predict_proba(M)[:,1]):
    k=my.siniflar[p.argmax()]; r=dict(metin=o[0],maskeli=m,bek_konu=o[1],bek_ac=o[2],yz=str(k),guven=round(float(p.max()),3),zayif=str(z),skor=round(float(s),3),ac='ACIL' if s>=esik['esik'] else 'NORMAL'); out.append(r); print({x:r[x] for x in r if x!='metin'})
json.dump(out,open(sys.argv[1],'w',encoding='utf8'),ensure_ascii=False,indent=1)
