"""Urgency AP against human-only references; see yalniz_insan_puanla.py."""
import json, sys
from openpyxl import load_workbook
from sklearn.metrics import average_precision_score, cohen_kappa_score
import warnings; warnings.filterwarnings('ignore')
P='paylasim/devir_17aralik/acik/dosyalar/'
def rd(path,sheet):
    ws=load_workbook(path,read_only=True)[sheet]; rows=list(ws.iter_rows(values_only=True)); h=list(rows[0])
    return [dict(zip(h,r)) for r in rows[1:] if r[0] is not None]
s=lambda x: str(x).strip() if x is not None else ''
anah=json.load(open('data/etiket/insan/anahtar.json'))['idler']
R={n:rd(P+f'etiketler/ornek_200_{n}.xlsx','Etiketle') for n in ['Ahmet','Emre','Mert']}
G=rd(P+'veri/altin_200.xlsx','Altin')
ref={'gold':{anah[g['Sıra']-1]:s(g['Aciliyet_altin']) for g in G}}
for n in R: ref[n]={anah[r['Sıra']-1]:s(r['Aciliyet']) for r in R[n]}
ref['Emre==Mert']={i:ref['Emre'][i] for i in anah if ref['Emre'][i]==ref['Mert'][i]}
sk={json.loads(l)['id']:json.loads(l) for l in open('outputs/aciliyet/test_tahmin.jsonl',encoding='utf-8')}
nih={json.loads(l)['id']:json.loads(l)['aciliyet'] for l in open('data/etiket/nihai.jsonl',encoding='utf-8') if l.strip()}
print('gold ids in aciliyet test preds:',sum(i in sk for i in anah))
for r,d in ref.items():
    ids=[i for i in d if d[i] in('ACIL','NORMAL') and i in sk]
    y=[d[i]=='ACIL' for i in ids]
    print(f"{r:12s} n={len(ids)} ACIL={sum(y)} AP tfidf={average_precision_score(y,[sk[i]['skor_metin'] for i in ids]):.3f} kural={average_precision_score(y,[sk[i]['skor_kural'] for i in ids]):.3f}")
    ids2=[i for i in ids if nih[i] in ('ACIL','NORMAL')]
    print('   kappa vs AI test label', round(cohen_kappa_score([d[i] for i in ids2],[nih[i] for i in ids2]),3), 'n',len(ids2))
