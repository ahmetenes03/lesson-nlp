"""Rescore models against human-only references (Emre, Mert, Emre==Mert) of the 200-record gold sample.

The third gold rater is an AI simulation (data/etiket/insan/kisi3_kaynak.json), so every gold-set number is
also reported without it (docs/sonuclar.md 3.1b, docs/kararlar.md K-12). Run from the repo root:
    .venv/Scripts/python ek_deneyler/betikler/yalniz_insan_puanla.py
Inputs: handover folder P (rater Excels, GPU predictions) and outputs/ predictions. No complaint text is printed.
"""
import json, glob, random, sys
from openpyxl import load_workbook
from sklearn.metrics import f1_score
import warnings; warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
P='paylasim/devir_17aralik/acik/dosyalar/'
def rd(path,sheet):
    ws=load_workbook(path,read_only=True)[sheet]; rows=list(ws.iter_rows(values_only=True)); h=list(rows[0])
    return [dict(zip(h,r)) for r in rows[1:] if r[0] is not None]
s=lambda x: str(x).strip() if x is not None else ''
anah=json.load(open('data/etiket/insan/anahtar.json'))['idler']
R={n:rd(P+f'etiketler/ornek_200_{n}.xlsx','Etiketle') for n in ['Ahmet','Emre','Mert']}
G=rd(P+'veri/altin_200.xlsx','Altin')
ref={}
ref['gold(official)']={anah[g['Sıra']-1]:s(g['Kategori_altin']) for g in G}
ref['Emre']={anah[r['Sıra']-1]:s(r['Kategori']) for r in R['Emre']}
ref['Mert']={anah[r['Sıra']-1]:s(r['Kategori']) for r in R['Mert']}
ref['AIsim(Ahmet)']={anah[r['Sıra']-1]:s(r['Kategori']) for r in R['Ahmet']}
ref['Emre==Mert']={i:ref['Emre'][i] for i in anah if ref['Emre'][i]==ref['Mert'][i]}
nihai={json.loads(l)['id']:json.loads(l)['konu'] for l in open('data/etiket/nihai.jsonl',encoding='utf-8') if l.strip()}
ref['AI test label (nihai)']={i:nihai[i] for i in anah}
jl=lambda p:[json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
M={}
M['tfidf(repo,C weak-dev)']={r['id']:r['tahmin'] for r in jl('outputs/tfidf_metin_markasiz/test_tahmin.jsonl')}
M['berturk CPU']={r['id']:r['tahmin'] for r in jl('outputs/berturk_metin_markasiz/test_tahmin.jsonl')}
Y=jl('outputs/tfidf_yz_egitim/test_tahmin.jsonl')
M['tfidf weak-train (yz_egitim script)']={r['id']:r['zayif_egitim'] for r in Y}
M['tfidf AI-train']={r['id']:r['yz_egitim'] for r in Y}
for k in range(1,6):
    p=P+f'tahminler/gpu/berturk_metin_markasiz_L512_yz_ce_s{k}/test_tahmin.jsonl'
    M[f'berturk gpu s{k}']={r['id']:r['tahmin'] for r in jl(p)}
MH='musteri_hizmetleri'
C11=sorted({v for v in ref['gold(official)'].values()}); C10=[c for c in C11 if c!=MH]
def mf(rf,pr,ten=True):
    ids=[i for i in rf if (rf[i]!=MH if ten else True) and i in pr]
    return f1_score([rf[i] for i in ids],[pr[i] for i in ids],labels=C10 if ten else C11,average='macro',zero_division=0), len(ids)
print('n per ref:',{k:len(v) for k,v in ref.items()})
hdr=list(ref)
print('model | '+' | '.join(hdr))
for m,pr in M.items():
    print(m,'|',' | '.join(f"{mf(ref[r],pr)[0]:.3f}" for r in hdr))
print('--- 11 class')
for m in ['tfidf weak-train (yz_egitim script)','tfidf AI-train']:
    print(m,'|',' | '.join(f"{mf(ref[r],M[m],False)[0]:.3f}" for r in hdr))
# gpu mean
import statistics as st
for r in hdr:
    v=[mf(ref[r],M[f'berturk gpu s{k}'])[0] for k in range(1,6)]
    print('gpu mean',r,f"{st.mean(v):.3f}")
# AI-train minus weak-train gain per ref, 10 and 11
for ten in (True,False):
    print('gain AI-train - weak-train', '10cls' if ten else '11cls', {r: round(mf(ref[r],M['tfidf AI-train'],ten)[0]-mf(ref[r],M['tfidf weak-train (yz_egitim script)'],ten)[0],3) for r in hdr})
