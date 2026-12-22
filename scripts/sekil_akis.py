"""Draw the pipeline diagram and the sample input/output figure (figures 8 and 9). Usage: python scripts/sekil_akis.py docs/sekiller ek_deneyler/sonuc/ornek_tahmin.json"""
import json,sys,textwrap
from html import escape as e
from pathlib import Path
F="font-family='Segoe UI, Helvetica, Arial, sans-serif'"
def T(x,y,s,sz=13,w='normal',c='#191919',a='start'): return f"<text x='{x}' y='{y}' font-size='{sz}' font-weight='{w}' fill='{c}' text-anchor='{a}'>{e(s)}</text>"
def B(x,y,w,h,f,s): return f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='8' fill='{f}' stroke='{s}' stroke-width='1.3'/>"
def svg(w,h,b): return f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' {F}><defs><marker id='o' markerWidth='9' markerHeight='9' refX='7' refY='4' orient='auto'><path d='M0,0 L8,4 L0,8 z' fill='#666'/></marker></defs><rect width='{w}' height='{h}' fill='#fff'/>{''.join(b)}</svg>"
def ok(x1,y1,x2,y2): return f"<path d='M{x1},{y1} L{x2},{y2}' stroke='#666' stroke-width='1.6' fill='none' marker-end='url(#o)'/>"
G,M,Y=('#f5f5f5','#9c9c9c'),('#eaf3fd','#257de0'),('#e6f8f4','#00a383')
b=[T(20,30,'Sistemin genel akışı',17,'600'),T(20,62,'Hazırlık ve eğitim',13,'600','#666')]
def kutu(x,y,w,bas,sat,r):
    b.append(B(x,y,w,92,*r)); b.append(T(x+w/2,y+26,bas,13.5,'600',a='middle'))
    for i,s in enumerate(sat): b.append(T(x+w/2,y+48+i*18,s,12,c='#444',a='middle'))
xs=[20,212,404,596]
for x,(t,s) in zip(xs,[('Veri toplama',['6.345 şikayet','14 marka']),('Temizleme',['Kişisel veri ve marka','maskeleme']),('Bölme (dondurulmuş)',['Eğitim 4.441','Dev 951 · Test 953']),('Eğitim ve seçim',['TF-IDF + LR · BERTurk','Ayar seçimi dev kümesinde'])]): kutu(x,74,172,t,s,G)
for x in xs[:3]: b.append(ok(x+172,120,x+190,120))
b.append(T(20,206,'Kullanım: tek bir şikayet metni',13,'600','#666'))
kutu(20,218,172,'Girdi',['Şikayet metni','(yalnızca metin)'],M); kutu(212,218,172,'Maskeleme',['Ad, telefon, numara,','marka → [NO], [MARKA]'],M)
b.append(B(404,218,172,42,*M)); b.append(T(490,244,'Konu modeli',13.5,'600',a='middle')); b.append(B(404,268,172,42,*M)); b.append(T(490,294,'Aciliyet modeli',13.5,'600',a='middle'))
b.append(B(596,218,172,42,*Y)); b.append(T(682,244,'Konu (11 sınıf)',13.5,'600',a='middle')); b.append(B(596,268,172,42,*Y)); b.append(T(682,294,'Acil / normal',13.5,'600',a='middle'))
b+=[ok(192,264,210,264),ok(384,250,402,240),ok(384,278,402,288),ok(576,239,594,239),ok(576,289,594,289)]
b.append(f"<path d='M682,166 L682,188 L490,188 L490,216' stroke='#666' stroke-width='1.4' stroke-dasharray='5 4' fill='none' marker-end='url(#o)'/>"); b.append(T(586,183,'eğitilmiş modeller',11.5,c='#666',a='middle'))
o=Path(sys.argv[1]); (o/'8_sistem_akisi.svg').write_text(svg(788,328,b),encoding='utf8')
AD={'kargo_teslimat':'Kargo / Teslimat','iade_iptal':'İade / İptal','odeme_bankacilik':'Ödeme / Bankacılık','teknik_ariza_hizmet':'Teknik Arıza','abonelik_taahhut':'Abonelik / Taahhüt'}
D=json.load(open(sys.argv[2],encoding='utf8'));b=[T(20,30,'Sistemin üç uydurma şikayete verdiği yanıt',17,'600'),T(20,60,'GİRDİ',12,'600','#666'),T(530,60,'ÇIKTI',12,'600','#666')]
for n,i in enumerate([2,0,5]):
    r=D[i];y=72+n*118; b.append(B(20,y,450,102,*G))
    for k,l in enumerate(textwrap.wrap(r['metin'],62)): b.append(T(36,y+28+k*21,l,13.5))
    b.append(ok(472,y+51,526,y+51)); b.append(B(530,y,238,102,*M))
    b.append(T(546,y+26,'Konu',11.5,c='#666'));b.append(T(546,y+46,AD[r['yz']],15,'600'))
    ac=r['ac']=='ACIL'; f='#c0271d' if ac else '#4d6470'
    b.append(f"<rect x='546' y='{y+60}' width='86' height='28' rx='14' fill='{f}'/>"); b.append(T(589,y+79,'ACİL' if ac else 'NORMAL',12.5,'600','#fff','middle')); b.append(T(642,y+79,f"skor {r['skor']:.2f}".replace('.',','),12.5,c='#444'))
(o/'9_ornek_girdi_cikti.svg').write_text(svg(788,434,b),encoding='utf8')
