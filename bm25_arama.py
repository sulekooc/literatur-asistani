"""
bm25_arama.py  (Adım 2)

Ne yapar?
    1. data/makaleler.json dosyasını okur (Adım 1'in çıktısı).
    2. Her makalenin özetini küçük parçalara (chunk) böler.
    3. Bir soru alır ve BM25 algoritmasıyla en ilgili parçaları bulur.
    4. Parçaları data/parcalar.json dosyasına kaydeder (sonraki adımlar için).

BM25'i hazır bir kütüphane yerine kendimiz yazıyoruz. Böylece formülün
her parçasını görebiliyoruz ve ek kurulum gerekmiyor.

Çalıştırma (PowerShell):
    python bm25_arama.py "migraine forecasting with wearables"
    python bm25_arama.py            (soru sorulmazsa program sorar)
"""

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

PROJE_KLASORU = Path(__file__).parent
MAKALE_DOSYASI = PROJE_KLASORU / "data" / "makaleler.json"
PARCA_DOSYASI = PROJE_KLASORU / "data" / "parcalar.json"

# Bir parçada en fazla kaç kelime olsun? Özetler kısa olduğu için 60 yeterli.
PARCA_KELIME_SINIRI = 60

# Kaç sonuç gösterelim?
SONUC_SAYISI = 3

# BM25'in iki ayarı (literatürde yaygın kullanılan değerler):
#   k1: bir kelime parçada tekrar ettikçe puan ne kadar artsın?
#   b : uzun parçaların puanı ne kadar düşürülsün? (0 = hiç, 1 = tamamen)
K1 = 1.5
B = 0.75

# Çok sık geçen ama anlam taşımayan İngilizce kelimeler (stopwords).
# Bunları aramaya katmıyoruz, yoksa "the" kelimesi her parçayı eşleştirir.
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "for", "to", "with",
    "by", "is", "are", "was", "were", "be", "been", "this", "that", "these",
    "those", "it", "its", "as", "at", "from", "we", "our", "can", "may",
    "than", "which", "who", "has", "have", "had", "not", "but", "also",
    "how", "what", "why", "when", "does", "do", "there", "their", "about",
}


# ---------------------------------------------------------------
# 1) Metin temizleme ve parçalara bölme
# ---------------------------------------------------------------
def harf_araligini_duzelt(metin: str) -> str:
    """PDF'ten gelen 'T o' ve 'T riggers' gibi bölünmeleri birleştirir.

    Kural: tek büyük harf + boşluk + küçük harfle devam eden kelime.
    'A' ve 'I' tek başına gerçek kelime olabildiği için onları ellemiyoruz.
    """
    return re.sub(r"\b([B-HJ-Z]) ([a-z]+)", r"\1\2", metin)


def cumlelere_bol(metin: str) -> list[str]:
    """Metni cümlelere böler: '.', '?' veya '!' sonrası boşluk ve büyük harf."""
    cumleler = re.split(r"(?<=[.?!])\s+(?=[A-Z])", metin)
    return [c.strip() for c in cumleler if c.strip()]


def parcalara_bol(metin: str, kelime_siniri: int) -> list[str]:
    """Cümleleri sırayla birleştirerek kelime_siniri'ni aşmayan parçalar yapar.

    Cümleyi ortadan bölmüyoruz; böylece her parça okunabilir kalır.
    """
    parcalar = []
    simdiki = []          # şu an doldurduğumuz parçanın cümleleri
    simdiki_kelime = 0
    for cumle in cumlelere_bol(metin):
        kelime_sayisi = len(cumle.split())
        # Bu cümle sığmıyorsa mevcut parçayı kapat, yenisine başla.
        if simdiki and simdiki_kelime + kelime_sayisi > kelime_siniri:
            parcalar.append(" ".join(simdiki))
            simdiki, simdiki_kelime = [], 0
        simdiki.append(cumle)
        simdiki_kelime += kelime_sayisi
    if simdiki:
        parcalar.append(" ".join(simdiki))
    return parcalar


def parcalari_hazirla(makaleler: list[dict]) -> list[dict]:
    """Tüm makalelerin özetlerini parçalara böler ve her parçaya bir kimlik verir."""
    tum_parcalar = []
    for makale in makaleler:
        ozet = harf_araligini_duzelt(makale["ozet"])
        for sira, metin in enumerate(parcalara_bol(ozet, PARCA_KELIME_SINIRI), start=1):
            tum_parcalar.append({
                "id": f"{makale['dosya']}#{sira}",   # ör. stubberud.pdf#2
                "dosya": makale["dosya"],
                "baslik": makale["baslik"],
                "metin": metin,
            })
    return tum_parcalar


# ---------------------------------------------------------------
# 2) Tokenization: metni kelimelere (token) çevirme
# ---------------------------------------------------------------
def tokenlara_ayir(metin: str) -> list[str]:
    """Küçük harfe çevirir, kelimeleri ayırır, stopword'leri ve tek harfleri atar."""
    kelimeler = re.findall(r"\w+", metin.lower())
    return [k for k in kelimeler if k not in STOPWORDS and len(k) > 1]


# ---------------------------------------------------------------
# 3) BM25
# ---------------------------------------------------------------
class BM25:
    """Okapi BM25 sıralama algoritması.

    Bir parçanın bir soru için puanı, sorudaki her kelime için şu toplamdır:

        IDF(kelime) * f * (k1 + 1) / (f + k1 * (1 - b + b * |parça| / ortalama_uzunluk))

    f      : kelimenin bu parçada kaç kez geçtiği (term frequency)
    IDF    : kelime ne kadar az parçada geçiyorsa o kadar değerli (inverse document frequency)
    |parça|: parçanın token sayısı
    """

    def __init__(self, belgeler: list[list[str]]):
        self.belgeler = belgeler                      # her belge = token listesi
        self.N = len(belgeler)                        # toplam parça sayısı
        self.ortalama_uzunluk = sum(len(b) for b in belgeler) / self.N
        self.frekanslar = [Counter(b) for b in belgeler]   # her parçada kelime sayıları

        # Her kelime kaç farklı parçada geçiyor? (document frequency)
        df = Counter()
        for belge in belgeler:
            df.update(set(belge))

        # IDF: az geçen kelimeye yüksek ağırlık. +1 ile negatif değer engellenir.
        self.idf = {
            kelime: math.log((self.N - n + 0.5) / (n + 0.5) + 1)
            for kelime, n in df.items()
        }

    def puanla(self, soru_tokenlari: list[str]) -> list[float]:
        """Her parça için BM25 puanını döndürür (sıra, parçaların sırasıyla aynı)."""
        puanlar = []
        for belge, frekans in zip(self.belgeler, self.frekanslar):
            puan = 0.0
            uzunluk_orani = len(belge) / self.ortalama_uzunluk
            for kelime in soru_tokenlari:
                f = frekans.get(kelime, 0)
                if f == 0:
                    continue  # kelime bu parçada yok, katkısı sıfır
                pay = f * (K1 + 1)
                payda = f + K1 * (1 - B + B * uzunluk_orani)
                puan += self.idf.get(kelime, 0) * pay / payda
            puanlar.append(puan)
        return puanlar


# ---------------------------------------------------------------
# 4) Ana program
# ---------------------------------------------------------------
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not MAKALE_DOSYASI.exists():
        print("data/makaleler.json bulunamadı. Önce 'python makale_oku.py' çalıştır.")
        return

    with open(MAKALE_DOSYASI, encoding="utf-8") as f:
        makaleler = json.load(f)

    parcalar = parcalari_hazirla(makaleler)
    with open(PARCA_DOSYASI, "w", encoding="utf-8") as f:
        json.dump(parcalar, f, ensure_ascii=False, indent=2)
    print(f"{len(makaleler)} makale -> {len(parcalar)} parça ('{PARCA_DOSYASI.name}' kaydedildi)")

    # Başlığı da parçanın metnine katıyoruz: başlıktaki kelimeler aramaya yardım eder.
    belgeler = [tokenlara_ayir(p["baslik"] + " " + p["metin"]) for p in parcalar]
    bm25 = BM25(belgeler)

    # Soru komut satırından gelmediyse kullanıcıya sor.
    soru = " ".join(sys.argv[1:]) or input("Sorunu yaz (İngilizce): ")
    soru_tokenlari = tokenlara_ayir(soru)
    print(f"Soru tokenları: {soru_tokenlari}")

    puanlar = bm25.puanla(soru_tokenlari)
    # Puanı en yüksek parçaların sıra numaralarını bul.
    en_iyiler = sorted(range(len(parcalar)), key=lambda i: puanlar[i], reverse=True)[:SONUC_SAYISI]

    print("=" * 70)
    for sira, i in enumerate(en_iyiler, start=1):
        if puanlar[i] == 0:
            break  # kalan parçalarda sorunun hiçbir kelimesi yok
        p = parcalar[i]
        print(f"[{sira}] Puan: {puanlar[i]:.2f}   Parça: {p['id']}")
        print(f"    Makale: {p['baslik']}")
        print(f"    Metin : {p['metin']}")
        print("-" * 70)
    if puanlar[en_iyiler[0]] == 0:
        print("Hiçbir parçada sorunun kelimeleri geçmiyor. Başka kelimelerle dene.")


if __name__ == "__main__":
    main()
