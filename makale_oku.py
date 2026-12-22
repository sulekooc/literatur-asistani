"""
makale_oku.py  (Adım 1)

Ne yapar?
    data/pdfs klasöründeki PDF makaleleri açar, her birinin
    başlığını (title) ve özetini (abstract) bulur, ekrana yazar
    ve hepsini data/makaleler.json dosyasına kaydeder.

    Bu JSON dosyası sonraki adımların girdisi olacak:
    BM25 araması, embedding araması ve RAG.

Çalıştırma (PowerShell):
    python makale_oku.py
"""

import json
import re
import sys
from pathlib import Path

# pypdf: PDF dosyalarından metin çıkaran, yaygın kullanılan bir kütüphane.
# Kurulum: pip install -r requirements.txt
from pypdf import PdfReader
import logging
logging.getLogger("pypdf").setLevel(logging.ERROR)

# ---------------------------------------------------------------
# 1) Ayarlar: klasör ve dosya yolları
# ---------------------------------------------------------------
# Path(__file__).parent = bu .py dosyasının bulunduğu klasör.
# Böylece program hangi klasörden çalıştırılırsa çalıştırılsın
# doğru yerlere bakar.
PROJE_KLASORU = Path(__file__).parent
PDF_KLASORU = PROJE_KLASORU / "data" / "pdfs"
CIKTI_DOSYASI = PROJE_KLASORU / "data" / "makaleler.json"

# Özeti ararken PDF'in yalnızca ilk birkaç sayfasına bakarız,
# çünkü abstract hep başta olur. Bu, programı da hızlandırır.
BAKILACAK_SAYFA = 2

# Bazı dergiler (ör. MDPI) sayfanın kenarına "Received: ...",
# "Academic Editor: ..." gibi satırlar koyar. pypdf bunları
# özetin ortasına karıştırabilir. Bu satırları atacağız.
GURULTU_BASLANGICLARI = (
    "academic editor",
    "received:",
    "revised:",
    "accepted:",
    "published:",
    "citation:",
    "copyright:",
    "licensee",
    "date received",
)


# ---------------------------------------------------------------
# 2) Yardımcı fonksiyonlar
# ---------------------------------------------------------------
def pdf_metnini_oku(pdf_yolu: Path, sayfa_sayisi: int) -> str:
    """PDF'in ilk `sayfa_sayisi` sayfasının metnini tek bir string olarak döndürür."""
    reader = PdfReader(pdf_yolu)
    sayfalar = reader.pages[:sayfa_sayisi]
    # extract_text() bir sayfadaki metni çıkarır. Boş dönerse "" kullanırız.
    return "\n".join((sayfa.extract_text() or "") for sayfa in sayfalar)


def metni_temizle(metin: str) -> str:
    """Satır sonu tirelerini birleştirir ve fazla boşlukları siler."""
    # "tempera-\nture" -> "temperature" (satır sonunda bölünmüş kelimeler)
    metin = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", metin)
    # Birden fazla boşluk / satır sonu -> tek boşluk
    metin = re.sub(r"\s+", " ", metin)
    return metin.strip()


def gurultu_satirlarini_at(metin: str) -> str:
    """GURULTU_BASLANGICLARI ile başlayan satırları metinden çıkarır."""
    temiz_satirlar = []
    for satir in metin.splitlines():
        if satir.strip().lower().startswith(GURULTU_BASLANGICLARI):
            continue  # bu satırı atla
        temiz_satirlar.append(satir)
    return "\n".join(temiz_satirlar)


def basligi_bul(reader: PdfReader, ilk_sayfa_metni: str) -> str:
    """Başlığı önce PDF'in metadata'sından, olmazsa ilk sayfadan bulur."""
    # a) Metadata: çoğu dergi PDF'i başlığı dosyanın içine "Title" olarak yazar.
    meta = reader.metadata
    if meta and meta.title:
        baslik = meta.title.strip()
        # Bazen metadata'da anlamsız şeyler olur ("untitled", "Microsoft Word - ...").
        anlamsiz = ("untitled", "microsoft word", ".doc", ".pdf")
        if len(baslik) > 15 and not any(k in baslik.lower() for k in anlamsiz):
            return baslik

    # b) Yedek yol: ilk sayfada, 20 karakterden uzun ilk satır.
    #    "Original Article" gibi kısa etiketler bu filtreye takılır.
    for satir in ilk_sayfa_metni.splitlines():
        satir = satir.strip()
        if len(satir) > 20:
            return satir
    return "(başlık bulunamadı)"


def ozeti_bul(metin: str) -> str:
    """'Abstract' kelimesinden sonra, 'Keywords' veya 'Introduction'a kadar olan metni alır."""
    # Regex'in anlamı:
    #   \bAbstract\b       -> "Abstract" kelimesi
    #   [\s:.\-]*          -> arkasından gelen boşluk, iki nokta vb.
    #   (.+?)              -> özet metni (mümkün olan en kısa parça)
    #   (?=Keywords|...)   -> bu kelimelerden birini görünce dur (onları almadan)
    desen = re.compile(
        r"\bAbstract\b[\s:.\-]*(.+?)"
        r"(?=\bKey\s?words?\b|\n\s*(?:1\.?\s*)?Introduction\b)",
        flags=re.IGNORECASE | re.DOTALL,
    )
    eslesme = desen.search(metin)
    if not eslesme:
        return ""
    return metni_temizle(eslesme.group(1))


def makaleyi_isle(pdf_yolu: Path) -> dict:
    """Tek bir PDF için başlık ve özeti içeren bir sözlük (dict) döndürür."""
    reader = PdfReader(pdf_yolu)
    ilk_sayfa = reader.pages[0].extract_text() or ""
    ham_metin = pdf_metnini_oku(pdf_yolu, BAKILACAK_SAYFA)

    return {
        "dosya": pdf_yolu.name,
        "baslik": metni_temizle(basligi_bul(reader, ilk_sayfa)),
        "ozet": ozeti_bul(gurultu_satirlarini_at(ham_metin)),
    }


# ---------------------------------------------------------------
# 3) Ana program
# ---------------------------------------------------------------
def main() -> None:
    # Windows konsolunda Türkçe ve özel karakterler (ö, ş, ø) düzgün görünsün.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # Klasör yoksa oluştur ve kullanıcıya ne yapacağını söyle.
    if not PDF_KLASORU.exists():
        PDF_KLASORU.mkdir(parents=True)
        print(f"'{PDF_KLASORU}' klasörünü oluşturdum.")
        print("PDF makalelerini bu klasöre koyup programı tekrar çalıştır.")
        return

    pdf_dosyalari = sorted(PDF_KLASORU.glob("*.pdf"))
    if not pdf_dosyalari:
        print(f"'{PDF_KLASORU}' içinde PDF yok. Birkaç makale koyup tekrar dene.")
        return

    makaleler = []
    for sira, pdf_yolu in enumerate(pdf_dosyalari, start=1):
        try:
            makale = makaleyi_isle(pdf_yolu)
        except Exception as hata:  # bozuk ya da şifreli PDF olursa program durmasın
            print(f"[{sira}] {pdf_yolu.name} okunamadı: {hata}")
            continue

        makaleler.append(makale)
        ozet = makale["ozet"] or "(özet bulunamadı)"
        print("=" * 70)
        print(f"[{sira}] Dosya : {makale['dosya']}")
        print(f"    Başlık: {makale['baslik']}")
        print(f"    Özet  : {ozet[:300]}{'...' if len(ozet) > 300 else ''}")
        print(f"    (özet uzunluğu: {len(makale['ozet'])} karakter)")

    # Sonuçları JSON olarak kaydet. ensure_ascii=False -> Türkçe karakterler okunaklı kalır.
    with open(CIKTI_DOSYASI, "w", encoding="utf-8") as f:
        json.dump(makaleler, f, ensure_ascii=False, indent=2)

    print("=" * 70)
    print(f"{len(makaleler)} makale okundu ve '{CIKTI_DOSYASI.name}' dosyasına kaydedildi.")


# Bu satır: dosya doğrudan çalıştırılırsa main() çalışsın,
# başka bir dosyadan import edilirse çalışmasın.
if __name__ == "__main__":
    main()
