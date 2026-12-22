# Migren ve Dijital Sağlık Literatür Asistanı

Ders projesi, konu 4.1: Hibrit Arama ve RAG Entegrasyonu.

Şu anki durum: **Adım 1**. Program, PDF makalelerin başlığını (title) ve özetini (abstract) okuyor ve `data/makaleler.json` dosyasına kaydediyor.

## Klasör yapısı

```
literatur-asistani/
├── makale_oku.py      # Adım 1: başlık ve özet okuma
├── requirements.txt   # gereken Python kütüphaneleri
├── README.md          # bu dosya
└── data/
    ├── pdfs/          # makale PDF'leri buraya (program ilk çalışmada oluşturur)
    └── makaleler.json # programın çıktısı
```

## Windows'ta çalıştırma (PowerShell)

Komutları proje klasörünün içinde çalıştır. PowerShell'i açıp klasöre geç:

```powershell
cd $HOME\Documents\literatur-asistani
```

**1. Python sürümünü kontrol et** (3.10 veya üstü olmalı):

```powershell
python --version
```

"Python bulunamadı" dersen python.org'dan Python'u kur. Kurulumun ilk ekranında **Add python.exe to PATH** kutusunu işaretle, sonra PowerShell'i kapatıp yeniden aç.

**2. Sanal ortam (virtual environment) oluştur:** projenin kütüphaneleri bilgisayarın geri kalanından ayrı durur.

```powershell
python -m venv .venv
```

**3. Sanal ortamı aç:**

```powershell
.\.venv\Scripts\Activate.ps1
```

Satırın başında `(.venv)` görürsen tamam. Bu komut "running scripts is disabled" hatası verirse 3. adımı atla ve aşağıdaki komutlarda `python` yerine `.\.venv\Scripts\python.exe` yaz.

**4. Kütüphaneyi kur:**

```powershell
python -m pip install -r requirements.txt
```

**5. Programı çalıştır:**

```powershell
python makale_oku.py
```

İlk çalıştırmada `data\pdfs` klasörünü oluşturur. Makale PDF'lerini bu klasöre kopyala ve 5. adımı tekrarla.

## Kod ne yapıyor?

1. `data/pdfs` içindeki her PDF'i `pypdf` ile açar.
2. **Başlık:** önce PDF'in metadata'sındaki "Title" alanına bakar. Orada anlamlı bir başlık yoksa ilk sayfanın ilk uzun satırını alır.
3. **Özet:** ilk iki sayfanın metninde bir regex (düzenli ifade) ile "Abstract" kelimesini arar. Ondan sonra gelen metni "Keywords" ya da "Introduction" kelimesine kadar alır.
4. **Temizlik:** satır sonunda bölünmüş kelimeleri birleştirir ("tempera-ture" → "temperature"), fazla boşlukları siler. Bazı dergilerin kenar notlarını ("Received:", "Academic Editor:") özetin içinden çıkarır.
5. Her makaleyi ekrana yazar ve hepsini `data/makaleler.json` dosyasına kaydeder. Sonraki adımlar (BM25, embedding araması, RAG) bu dosyayı kullanacak.

## Not

Makale PDF'leri telif hakkı taşıyabilir. Public GitHub deposuna PDF'leri değil, yalnızca kodu ve gerekirse başlık ile özet bilgisini koyacağız. Bunu `.gitignore` ile GitHub adımında ayarlayacağız.
