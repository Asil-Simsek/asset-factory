# Asset Factory V1.3 - yerel stil LoRA egitimi

## Ne var / ne yok?

Bu paket EGITIM KODUDUR. Egitilmis agirlik, hazir stil dataset'i, Supercell/Squad Busters artwork'u veya yeni taban model icermez.
Hedef: kalin koyu konturlar, iri/yuvarlatilmis formlar, doygun renkler ve sade boyali malzemeler. Gercekci ahsap damari, ince metal isciligi ve ince konturlu 3D envanter render'i hedef degildir.
Bu ilk pilot TEK OBJELI PROP'lar icindir. Karakter sahnesi, reklam afisi ve ikon grid'lerini ayni kucuk egitim setine karistirmayin.

Hedef stil referansi olarak bir oyunu gostermek ile o oyunun sanat dosyalarini ticari egitimde kullanma hakki farklidir.
Supercell'in Fan Content Policy'si ticari egitim/LoRA dagitimi icin genel bir izin olarak kabul edilmez. Size ait veya bu kullanimlar icin haklari acikca uygun gorseller kullanin. Kullanici beyanlari otomatik hukuki dogrulama degildir.

## Kurulum

V1.2 uzerine APPLY_UPDATE.py ile uygulanir. Kaynak dosyalari yedeklenir; yerel degisiklik varsa ezmeden durur.
SDXL, IP-Adapter, .venv, data/ ve training/ icindeki kullanici dosyalari degistirilmez.
requirements-ai.txt DEGISMEDI. Mevcut torch 2.10.0 CUDA, diffusers 0.36.0, transformers 4.57.3, accelerate 1.12.0, peft 0.18.0 kullanilir.
Bu uygulama icin bitsandbytes, xFormers, datasets, TensorBoard veya W&B kurulmaz. Egitimde ucretli API yoktur, internete model/veri gonderilmez.

PowerShell (proje ana klasorunde):

```powershell
.\.venv\Scripts\python.exe -m asset_factory train-init
.\.venv\Scripts\python.exe -m asset_factory serve --backend sdxl --offload model
```

Tarayicinin ADRES CUBUGU: `http://127.0.0.1:7860/training`
Bu URL ve asagidaki klasor isimleri PowerShell komutu degildir.

## Veri hazirlama

Arayuzden birden fazla PNG/JPEG/WebP yukleyin. Alternatif: `training/outlined_casual_v1/inbox` klasorune kopyalayin ve yeniden tara dugmesine basin.
Her dosya en fazla 8 MiB, en az 256 px her kenarda ve en fazla 25 megapiksel olmali. Animasyon/SVG desteklenmez.
Yeni gorseller varsayilan olarak DISARIDA kalir; hicbir hak veya stil onayi otomatik isaretlenmez.

Her kart icin:
- Kisa Ingilizce nesne aciklamasi: `one golden key with a round handle, isolated on white background`.
- Kategori: `key`, `chest`, `potion`, `gem` gibi.
- Grup: ayni tasarimin varyantlari ayni grup; ornegin `key_design_01`. Ayni grup egitim ve dogrulamaya bolunemez.
- Kaynak, lisans ve izin/sahiplik kaniti. Uydurma `CC0` veya sahte sahiplik bilgisi girmeyin.
- Egitim, ticari kullanim ve LoRA dagitimi icin hak onaylari; ayrica hedef stil onayi.
- Egitim veya dogrulama secimi. Dogrulama gorselleri optimizasyona GIRMEZ.
- O kartin kaydet dugmesine basin. En son `Kaydedilmis veri setini hazirla`.

Arayuz otomatik caption yazmaz, telif/ozgunluk/stil dedektoru calistirmaz ve kaynak haklarini teyit etmez.
Aciklamaya marka/oyun adi, `in the style of`, sanatci adi veya uzun stil paragraflari koymayin. `afoutlinedv1` ifadesi sistem tarafindan eklenir.
Metin encoder'lari ve tokenizer'lar sabittir; bu yeni bir ogrenen tokenizer token'i degil, mevcut tokenizer ile kodlanan bir tetik ifadedir.
Uzun caption CLIP sinirini asarsa sessizce kesilmez; cache hazirlama hatayla durur.

Onerilen ilk calisma: 40-60 temiz gorsel, 4 veya daha cok nesne turu; bunlardan en az 4-8'i dogrulama icin ayri.
Yazilim minimumlari: donanim denemesi 4 egitim + 1 dogrulama; normal pilot 24 egitim + 4 dogrulama ve egitimde 4 kategori.
Bu sayilar muhendislik kontrol esikleridir; evrensel teknik minimum veya kalite garantisi degildir.
Ayni resmi farkli adla kopyalamak dataset'i buyutmez. Tam piksel kopyalari engellenir; anlamsal yakin-kopyalari insan ayirmalidir.

PNG alpha beyaz uzerine birlestirilir; oran bozulmadan kareye bosluk eklenir. Otomatik kirpma, resmin tumunu bozacak esnetme veya renk augmentasyonu yapilmaz.
Dosya hash'i degisirse onceki inceleme onaylari iptal edilir. Hazir dataset ve model hash'leri cache'i ve egitim kaydini belirler.

## GPU denemesi ve asil egitim

Sunucu terminalinde Ctrl+C ile Factory'yi DURDURUN. Kilit ayni data/ klasorundeki uretim ve egitimin bir arada calismasini engeller; diger uygulamalari veya baska data-dir kullanan surecleri yonetmez.

```powershell
.\.venv\Scripts\python.exe -m asset_factory train-check --smoke
.\.venv\Scripts\python.exe -m asset_factory train-style --smoke
```

Ilk komut veri/model/ortam kontroludur. VRAM'e sigdigini ancak IKINCI komut, gercek iki optimizer adimi calisarak olcer.
Smoke agirliklari uretime alinmaz ve iyi stil ogrendigini gostermez.

24 + 4 ve 4 kategori kosulu saglandiginda:

```powershell
.\.venv\Scripts\python.exe -m asset_factory train-check
.\.venv\Scripts\python.exe -m asset_factory train-style
```

Varsayilan `train_config.json`:

| Ayar | Deger |
|---|---|
| Cozunurluk | 768 kare |
| UNet LoRA rank / alpha | 16 / 16 |
| Optimizer adimi | 1000 |
| Batch / accumulation | 1 / 4 |
| Learning rate | 0.0001; 50 adim isinma |
| Checkpoint | 200 optimizer adiminda bir |
| Precision | Donuk UNet/CLIP fp16; LoRA parametreleri fp32; VAE fp32 |
| Optimizer | PyTorch AdamW, yalniz LoRA parametreleri |
| Bellek | Donuk CLIP/VAE onhesaplama + gradient checkpointing + PyTorch SDPA |
| Log | Yerel metrics.jsonl; W&B/telemetri yok |

1000 optimizer adimi = normal ayarlarda 4000 tek-ornek mikro adimidir; 1000 epoch degildir.
Bu ayarlar baslangic profili, RTX 3060 12 GB icin dogrulanmis optimum veya bellege sigma garantisi degildir.
CUDA OOM olursa diger GPU uygulamalarini kapatin. Gerekirse config'te `resolution: 512` ile YENI smoke deneyin. Bu daha dusuk cozunurluklu bir uzlasmadir; sessiz otomatik kalite dusurme yapilmaz.
Asil egitim suresini smoke/cache/ilk adim loglarindan olcun; burada GPU suresi olculmedi.

Egitim sirasinda dogrulama setindeki sabit-gurultulu loss kaydedilir. Bu loss bir sanat stili/ozgunluk puani DEGILDIR.
Cache icinde iki CLIP encoder ayri ayri, sonra VAE yuklenir/silinir. UNet egitiminde bu uc model GPU'da tutulmaz.
Metin encoder'lari ve VAE egitilmez, SDXL taban dosyalari degistirilmez.

## Duraklatma / devam

Ctrl+C en son tamamlanan optimizer adimindaki durumu kaydetmeye calisir. Sert kapanmada son tamamlanmis checkpoint kullanilir.
Cache olustururken kesinti olursa UNet checkpoint'i olmayabilir; yeni egitim baslatin.

```powershell
.\.venv\Scripts\python.exe -m asset_factory train-style --resume "LOGDAKI_TRAIN_RUN_ID"
```

Bu satirdaki RUN_ID bir ornektir; gercek id egitimin basinda/logda yazilir.
Resume ayni dataset/model/config hash'lerini ister. Konfigurasyonu degistirerek ayni optimizer durumuna devam edilmez.
Resume icin yalniz bu uygulamanin kendi checkpoint dosyalarini kullanin; tensor-only state load ve dosya hash kontrolu uygulanir.
Karsilastirma ve yeniden baslama farkli cihaz/surumlerde bit-esit tekrar uretim garantisi vermez.

## Gorsel dogrulama

```powershell
.\.venv\Scripts\python.exe -m asset_factory validate-style
```

Varsayilan: 6 nesne tanimi x 2 seed = 12 eslestirilmis karsilastirma / 24 gorsel.
Sol: ayni taban SDXL. Sag: egitilmis LoRA. Prompt, seed, boyut, 30 adim ve guidance=6 eslestirilir.
Son komut `comparison` alaninda bir HTML dosyasinin tam yolunu verir. Bu dosyayi Dosya Gezgini ile acin.
Egitimde gormedigi nesneleri denemek icin egitime BASLAMADAN ONCE config'teki validation_prompts listesini kendi dataset'inize gore degistirin.
Program listeyi otomatik anlamsal olarak dataset'le karsilastirmaz; varsayilan key/potion nesneleri dataset'inizde bulunabilir.
512 egitim pilotunun gorsel karsilastirmasi mevcut Factory'nin destekledigi en dusuk boyut olan 768'de uretilir; kayda yazilir.

Baska checkpoint veya LoRA siddeti:

```powershell
.\.venv\Scripts\python.exe -m asset_factory validate-style --checkpoint checkpoint-000600 --scale 0.8
```

600 burada ornektir; gercekte var olan checkpoint adini kullanin. Son checkpoint otomatik olarak en iyi kabul edilmez.
Gorunen kontur, malzeme sadeligi, farkli nesnelerde tutarlilik ve kaynak tasarima asiri benzerligi kontrol edin.
LoRA stil disi sonuc verebilir. Otomatik sanat yonu siniflandiricisi bu surumde YOKTUR.

## Onaylanan LoRA'yi aktif et

YALNIZCA gorsel karsilastirmayi ve haklari gercekten inceledikten sonra:

```powershell
.\.venv\Scripts\python.exe -m asset_factory activate-style --id outlined_casual_v1 --reviewer "operator" --style-reviewed --rights-confirmed
```

`operator` yerine onayi veren kisinin adini yazin. Bu onay bayraklarini inceleme yapmadan kullanmayin.
Son basarili karsilastirmanin AYNI agirligi ve LoRA siddeti kaydedilir. Smoke dosyalari kabul edilmez.
Base-model lisansi ve dataset manifest'i registry'ye kopyalanir; bunlar ucuncu taraf hak garantisi degildir.
Ayni LoRA ID'si ezilmez. Ikinci versiyon icin yeni `--id outlined_casual_v2` kullanin.

Ardindan:

```powershell
.\.venv\Scripts\python.exe -m asset_factory serve --backend sdxl --offload model
```

Ana sayfayi Ctrl+F5 ile yenileyin. Sunucu, yeni isleri sabit stil/LoRA ve karsilastirmada kullanilan prop-boyut/adim/guidance ayarlariyla kaydeder; referans/img2img bu kilitli profil icin kapatilir.
Stil/LoRA dosyalari eksikse genel SDXL'ye donulmez. Eski kuyruk isleri kilitle uyumsuzsa yeniden gonderilmelidir.
Her asset onayinda AYRICA stil kutusu vardir. Eski stildeki veya stil onaysiz asset aktif profil altinda export edilemez.
Bu bir model-secim kilididir; uretilen piksellerin kusursuz stilde olacaginin garantisi degildir.

## Test kapsam

TEST_REPORT_V1_3.md'yi okuyun. Yerel CPU/kontrol testleri CUDA SDXL egitiminin, PEFT save/load uyumunun veya hedef sanat kalitesinin kaniti degildir.
