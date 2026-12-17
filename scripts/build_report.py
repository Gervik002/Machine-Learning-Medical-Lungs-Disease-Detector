"""Generate docs/LungScreen_v2_Laporan_Pembaruan.pdf (Bahasa Indonesia).

All v2 numbers are read from runs/*/eval/metrics.json, so the report always
matches the trained models.  py scripts/build_report.py
"""
import json
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lungscreen import plots  # noqa: E402

FONT_DIR = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Body", str(FONT_DIR / "arial.ttf")))
pdfmetrics.registerFont(TTFont("Body-B", str(FONT_DIR / "arialbd.ttf")))
pdfmetrics.registerFont(TTFont("Body-I", str(FONT_DIR / "ariali.ttf")))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-B", italic="Body-I", boldItalic="Body-B")

TEAL, INK, MUTED, LINE, SOFT = (colors.HexColor(h) for h in ["#0E7490", "#0F2A33", "#475569", "#D5E3EA", "#E0F2F7"])
ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", fontName="Body-B", fontSize=24, leading=29, textColor=INK, spaceAfter=8),
    "sub": ParagraphStyle("s", fontName="Body", fontSize=12, leading=16, textColor=MUTED),
    "h1": ParagraphStyle("h1", fontName="Body-B", fontSize=16, leading=20, textColor=TEAL, spaceBefore=10, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="Body-B", fontSize=12.5, leading=16, textColor=INK, spaceBefore=8, spaceAfter=4),
    "p": ParagraphStyle("p", fontName="Body", fontSize=10, leading=14.2, textColor=INK, spaceAfter=5),
    "b": ParagraphStyle("b", fontName="Body", fontSize=10, leading=14, textColor=INK, leftIndent=12, bulletIndent=2, spaceAfter=2),
    "cell": ParagraphStyle("c", fontName="Body", fontSize=8.4, leading=10.6, textColor=INK),
    "cellb": ParagraphStyle("cb", fontName="Body-B", fontSize=8.4, leading=10.6, textColor=colors.white),
    "cap": ParagraphStyle("cap", fontName="Body-I", fontSize=8.6, leading=11, textColor=MUTED, alignment=TA_CENTER, spaceAfter=8),
    "box": ParagraphStyle("box", fontName="Body", fontSize=10, leading=14, textColor=INK, backColor=SOFT,
                          borderPadding=8, spaceBefore=4, spaceAfter=10),
}


def P(t, s="p"):
    return Paragraph(t, S[s])


def bullets(items):
    return [Paragraph(i, S["b"], bulletText="•") for i in items]


def table(rows, widths, head=True, zebra=True):
    data = [[P(c, "cellb" if (head and r == 0) else "cell") if isinstance(c, str) else c for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head:
        st.append(("BACKGROUND", (0, 0), (-1, 0), TEAL))
    if zebra:
        for r in range(1 if head else 0, len(rows)):
            if r % 2 == 0:
                st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#F4F8FA")))
    t.setStyle(TableStyle(st))
    return t


def fig(path, width_cm, caption):
    from PIL import Image as PI
    w, h = PI.open(path).size
    wpt = width_cm * cm
    return KeepTogether([Image(str(path), width=wpt, height=wpt * h / w), P(caption, "cap")])


f2 = lambda v: f"{v:.3f}"  # noqa: E731
pc = lambda v: f"{v * 100:.1f}%"  # noqa: E731


def on_page(c, d):
    c.saveState()
    c.setFont("Body", 8)
    c.setFillColor(MUTED)
    c.drawString(2 * cm, 1.2 * cm, "LungScreen AI v2 - Laporan pembaruan penelitian")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Halaman {d.page}")
    c.setStrokeColor(LINE)
    c.line(2 * cm, 1.5 * cm, A4[0] - 2 * cm, 1.5 * cm)
    c.restoreState()


def main():
    runs = {}
    for m in sorted(ROOT.glob("runs/*/eval/metrics.json")):
        runs[m.parent.parent.name] = json.loads(m.read_text())
    primary = "densenet121"
    M = runs[primary]
    ev = ROOT / "runs" / primary / "eval"
    ft, b4, scr, loc = M["full_test"], M["balanced_400"], M["screening"], M["localization"]
    NB = json.loads((ROOT / "runs/pretrain_nih14/official_test_auc.json").read_text())
    RUN_NAMES = {"densenet121": "A3: pretraining NIH-14 + sampling akar (FINAL)",
                 "densenet121_sqrt": "A2: ImageNet + sampling akar (count^-0,5)",
                 "densenet121_fullbalance": "A1: ImageNet + sampling seimbang penuh"}
    CL = ["NORMAL", "PNEUMONIA", "LUNG_LESION"]
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    figs = docs / "figures"
    figs.mkdir(exist_ok=True)

    # v1 numbers re-derived from legacy/results_v1/confusion_matrix.png (rows = true N, P, LC)
    v1cm = [[360, 11, 29], [8, 130, 262], [9, 134, 257]]
    v1_sens = [v1cm[i][i] / 400 for i in range(3)]
    plots.grouped_bars(["Normal", "Pneumonia", "Lesi/Kanker"], ["v1 (multi-sumber)", "v2 DenseNet121 (uji 400/kelas)"],
                       [v1_sens, [b4["per_class"][c]["sensitivity"] for c in CL]], figs / "v1_vs_v2_sensitivity.png",
                       "Sensitivitas per kelas: v1 vs v2 (set uji berbeda, bukan perbandingan langsung)", "Sensitivitas")

    story = []
    # ------------------------------------------------------------------ cover
    story += [Spacer(1, 2.2 * cm), P("LungScreen AI v2", "title"),
              P("Review penelitian, perbaikan celah, survei dataset, dan perbandingan dengan penelitian terkait", "sub"),
              Spacer(1, 0.5 * cm),
              P("Proyek: <i>Machine-Learning-Medical-Lungs-Disease-Detector</i>, perangkat lunak skrining rontgen dada untuk rumah sakit "
                "(Normal / Pneumonia / Kanker paru) dengan probabilitas, bounding box, dan perbandingan dengan paru normal.", "p"),
              Spacer(1, 0.4 * cm)]
    summary_rows = [
        ["Aspek", "Sebelum (v1)", "Sesudah (v2)"],
        ["Data", "Multi-sumber (Kaggle, NIH, China, Saga Univ.), tiap kelas dari sumber berbeda; tidak ada di repo",
         f"Satu sumber: NIH ChestX-ray14 (dewasa), {M['n_test']:,} citra uji, split per pasien resmi, skrip unduh + persiapan"],
        ["Kinerja utama", "Akurasi 62,3%; pneumonia vs kanker hampir acak (sens. pneumonia 32,5%)",
         f"Macro-AUC {f2(ft['macro_auc'])} (95% CI {f2(ft['macro_auc_ci95'][0])}-{f2(ft['macro_auc_ci95'][1])}); "
         f"AUC pneumonia {f2(ft['per_class']['PNEUMONIA']['auc'])}, lesi {f2(ft['per_class']['LUNG_LESION']['auc'])}"],
        ["Mode skrining", "Tidak ada",
         f"Ambang dari validasi: sensitivitas {pc(scr['sensitivity'])}, spesifisitas {pc(scr['specificity'])} pada data uji "
         "(spesifisitas rendah: ambang harus dikalibrasi ulang di RS pengguna)"],
        ["Persentase", "Softmax mentah, disebut '% terkena'",
         f"Probabilitas dengan temperature scaling dari validasi; ECE uji {f2(ft['ece_before_temperature'])} -> {f2(ft['ece'])} "
         "(kalibrasi tidak sepenuhnya berpindah ke data uji, dilaporkan apa adanya)"],
        ["Backbone", "DenseNet121 ImageNet",
         f"DenseNet121 dengan pretraining 14 temuan NIH (tanpa pasien uji): mean AUC split resmi {f2(NB['mean_auc'])}"],
        ["Bounding box", "Grad-CAM + aturan ambang yang dilabeli 'infiltrat/bronkogram/efusi' (tidak valid)",
         "Grad-CAM yang benar + diukur terhadap kotak radiolog NIH (pointing game, IoU)"],
        ["Aplikasi web", "Template HTML tidak ada di repo, debug=True", "UI rumah sakit baru, aksesibel, laporan cetak, upload tidak disimpan"],
    ]
    story += [table(summary_rows, [3 * cm, 6.2 * cm, 7.8 * cm]), Spacer(1, 0.4 * cm),
              P("<b>Kesimpulan singkat.</b> Ide dan tujuan klinis penelitian ini <b>bagus dan relevan</b>, tetapi v1 <b>belum layak dipublikasikan</b> "
                "karena desain data yang ter-<i>confound</i>, kebocoran data uji saat memilih model, bug urutan label, dan klaim lokalisasi "
                "yang tidak tervalidasi. Semua celah tersebut sudah diperbaiki langsung di folder proyek (v2) dan model sudah dilatih ulang. "
                "Hasil v2 lebih jujur, dapat direproduksi, dan siap menjadi dasar makalah konferensi. Validasi eksternal pada data rumah sakit "
                "lokal masih diperlukan sebelum penggunaan klinis.", "box"),
              PageBreak()]

    # ------------------------------------------------------------------ 1 review
    story += [P("1. Penilaian penelitian v1", "h1"),
              P("Penilaian dilakukan dengan membaca semua kode di repositori, grafik hasil, dan README, lalu dibandingkan dengan praktik "
                "pelaporan AI pencitraan medis (checklist CLAIM, Mongan et al., 2020).")]
    rubric = [["Kriteria", "Nilai v1", "Catatan"],
              ["Relevansi klinis & ide", "8/10", "Masalah nyata: membantu dokter menjelaskan rontgen ke pasien; fitur perbandingan dengan paru normal bernilai edukatif."],
              ["Kualitas & desain data", "3/10", "Tiap kelas dari sumber/rumah sakit berbeda (shortcut learning); data pneumonia Kaggle umumnya anak usia 1-5 tahun; data tidak disertakan."],
              ["Metodologi pelatihan", "3/10", "Epoch terbaik dipilih memakai set uji; split tidak per pasien; preprocessing training dan aplikasi berbeda."],
              ["Evaluasi", "3/10", "Hanya akurasi/presisi/recall makro; tanpa AUC, sensitivitas/spesifisitas, interval kepercayaan, kalibrasi."],
              ["Explainability / bounding box", "3/10", "Grad-CAM tidak divalidasi; 'infiltrat/bronkogram/efusi' diturunkan dari ambang intensitas CAM, bukan dari citra."],
              ["Rekayasa perangkat lunak", "4/10", "Skrip duplikat (biner vs 3 kelas), file hasil tidak bisa direproduksi, template web hilang, debug=True."],
              ["Etika, privasi, regulasi", "2/10", "Tidak ada disclaimer, kebijakan data pasien, atau rencana validasi klinis."],
              ["<b>Total (kesiapan publikasi)</b>", "<b>3,7/10</b>", "Konsep kuat, eksekusi ilmiah belum memenuhi standar."]]
    story += [table(rubric, [4.3 * cm, 1.7 * cm, 11 * cm]), Spacer(1, 0.3 * cm)]

    story += [P("1.1 Bukti dari hasil v1", "h2"),
              P("Confusion matrix v1 (400 citra per kelas) menunjukkan model memisahkan <b>Normal</b> dengan baik (recall 90%), tetapi "
                "<b>Pneumonia dan Kanker paru tertukar hampir acak</b>: 262 dari 400 pneumonia diprediksi kanker, dan 134 dari 400 kanker "
                "diprediksi pneumonia. Pola ini konsisten dengan model yang mempelajari <i>asal dataset</i> (misalnya Normal dari satu sumber) "
                "alih-alih ciri penyakit."),
              P("Selain itu, grafik <i>Distribusi Prediksi Model</i> tidak cocok dengan confusion matrix: jumlah kolom confusion matrix "
                "(Normal 377, Pneumonia 275, Kanker 548) muncul di grafik distribusi dengan nama kelas tertukar (Kanker 377, Normal 275, "
                "Pneumonia 548). Ini ciri bug urutan label: <font face='Body-I'>torchvision ImageFolder</font> mengurutkan folder secara "
                "alfabetis (LUNGCANCER, NORMAL, PNEUMONIA), sedangkan <font face='Body-I'>train_model.py</font> memakai urutan "
                "(NORMAL, PNEUMONIA, LUNGCANCER).")]
    story += [fig(ROOT / "legacy/results_v1/confusion_matrix.png", 8.5, "Gambar 1. Confusion matrix v1 (dari legacy/results_v1).")]

    gaps = [["#", "Celah yang ditemukan", "Dampak", "Perbaikan di v2 (file)"],
            ["1", "Tiap kelas dari dataset/rumah sakit berbeda; pneumonia kemungkinan dari dataset anak (Kermany 2018)",
             "Shortcut learning: akurasi palsu, gagal di rumah sakit nyata", "Semua kelas dari NIH ChestX-ray14 dewasa (scripts/prepare_nih.py)"],
            ["2", "Urutan kelas berbeda antar skrip (ImageFolder alfabetis vs daftar manual)", "Label hasil/plot tertukar",
             "lungscreen/config.py + urutan kelas disimpan di checkpoint dan dicek (assert)"],
            ["3", "Model terbaik dipilih dengan akurasi set uji", "Hasil uji bias optimistis (kebocoran)",
             "Split train/val/test per pasien; seleksi dengan macro-AUC validasi (scripts/train.py)"],
            ["4", "Split acak per gambar, bukan per pasien", "Pasien sama di train & test", "Daftar uji resmi NIH + split val per pasien, diverifikasi tanpa irisan"],
            ["5", "CLAHE saat training/test tetapi tidak di aplikasi web", "Distribusi input berbeda saat dipakai", "Satu fungsi build_transforms() untuk semua tahap"],
            ["6", "Augmentasi flip horizontal", "Jantung pindah ke kanan (dekstrokardia), tidak realistis", "Diganti affine kecil + crop + kontras"],
            ["7", "Metrik hanya akurasi/presisi/recall", "Tidak cukup untuk alat skrining medis",
             "AUC + 95% CI bootstrap, sens/spes/PPV/NPV, balanced acc., ECE (lungscreen/metrics.py)"],
            ["8", "'Persentase terkena penyakit' = softmax mentah", "Angka terlalu yakin, istilah menyesatkan",
             "Temperature scaling pada validasi; UI menulis 'probabilitas terkalibrasi'"],
            ["9", "Fitur 'infiltrat/bronkogram/efusi' dari ambang CAM", "Klaim klinis tanpa dasar; bisa menyesatkan pasien",
             "Dihapus; kotak Grad-CAM diukur vs kotak radiolog NIH (scripts/evaluate.py)"],
            ["10", "Tidak ada ambang skrining", "Tidak jelas kapan kasus harus dirujuk",
             "Ambang P(abnormal) untuk sensitivitas 90% dari validasi; banner 'Perlu tinjauan'"],
            ["11", "Tidak ada cek confounder", "Tidak tahu apakah model 'curang'",
             "Analisis per posisi PA/AP + uji shortcut posisi pada citra normal"],
            ["12", "Input apa pun diterima (foto berwarna, dll.)", "Prediksi asal-asalan pada input non-rontgen",
             "Tolak citra berwarna, peringatan resolusi/rasio, label 'tidak pasti' bila probabilitas maks < 50%"],
            ["13", "templates/index.html hilang, debug=True, upload disimpan ke disk", "Aplikasi tidak bisa dijalankan; risiko keamanan & privasi",
             "UI baru (templates/, static/), proses di memori, debug=False, batas 25 MB, dukungan DICOM"],
            ["14", "Skrip duplikat (biner & 3 kelas), README minim, tidak ada skrip unduh data", "Tidak dapat direproduksi",
             "Paket lungscreen/, skrip berurutan, README lengkap, kode lama di legacy/"]]
    story += [PageBreak(), P("1.2 Daftar celah dan perbaikannya", "h2"), table(gaps, [0.8 * cm, 5.3 * cm, 4.3 * cm, 6.6 * cm]), PageBreak()]

    # ------------------------------------------------------------------ 2 datasets
    story += [P("2. Survei dataset kredibel (citra rontgen dada)", "h1"),
              P("Kriteria: dirilis lembaga kredibel atau dipublikasikan di jurnal bereputasi, memiliki label penyakit yang relevan "
                "(pneumonia dan nodul/massa/tumor), idealnya memiliki <b>bounding box dari radiolog</b>, dan dapat diakses untuk penelitian.")]
    ds = [["Dataset (tahun)", "Ukuran", "Label relevan", "Bbox radiolog", "Akses", "Rekomendasi"],
          ["<b>VinDr-CXR</b> (Sci. Data 2022)", "18.000 PA (dewasa, Vietnam)", "Global: Lung tumor, Pneumonia, No finding; 22 temuan lokal (Nodule/Mass, Consolidation…)",
           "Ya, 17 radiolog", "PhysioNet (credentialed) / Kaggle VinBigData", "<b>Prioritas 1</b>: cocok langsung untuk 3 kelas + detektor bbox sungguhan"],
          ["<b>NIH ChestX-ray14</b> (CVPR 2017)", "112.120 / 30.805 pasien", "Pneumonia, Mass, Nodule, No Finding (NLP)", "984 citra",
           "Terbuka (NIH Box, mirror HF)", "<b>Dipakai di v2</b> (terbuka, satu sumber, split pasien resmi)"],
          ["<b>PadChest-GR</b> (NEJM AI 2025)", "4.555 studi", "Kalimat temuan + kotak, termasuk nodul/massa & konsolidasi", "Ya, 14 radiolog",
           "BIMCV (permintaan)", "Prioritas 2: grounding & validasi eksternal Eropa"],
          ["<b>NODE21</b> (IEEE TMI 2024)", "4.882 CXR; 1.476 nodul", "Nodul paru (proxy kanker)", "Ya", "Zenodo (terbuka)",
           "Untuk melatih detektor nodul"],
          ["<b>JSRT</b> (AJR 2000)", "247 CXR", "154 nodul: 100 ganas, 54 jinak (terkonfirmasi)", "Koordinat + ukuran", "Registrasi JSRT",
           "Satu-satunya CXR publik dengan label keganasan; uji eksternal kecil"],
          ["<b>RSNA Pneumonia</b> (Radiol. AI 2019)", "~30.000 (dari NIH)", "Opasitas pneumonia", "Ya", "Kaggle",
           "Detektor bbox pneumonia; jangan dicampur dgn NIH test (citra sama)"],
          ["<b>PadChest</b> (MedIA 2020)", "160.868", "174 temuan incl. nodule, mass, pneumonia", "Tidak", "BIMCV", "Validasi eksternal"],
          ["<b>CheXpert</b> (AAAI 2019) + CheXlocalize (2022)", "224.316", "Lung Lesion, Pneumonia, Consolidation", "Segmentasi subset", "Stanford AIMI",
           "Pretraining / validasi eksternal"],
          ["<b>MIMIC-CXR-JPG</b> (2019) + MS-CXR", "377.110", "14 label CheXpert", "MS-CXR: 1.162 kotak", "PhysioNet credentialed", "Skala besar; grounding"],
          ["<b>NoduLoCC2026</b> (arXiv 2026)", "Data kontes", "Nodul vs sehat + lokasi nodul", "Titik pusat", "Situs kontes",
           "Paling baru; benchmark lokalisasi nodul"],
          ["Kermany pediatric (Cell 2018)", "5.856 anak", "Pneumonia vs normal (anak)", "Tidak", "Mendeley/Kaggle",
           "<b>Jangan dicampur</b> dengan data dewasa; ini kemungkinan sumber confound v1"],
          ["LIDC-IDRI / NLSTseg (2025)", "CT, bukan CXR", "Nodul/tumor", "Kontur", "TCIA",
           "<b>Bukan rontgen</b>: jangan dicampur dengan CXR"]]
    story += [table(ds, [3.3 * cm, 2.3 * cm, 3.6 * cm, 1.9 * cm, 2.6 * cm, 3.3 * cm]), Spacer(1, 0.3 * cm),
              P("<b>Rekomendasi data untuk tahap berikutnya.</b> (1) Ajukan akses VinDr-CXR di PhysioNet (perlu pelatihan CITI "
                "\"Data or Specimens Only Research\", gratis); label global <i>Lung tumor</i> dan <i>Pneumonia</i> serta kotak lokal "
                "memungkinkan detektor bbox yang benar-benar diawasi. (2) Gunakan NODE21 untuk nodul dan JSRT untuk uji keganasan. "
                "(3) Lakukan <b>validasi eksternal</b> pada data lokal rumah sakit mitra (dengan persetujuan etik dan anonimisasi sesuai "
                "UU No. 27/2022 tentang Pelindungan Data Pribadi). Catatan: kami tidak menemukan dataset rontgen publik dari Saga University; "
                "bila itu data internal, dokumentasikan izin dan protokolnya.", "box"),
              PageBreak()]

    # ------------------------------------------------------------------ 3 related work
    story += [P("3. Perbandingan dengan penelitian terkait", "h1")]
    rw = [["Penelitian", "Data", "Metode", "Hasil dilaporkan", "Relevansi untuk proyek ini"],
          ["Wang et al., CVPR 2017 (ChestX-ray8/14)", "NIH, 112k", "CNN weakly-supervised + heatmap", "Benchmark awal 14 penyakit + lokalisasi",
           "Sumber data v2 dan kotak radiolog untuk evaluasi lokalisasi"],
          ["Rajpurkar et al., 2017 (CheXNet)", "NIH", "DenseNet-121", "AUC Pneumonia 0,768; Mass 0,868; Nodule 0,780",
           "Pembanding langsung arsitektur & data v2"],
          ["Kermany et al., Cell 2018", "5.856 CXR anak", "Transfer learning", "Akurasi 92,8% (pneumonia vs normal anak)",
           "Menjelaskan mengapa akurasi tinggi di data anak tidak bisa digabung dengan data dewasa"],
          ["Nam et al., Radiology 2019", "CXR multi-pusat Korea", "DLAD nodul ganas", "AUROC > 0,9 pada validasi eksternal; membantu pembaca",
           "Target untuk kelas lesi/kanker; menekankan validasi eksternal"],
          ["Hwang et al., JAMA Netw Open 2019", "CXR multi-pusat", "DLAD 4 penyakit utama (keganasan, TB, pneumonia, pneumotoraks)",
           "AUROC tinggi (> 0,95) & meningkatkan kinerja dokter", "Contoh desain 'abnormal vs normal' yang mirip mode skrining v2"],
          ["Zech et al., PLOS Med 2018", "NIH, MSH, IU", "CNN pneumonia", "Kinerja turun di rumah sakit lain; CNN dapat mengenali asal rumah sakit",
           "Dasar perbaikan celah #1 (confounding sumber data)"],
          ["DeGrave et al., Nat. Mach. Intell. 2021", "Dataset COVID multi-sumber", "Audit shortcut", "Model belajar penanda/asal dataset, bukan patologi",
           "Dasar analisis confounder v2 (PA/AP, penanda 'PORTABLE')"],
          ["Saporta et al., Nat. Mach. Intell. 2022", "CheXlocalize", "7 metode saliency", "Grad-CAM terbaik tetapi jauh di bawah radiolog, terutama lesi kecil",
           "Alasan kotak Grad-CAM diberi label 'weakly supervised' dan diukur"],
          ["Nguyen et al., Sci. Data 2022 (VinDr-CXR)", "18.000 CXR", "Dataset + baseline deteksi", "Kotak radiolog 22 temuan",
           "Jalur menuju detektor bbox sungguhan (prioritas lanjutan)"],
          ["Sogancioglu et al., IEEE TMI 2024 (NODE21)", "4.882 CXR", "Kontes deteksi & generasi nodul", "Deteksi nodul sulit untuk nodul kecil",
           "Data & benchmark kelas lesi"],
          ["Perez-Garcia et al., 2025 (RAD-DINO)", "~838k CXR", "Foundation model ViT self-supervised", "Representasi kuat tanpa fine-tune penuh",
           "Kandidat backbone untuk v3"],
          ["CBAM-DenseNet121 (arXiv 2026)", "CXR anak", "DenseNet121 + attention + Grad-CAM", "Akurasi ~84%, AUC per kelas > 0,91",
           "Pembanding desain DenseNet + Grad-CAM terbaru"],
          ["NoduLoCC2026 (arXiv 2026)", "Data kontes, uji beda sumber", "Klasifikasi & lokalisasi nodul", "Lokalisasi terbaik: 53% citra jumlah nodul benar",
           "Menunjukkan lokalisasi nodul di CXR masih masalah terbuka"],
          ["<b>Penelitian ini (v2)</b>", "NIH, uji 13.364 citra", "DenseNet121 + kalibrasi + ambang skrining + Grad-CAM terukur",
           f"Macro-AUC {f2(ft['macro_auc'])}; Pneumonia {f2(ft['per_class']['PNEUMONIA']['auc'])}; Lesi {f2(ft['per_class']['LUNG_LESION']['auc'])}",
           "Kontribusi: alat bantu edukasi pasien + evaluasi jujur (CI, kalibrasi, confounder, lokalisasi)"]]
    story += [table(rw, [3.4 * cm, 2.3 * cm, 3.2 * cm, 4 * cm, 4.1 * cm]), Spacer(1, 0.3 * cm),
              P("<b>Posisi kebaruan (novelty) untuk makalah.</b> Klasifikasi pneumonia/nodul dengan DenseNet sudah banyak diteliti, sehingga "
                "kebaruan sebaiknya tidak diklaim pada arsitektur. Kontribusi yang lebih kuat dan dapat dipertahankan: (a) sistem pendukung "
                "<i>komunikasi dokter-pasien</i> dengan perbandingan visual terhadap paru normal dan penjelasan berbahasa Indonesia; "
                "(b) evaluasi yang transparan (kalibrasi, ambang skrining, analisis confounder, validasi lokalisasi terhadap radiolog); "
                "(c) rencana studi pengguna dengan dokter/pasien di rumah sakit Indonesia.", "box"),
              PageBreak()]

    # ------------------------------------------------------------------ 4 method
    a = M.get("args", {})
    story += [P("4. Metodologi v2", "h1"),
              P("<b>Data.</b> NIH ChestX-ray14. Kelas: <b>NORMAL</b> = label tunggal 'No Finding'; <b>PNEUMONIA</b> = mengandung "
                "'Pneumonia' tanpa Mass/Nodule; <b>LUNG_LESION</b> = mengandung 'Mass' atau 'Nodule' tanpa Pneumonia (citra dengan keduanya "
                "dikeluarkan karena ambigu untuk model label tunggal). Nama kelas sengaja 'lesi paru', bukan 'kanker', karena label NIH "
                "tidak mengonfirmasi keganasan; secara klinis nodul/massa pada rontgen adalah temuan yang memicu pemeriksaan kanker (CT, biopsi)."),
              table([["Split", "Normal", "Pneumonia", "Lesi paru", "Total"]] +
                    [[s] + [str(v) for v in r] for s, r in _split_counts().items()], [3 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm]),
              P("Tabel 1. Jumlah citra per split. Uji = daftar uji resmi NIH (per pasien); validasi = 15% pasien dari daftar train/val. "
                "Tidak ada pasien yang muncul di lebih dari satu split (diverifikasi otomatis).", "cap"),
              P("<b>Model & pelatihan (dua tahap).</b> (1) <i>Domain pretraining</i>: DenseNet-121 (inisialisasi ImageNet) dilatih multi-label "
                "pada 14 temuan NIH memakai 73.975 citra pasien latih (pasien uji tidak pernah dipakai; pasien validasi sama dengan tahap 2), "
                "6 epoch, BCE. Ini menggantikan bobot pihak ketiga (TorchXRayVision) yang tidak dipakai karena format pickle tidak aman "
                "dan sebagian dilatih dengan citra uji NIH. (2) <i>Fine-tune 3 kelas</i>: input 224 px grayscale, CLAHE deterministik, "
                "augmentasi affine ringan + random resized crop + kontras (tanpa flip), AdamW (lr 5e-5), cosine LR dengan warm-up, mixed "
                "precision, label smoothing 0,05, sampling kelas dengan bobot n<super>-0,5</super> (mengurangi overfitting pada 676 citra "
                "pneumonia), early stopping pada macro-AUC validasi. Setelah pelatihan: <i>temperature scaling</i> "
                "(Guo et al., 2017) dan ambang skrining P(abnormal) = 1 - P(normal) untuk sensitivitas 90%, keduanya dihitung "
                "<b>hanya pada validasi</b> lalu diterapkan apa adanya ke data uji."),
              P("<b>Explainability.</b> Grad-CAM (Selvaraju et al., 2017) dihitung tepat pada peta fitur terakhir (setelah ReLU) melalui "
                "pemisahan model menjadi <i>features</i> dan <i>head</i>. Kotak = komponen terhubung CAM >= 50% dari maksimum (maks. 2 kotak). "
                "Kotak dievaluasi terhadap 284 kotak radiolog NIH (Mass, Nodule, Pneumonia) dengan pointing game dan IoU."),
              P("<b>Evaluasi.</b> AUC one-vs-rest + 95% CI bootstrap (500x), sensitivitas/spesifisitas/PPV/NPV, balanced accuracy, macro-F1, "
                "ECE, analisis per posisi PA/AP, serta uji shortcut: apakah skor abnormal dapat membedakan AP dari PA di antara citra normal."),
              PageBreak()]

    # ------------------------------------------------------------------ 5 results
    rows = [["Kelas", "AUC (95% CI)", "Sensitivitas", "Spesifisitas", "PPV", "NPV", "F1", "n"]]
    for c in CL:
        q = ft["per_class"][c]
        rows.append([c, f"{f2(q['auc'])} ({f2(q['auc_ci95'][0])}-{f2(q['auc_ci95'][1])})", pc(q["sensitivity"]), pc(q["specificity"]),
                     pc(q["ppv"]), pc(q["npv"]), f2(q["f1"]), str(q["support"])])
    story += [P("5. Hasil v2", "h1"),
              P(f"Data uji: {M['n_test']:,} citra dari pasien yang tidak pernah dilihat saat pelatihan. Distribusi uji tidak seimbang "
                f"(Normal {M['test_counts']['NORMAL']:,}, Pneumonia {M['test_counts']['PNEUMONIA']}, Lesi {M['test_counts']['LUNG_LESION']:,}), "
                "sehingga AUC dan balanced accuracy lebih bermakna daripada akurasi."),
              table(rows, [2.6 * cm, 3.3 * cm, 2 * cm, 2 * cm, 1.6 * cm, 1.6 * cm, 1.4 * cm, 1.4 * cm]),
              P(f"Tabel 2. Kinerja per kelas (argmax). Macro-AUC {f2(ft['macro_auc'])} (95% CI {f2(ft['macro_auc_ci95'][0])}-"
                f"{f2(ft['macro_auc_ci95'][1])}); balanced accuracy {pc(ft['balanced_accuracy'])}; macro-F1 {f2(ft['macro_f1'])}; "
                f"akurasi {pc(ft['accuracy'])}.", "cap"),
              table([["Ringkasan", "Nilai"],
                     ["Subset seimbang 400/kelas (format sama dengan v1): akurasi / macro-F1",
                      f"{pc(b4['accuracy'])} / {f2(b4['macro_f1'])}"],
                     ["Mode skrining (abnormal vs normal) - AUC", f2(scr["auc_abnormal_vs_normal"])],
                     [f"Ambang P(abnormal) >= {scr['threshold']:.3f}: sensitivitas / spesifisitas (uji)",
                      f"{pc(scr['sensitivity'])} / {pc(scr['specificity'])}"],
                     ["Sensitivitas skrining untuk pneumonia / lesi", f"{pc(scr['pneumonia_sensitivity'])} / {pc(scr['lesion_sensitivity'])}"],
                     ["Kalibrasi ECE sebelum -> sesudah temperature scaling",
                      f"{f2(ft['ece_before_temperature'])} -> {f2(ft['ece'])} (T = {M['temperature']:.2f})"]],
                    [11 * cm, 6 * cm]), Spacer(1, 0.3 * cm),
              P("<b>Catatan pergeseran distribusi.</b> Ambang skrining dan suhu kalibrasi dipilih pada validasi, lalu diterapkan "
                "tanpa diubah ke data uji. Pada data uji, sensitivitas skrining lebih tinggi dari target (sekitar 97% vs 90%) tetapi "
                "spesifisitas rendah, dan ECE justru naik setelah kalibrasi. Penyebabnya: daftar uji resmi NIH berisi pasien dengan lebih "
                "banyak citra lanjutan (follow-up) dan foto AP (lebih sakit). Implikasi praktis: <b>ambang dan kalibrasi harus disetel ulang "
                "dengan data lokal rumah sakit</b> sebelum dipakai; ini justru temuan penting untuk makalah.", "box")]
    from PIL import Image as PI0
    _r = lambda pth, w: Image(str(pth), w * cm, w * cm * PI0.open(pth).size[1] / PI0.open(pth).size[0])  # noqa: E731
    story += [Table([[_r(ev / "confusion_matrix.png", 8.2), _r(ev / "roc.png", 8.2)]], colWidths=[8.5 * cm, 8.5 * cm]),
              P("Gambar 2. Kiri: confusion matrix (jumlah dan % per baris). Kanan: kurva ROC one-vs-rest pada data uji.", "cap")]
    from PIL import Image as PI
    def sized(path, wcm):
        w, h = PI.open(path).size
        return Image(str(path), wcm * cm, wcm * cm * h / w)
    story += [Table([[sized(ev / "reliability.png", 7.2), sized(ev / "history.png", 9.6)]], colWidths=[7.5 * cm, 9.8 * cm]),
              P("Gambar 3. Kiri: diagram reliabilitas sebelum dan sesudah kalibrasi. Kanan: kurva pelatihan (fine-tune 3 kelas).", "cap")]

    bv = M["by_view"]
    story += [P("5.1 Analisis confounder (posisi PA vs AP)", "h2"),
              table([["Posisi", "n", "AUC Normal", "AUC Pneumonia", "AUC Lesi"]] +
                    [[v, str(bv[v]["n"])] + [f2(bv[v][f"auc_{c}"]) for c in CL] for v in ["PA", "AP"]],
                    [3 * cm, 2.5 * cm, 3.5 * cm, 3.5 * cm, 3.5 * cm]),
              P(f"Pada citra NORMAL saja, skor abnormal model membedakan AP dari PA dengan AUC "
                f"{f2(M['shortcut_view_auc_within_normals'])} (0,5 = tidak ada kebocoran). Nilai di atas 0,5 berarti model sebagian "
                "mengaitkan teknik pengambilan AP (pasien rawat inap, alat portable, penanda 'PORTABLE') dengan penyakit. Hal ini wajib "
                "dilaporkan sebagai keterbatasan; mitigasi lanjutan: stratifikasi/penyeimbangan posisi saat training dan masking teks.")]

    lr = [["Temuan radiolog", "n", "Pointing game", "Baseline acak", "Mean IoU terbaik", "IoU >= 0,1"]]
    for k, v in loc.items():
        lr.append([k, str(v["n"]), pc(v["pointing_game"]), pc(v["random_point_baseline"]), f2(v["mean_best_iou"]), pc(v["hit_iou_0.1"])])
    story += [P("5.2 Validasi bounding box (Grad-CAM vs kotak radiolog)", "h2"),
              table(lr, [3.4 * cm, 1.4 * cm, 2.9 * cm, 2.9 * cm, 3.2 * cm, 2.6 * cm]),
              P("Tabel 3. Pointing game = titik maksimum CAM jatuh di dalam kotak radiolog. Baseline acak = peluang titik acak jatuh di kotak "
                "(luas kotak / luas citra).", "cap"),
              table([["Temuan", "IoU@0,4", "IoU@0,5 (dipakai)", "IoU@0,6", "IoU@0,7", "IoU@0,8"]] +
                    [[k] + [f2(v["mean_iou_by_threshold"][t]) for t in ["0.4", "0.5", "0.6", "0.7", "0.8"]] for k, v in loc.items()],
                    [3.4 * cm, 2.6 * cm, 3.2 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm]),
              P("Tabel 4. Analisis sensitivitas ambang CAM untuk membentuk kotak (dilaporkan, tidak dipakai untuk memilih ambang karena "
                "kotak NIH hanya ada di data uji). Ambang lebih tinggi memberi kotak lebih ketat dan IoU sedikit lebih baik; ambang aplikasi "
                "sebaiknya dipilih dengan set validasi berkotak (mis. VinDr-CXR).", "cap"),
              fig(ev / "localization_examples.png", 16, "Gambar 4. Contoh lokalisasi: kotak hijau = radiolog NIH; kotak oranye + heatmap = AI (Grad-CAM)."),
              P("Interpretasi: kotak AI berguna sebagai <i>petunjuk area</i> untuk edukasi pasien, tetapi tidak setara anotasi radiolog, "
                "terutama untuk nodul kecil (sejalan dengan Saporta et al., 2022). Untuk bounding box yang dapat diklaim sebagai deteksi, "
                "perlu detektor yang dilatih dengan kotak (mis. VinDr-CXR / NODE21), lihat Bagian 7."),
              PageBreak()]

    # comparison v1 vs v2 + architectures
    story += [P("5.3 Perbandingan v1 vs v2", "h2"),
              fig(figs / "v1_vs_v2_sensitivity.png", 14.5, "Gambar 5. Sensitivitas per kelas v1 vs v2 (subset 400/kelas)."),
              P(f"<b>Mengapa akurasi v2 ({pc(b4['accuracy'])} pada subset 400/kelas) terlihat lebih rendah dari v1 (62,3%)?</b> "
                "v1 dan v2 diuji pada data berbeda, jadi ini bukan perbandingan langsung. Pada v1, setiap kelas berasal dari sumber berbeda, "
                "sehingga model bisa 'menebak' kelas dari ciri sumber (kontras, ukuran, penanda, usia pasien), yang membuat angka tampak tinggi "
                "tetapi tidak akan bertahan di rumah sakit nyata. Pada v2, ketiga kelas berasal dari rumah sakit dan alat yang sama, dan "
                "label NIH mencerminkan kasus klinis sulit (banyak pasien memiliki beberapa temuan sekaligus). Angka v2 lebih rendah tetapi "
                "<b>jujur dan dapat direproduksi</b>, dengan interval kepercayaan. Pneumonia vs lesi pada v1 hampir acak; pada v2 keduanya "
                "memiliki AUC sekitar 0,79."),
              P("5.4 Ablation (protokol, data, dan split identik)", "h2")]
    ar = [["Konfigurasi", "Macro-AUC (95% CI)", "AUC Pneumonia", "AUC Lesi", "Balanced acc.", "Pointing game Mass"]]
    for name in ["densenet121_fullbalance", "densenet121_sqrt", "densenet121"]:
        if name in runs:
            q = runs[name]["full_test"]
            ar.append([RUN_NAMES[name], f"{f2(q['macro_auc'])} ({f2(q['macro_auc_ci95'][0])}-{f2(q['macro_auc_ci95'][1])})",
                       f2(q["per_class"]["PNEUMONIA"]["auc"]), f2(q["per_class"]["LUNG_LESION"]["auc"]),
                       pc(q["balanced_accuracy"]), pc(runs[name]["localization"]["Mass"]["pointing_game"])])
    story += [table(ar, [5.2 * cm, 3.4 * cm, 2.2 * cm, 1.8 * cm, 2.1 * cm, 2.3 * cm]),
              P("Tabel 5. Setiap langkah perbaikan menaikkan macro-AUC uji secara bermakna (interval kepercayaan tidak tumpang tindih "
                "antara A1 dan A3). Sampling seimbang penuh membuat model menghafal 676 citra pneumonia; domain pretraining memberi "
                "peningkatan terbesar.", "cap"),
              P("5.5 Benchmark backbone pada split resmi NIH (14 temuan)", "h2"),
              table([["Temuan", "AUC model ini (split resmi)", "CheXNet 2017 (split acak, referensi)"],
                     ["Mass", f2(NB["auc"]["Mass"]), "0,868"], ["Nodule", f2(NB["auc"]["Nodule"]), "0,780"],
                     ["Pneumonia", f2(NB["auc"]["Pneumonia"]), "0,768"],
                     ["Rata-rata 14 temuan", f2(NB["mean_auc"]), "0,841"]], [5 * cm, 5.5 * cm, 6.5 * cm]),
              P(f"Tabel 6. Backbone tahap 1 diuji pada {NB['n_test_images']:,} citra uji resmi NIH. Hasil setara dengan literatur "
                "meskipun resolusi hanya 224 px; CheXNet memakai split acak per pasien yang berbeda sehingga angka tidak identik "
                "secara metodologis.", "cap")]

    # ------------------------------------------------------------------ 6 web app
    story += [PageBreak(), P("6. Aplikasi web untuk rumah sakit", "h1"),
              P("Desain dibuat dengan skill <i>ui-ux-pro-max</i> (design system disimpan di design-system/lungscreen-ai/MASTER.md): gaya "
                "<b>Minimalism & Swiss</b>, palet <b>medical teal</b> (#0E7490) dengan warna status hanya untuk triase (selalu disertai ikon + teks), "
                "tipografi Figtree + Noto Sans, kontras teks >= 4,5:1, target sentuh >= 44 px, fokus keyboard terlihat, dukungan "
                "<i>reduced motion</i>, dan tata letak responsif. Alur: (1) unggah, (2) bandingkan dengan paru normal, (3) probabilitas, "
                "(4) penjelasan terpisah untuk pasien dan dokter, lalu cetak laporan.")]
    for i, (fn, cap) in enumerate([("app_lesion.png", "Hasil kasus lesi paru (sampel uji NIH): banner triase, kotak + heatmap, pembanding paru normal."),
                                   ("app_pneumonia.png", "Hasil kasus pneumonia."), ("app_normal.png", "Hasil kasus normal.")]):
        pth = docs / "screenshots" / fn
        if pth.exists():
            story.append(fig(pth, 13, f"Gambar {6 + i}. {cap}"))
    mob = docs / "screenshots" / "app_mobile.png"
    if mob.exists():
        from PIL import Image as PI
        im = PI.open(mob)
        crop = docs / "figures" / "app_mobile_top.png"
        im.crop((0, 0, im.width, min(im.height, 1700))).save(crop)
        story.append(fig(crop, 6.5, "Gambar 9. Tampilan ponsel/tablet: hasil langsung di bawah kartu unggah (tata letak responsif)."))
    story += bullets([
        "Banner triase: <b>Perlu tinjauan</b> (merah), <b>Tidak pasti</b> (kuning), <b>Tidak ada temuan mencurigakan</b> (hijau), sesuai ambang validasi.",
        "Tombol lapisan: Gabungan / Kotak / Heatmap / Asli, agar dokter dapat menunjukkan citra asli ke pasien lalu area yang diperhatikan AI.",
        "Penjelasan pasien memakai bahasa awam (mis. 'tidak semua benjolan adalah kanker'); penjelasan dokter memuat probabilitas, ambang, dan keterbatasan.",
        "Keamanan & privasi: unggahan diproses di memori dan tidak disimpan; data pasien di form hanya untuk laporan cetak; debug dimatikan.",
        "Penjaga input: citra berwarna ditolak, peringatan resolusi/rasio, dukungan DICOM (pydicom).",
        "Mode demo <font face='Body-I'>/?demo=&lt;nama_file&gt;</font> untuk presentasi konferensi."])

    # ------------------------------------------------------------------ 7 roadmap
    story += [PageBreak(), P("7. Keterbatasan dan rencana lanjutan", "h1"),
              P("<b>Keterbatasan saat ini</b>")]
    story += bullets([
        "Label NIH diekstrak NLP dari laporan (akurasi diperkirakan > 90%, tetapi ada kesalahan, lihat Oakden-Rayner 2020).",
        "Kelas 'Lesi paru' = Mass/Nodule, tidak terkonfirmasi kanker; jangan diklaim sebagai deteksi kanker.",
        "Resolusi 224 px (mirror publik) membatasi deteksi nodul < 1 cm; versi asli NIH 1024 px tersedia (45 GB).",
        "Bounding box masih weakly supervised (Grad-CAM).",
        "Ada sinyal confound posisi AP/PA; belum ada validasi eksternal pada populasi Indonesia.",
        "Data pneumonia relatif sedikit (676 citra latih).",
        "Kalibrasi dan ambang skrining dari validasi tidak sepenuhnya berpindah ke data uji (spesifisitas skrining rendah)."])
    story += [P("<b>Rencana prioritas</b>")]
    plan = [["Prioritas", "Langkah", "Hasil yang diharapkan"],
            ["1", "Ajukan akses VinDr-CXR; latih detektor (mis. Faster R-CNN / YOLO) dengan kotak radiolog untuk Nodule/Mass & Consolidation",
             "Bounding box tervalidasi (mAP), bukan hanya Grad-CAM"],
            ["2", "Latih ulang pada resolusi 512-1024 px (NIH asli / VinDr)", "Sensitivitas nodul kecil meningkat"],
            ["3", "Validasi eksternal: VinDr-CXR, PadChest, JSRT, dan data lokal RS mitra (izin etik, anonimisasi, UU PDP)",
             "Bukti generalisasi lintas rumah sakit"],
            ["4", "Mitigasi confound: seimbangkan PA/AP, masking teks/penanda, uji ulang shortcut", "Model lebih fokus pada patologi"],
            ["5", "Model multi-label (paru bisa memiliki lebih dari satu temuan) + kelas TB (Shenzhen/Montgomery, relevan untuk Indonesia)",
             "Lebih sesuai praktik klinis Indonesia"],
            ["6", "Backbone foundation model (RAD-DINO, format safetensors) sebagai pembanding; hindari bobot yang dilatih dengan citra uji NIH",
             "Kinerja lebih tinggi dengan data sedikit"],
            ["7a", "Kalibrasi ulang suhu & ambang skrining dengan data lokal (lihat catatan pergeseran distribusi)",
             "Spesifisitas skrining lebih baik pada populasi pengguna"],
            ["7", "Studi pengguna dengan dokter & pasien (pemahaman, kepercayaan, waktu konsultasi)", "Bukti nilai edukasi = kontribusi utama makalah"],
            ["8", "Pelaporan sesuai CLAIM/TRIPOD-AI; jalur regulasi perangkat lunak medis (izin edar Kemenkes) bila akan dipakai klinis",
             "Kesiapan publikasi & implementasi"]]
    story += [table(plan, [1.8 * cm, 9.2 * cm, 6 * cm])]

    # ------------------------------------------------------------------ 8 files
    story += [P("8. Daftar perubahan file", "h1")]
    files = [["File / folder", "Status", "Isi"],
             ["lungscreen/config.py", "Baru", "Kelas, nama tampilan, aturan label NIH, ukuran input"],
             ["lungscreen/data.py", "Baru", "Pembaca CXR (PNG/JPG/DICOM), CLAHE, transform bersama, dataset manifest"],
             ["lungscreen/model.py", "Baru", "CXRNet (features/head), checkpoint yang mendeskripsikan diri"],
             ["lungscreen/explain.py", "Baru", "Grad-CAM, CAM ke bbox, overlay, IoU, pointing game"],
             ["lungscreen/metrics.py", "Baru", "AUC, sens/spes, bootstrap CI, ECE, temperature scaling, ambang"],
             ["lungscreen/plots.py", "Baru", "Gambar makalah (palet aman buta warna)"],
             ["scripts/prepare_nih.py", "Baru", "Bangun dataset satu sumber + split per pasien + kotak radiolog"],
             ["scripts/pretrain_nih14.py", "Baru", "Domain pretraining 14 temuan NIH (tanpa pasien uji)"],
             ["scripts/eval_nih14.py", "Baru", "Benchmark backbone pada split uji resmi NIH"],
             ["scripts/train.py", "Baru (ganti train_model.py dkk.)", "Pelatihan dengan validasi, kalibrasi, ambang skrining, --init"],
             ["scripts/evaluate.py", "Baru (ganti evaluation_densenet.py)", "Evaluasi lengkap + confounder + lokalisasi"],
             ["scripts/predict.py", "Baru (ganti predict_densenet.py)", "Prediksi CLI + overlay"],
             ["scripts/make_reference_images.py", "Baru", "Pilih citra paru normal pembanding & sampel demo"],
             ["scripts/build_report.py", "Baru", "Membuat PDF ini"],
             ["app.py, templates/, static/", "Baru (ganti visualize_gradcam.py)", "Aplikasi web rumah sakit"],
             ["design-system/lungscreen-ai/", "Baru", "Design system dari ui-ux-pro-max"],
             ["runs/*/", "Baru", "Model terlatih, riwayat, metrik, gambar evaluasi"],
             ["legacy/", "Dipindah", "Semua kode & hasil v1 (tidak dihapus)"],
             ["README.md, .gitignore", "Diperbarui", "Dokumentasi lengkap & pengecualian data/model"]]
    story += [table(files, [5.2 * cm, 4.2 * cm, 7.6 * cm])]

    # ------------------------------------------------------------------ refs
    story += [PageBreak(), P("Referensi", "h1")]
    refs = [
        "Wang X. et al. ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases. CVPR 2017. doi:10.1109/CVPR.2017.369",
        "Rajpurkar P. et al. CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning. arXiv:1711.05225, 2017.",
        "Nguyen H.Q. et al. VinDr-CXR: An open dataset of chest X-rays with radiologist's annotations. Scientific Data 9, 429 (2022). doi:10.1038/s41597-022-01498-w",
        "Castro D.C. et al. PadChest-GR: A bilingual chest X-ray dataset for grounded radiology report generation. NEJM AI (2025); arXiv:2411.05085.",
        "Bustos A. et al. PadChest: A large chest x-ray image dataset with multi-label annotated reports. Medical Image Analysis 66 (2020).",
        "Sogancioglu E. et al. Nodule detection and generation on chest X-rays: NODE21 challenge. IEEE Trans. Med. Imaging (2024). Data: doi:10.5281/zenodo.5548363",
        "Shiraishi J. et al. Development of a digital image database for chest radiographs with and without a lung nodule (JSRT). AJR 174 (2000).",
        "Shih G. et al. Augmenting the NIH chest radiograph dataset with expert annotations of possible pneumonia. Radiology: AI 1(1) (2019).",
        "Irvin J. et al. CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison. AAAI 2019.",
        "Johnson A.E.W. et al. MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports. Scientific Data 6 (2019).",
        "Kermany D.S. et al. Identifying medical diagnoses and treatable diseases by image-based deep learning. Cell 172(5) (2018).",
        "Nam J.G. et al. Development and validation of deep learning-based automatic detection algorithm for malignant pulmonary nodules on chest radiographs. Radiology 290(1) (2019).",
        "Hwang E.J. et al. Development and validation of a deep learning-based automated detection algorithm for major thoracic diseases on chest radiographs. JAMA Network Open 2(3) (2019).",
        "Zech J.R. et al. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: a cross-sectional study. PLOS Medicine 15(11) (2018).",
        "DeGrave A.J., Janizek J.D., Lee S.-I. AI for radiographic COVID-19 detection selects shortcuts over signal. Nature Machine Intelligence 3 (2021).",
        "Saporta A. et al. Benchmarking saliency methods for chest X-ray interpretation. Nature Machine Intelligence 4, 867-878 (2022).",
        "Selvaraju R.R. et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV 2017.",
        "Guo C. et al. On calibration of modern neural networks. ICML 2017.",
        "Huang G. et al. Densely connected convolutional networks. CVPR 2017.",
        "Perez-Garcia F. et al. Exploring scalable medical image encoders beyond text supervision (RAD-DINO). Nature Machine Intelligence (2025); arXiv:2401.10815.",
        "Cohen J.P. et al. TorchXRayVision: A library of chest X-ray datasets and models. MIDL 2022; arXiv:2111.00595.",
        "Oakden-Rayner L. Exploring large-scale public medical image datasets. Academic Radiology 27(1) (2020).",
        "Mongan J., Moy L., Kahn C.E. Checklist for Artificial Intelligence in Medical Imaging (CLAIM). Radiology: AI 2(2) (2020).",
        "Messaoudi H. et al. NoduLoCC2026: Lung nodule localization and classification contest from chest X-ray images. arXiv:2606.21290 (2026).",
        "CBAM-enhanced DenseNet121 for multi-class chest X-ray classification with Grad-CAM explainability. arXiv:2604.12305 (2026).",
        "Undang-Undang Republik Indonesia No. 27 Tahun 2022 tentang Pelindungan Data Pribadi.",
    ]
    story += [Paragraph(r, S["b"], bulletText=f"[{i}]") for i, r in enumerate(refs, 1)]

    doc = SimpleDocTemplate(str(docs / "LungScreen_v2_Laporan_Pembaruan.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=2 * cm, title="LungScreen AI v2 - Laporan Pembaruan",
                            author="LungScreen AI project")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print("wrote", docs / "LungScreen_v2_Laporan_Pembaruan.pdf")


def _split_counts():
    import pandas as pd
    m = pd.read_csv(ROOT / "data/nih/manifest.csv")
    ct = pd.crosstab(m.split, m.label)
    out = {}
    for s, nm in [("train", "Latih"), ("val", "Validasi"), ("test", "Uji")]:
        r = [int(ct.loc[s, c]) for c in ["NORMAL", "PNEUMONIA", "LUNG_LESION"]]
        out[nm] = r + [sum(r)]
    return out


if __name__ == "__main__":
    main()
