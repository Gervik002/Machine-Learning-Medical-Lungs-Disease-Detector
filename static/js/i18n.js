/* LungScreen AI - interface translations (Bahasa Indonesia, English, 日本語).
 *
 * Static text in templates/index.html is marked with:
 *   data-i18n="key"            -> textContent
 *   data-i18n-html="key"       -> innerHTML (trusted strings from this file only)
 *   data-i18n-attr="attr:key;attr2:key2"
 * Values may be functions for interpolated text: t("flag_sub", "12%", "7%").
 * Language priority: ?lang= URL parameter > saved choice > Indonesian (default).
 */
(() => {
  const DICT = {
    id: {
      _locale: "id-ID",
      _name: "Bahasa Indonesia",
      title: "LungScreen AI - Asisten Skrining Rontgen Dada",
      skip: "Lewati ke konten utama",
      lang_label: "Bahasa",
      brand_sub: "Asisten skrining rontgen dada",
      badge_cds: "Alat bantu keputusan klinis, bukan diagnosis",
      h1: "Skrining rontgen dada berbasis AI",
      lead: "Unggah rontgen dada (PA/AP). Sistem memperkirakan kemungkinan <strong>Normal</strong>, <strong>Pneumonia</strong>, atau " +
        "<strong>Lesi paru (nodul/massa)</strong>, menandai area yang diperhatikan AI, dan menampilkannya berdampingan dengan contoh paru normal " +
        "untuk membantu dokter menjelaskan hasil kepada pasien.",
      h_upload: "Unggah rontgen",
      drop_title: "Tarik & lepas gambar di sini",
      drop_sub: "atau klik untuk memilih file. PNG, JPG, TIFF, DICOM, maks 25 MB",
      patient_legend: "Data pasien",
      patient_note: "(opsional, hanya untuk laporan cetak; tidak disimpan)",
      pname_label: "Nama / No. Rekam Medis",
      pname_ph: "mis. RM-000123",
      pdate_label: "Tanggal pemeriksaan",
      btn_analyze: "Analisis gambar",
      btn_analyzing: "Menganalisis…",
      btn_reset: "Gambar baru",
      h_model: "Tentang model",
      model_loading: "Memuat…",
      model_note: "Performa diukur pada data uji NIH ChestX-ray14 yang terpisah per pasien. Belum divalidasi pada data rumah sakit lokal.",
      h_result: "Hasil analisis",
      empty_title: "Belum ada gambar yang dianalisis",
      empty_sub: "Hasil, peta perhatian AI, dan perbandingan dengan paru normal akan muncul di sini.",
      print_title: "LungScreen AI - Laporan skrining rontgen dada",
      h_compare: "Perbandingan dengan paru normal",
      layers_label: "Lapisan tampilan",
      layer_overlay: "Gabungan",
      layer_boxes: "Kotak",
      layer_heatmap: "Heatmap",
      layer_original: "Asli",
      alt_patient: "Rontgen pasien dengan penanda area perhatian AI",
      alt_ref: "Contoh rontgen dada normal sebagai pembanding",
      cap_patient: "Rontgen pasien",
      cap_ref: "Contoh paru normal",
      ref_note: "Referensi, bukan pasien yang sama.",
      next_ref: "Ganti contoh",
      legend_label: "Keterangan warna",
      legend_pneu: "Kotak oranye: area mirip pneumonia",
      legend_les: "Kotak merah: area mirip nodul/massa",
      legend_heat: "Heatmap: makin merah = makin diperhatikan AI",
      h_prob: "Probabilitas model",
      prob_note: "Persentase adalah <em>probabilitas terkalibrasi</em> keluaran model (temperature scaling), bukan persentase luas paru yang terkena penyakit.",
      h_explain: "Penjelasan",
      explain_label: "Audiens penjelasan",
      tab_pat: "Untuk pasien",
      tab_doc: "Untuk dokter",
      btn_print: "Cetak laporan",
      footer: "<strong>Penting:</strong> LungScreen AI adalah prototipe penelitian untuk mendukung, bukan menggantikan, penilaian dokter/radiolog. " +
        "Keputusan klinis harus didasarkan pada pemeriksaan lengkap. Model dilatih dengan NIH ChestX-ray14 (Wang et al., CVPR 2017).",

      name_NORMAL: "Normal",
      name_PNEUMONIA: "Pneumonia",
      name_LUNG_LESION: "Lesi paru (nodul/massa)",
      short_LUNG_LESION: "Lesi",
      m_arch: "Arsitektur",
      m_input: "Resolusi input",
      m_macro_auc: "Macro-AUC (uji)",
      m_auc_pneu: "AUC Pneumonia",
      m_auc_les: "AUC Lesi paru",
      m_sens: "Sensitivitas skrining",
      m_spec: "Spesifisitas skrining",
      m_n_test: "Jumlah citra uji",
      m_status: "Status",
      m_unavailable: "Model tidak tersedia",
      analysis_failed: "Analisis gagal.",
      no_area: "Tidak ada area mencurigakan yang ditandai.",
      unc_title: "Hasil tidak pasti: perlu tinjauan radiolog",
      unc_sub: (a) => `Tidak ada kelas dengan probabilitas di atas 50%. Probabilitas abnormal ${a}.`,
      flag_title: (n) => `Perlu tinjauan: kemungkinan ${n}`,
      flag_sub: (a, t) => `Probabilitas abnormal ${a} melewati ambang skrining ${t}.`,
      ok_title: "Tidak ada temuan mencurigakan oleh AI",
      ok_sub: (a, t) => `Probabilitas abnormal ${a}, di bawah ambang skrining ${t}.`,
      highest: "TERTINGGI",
      pat_NORMAL: "<p>AI <strong>tidak menemukan pola</strong> yang biasanya terlihat pada radang paru (pneumonia) atau benjolan paru. " +
        "Paru-paru Anda tampak serupa dengan contoh paru normal di sebelah kanan: area paru terlihat gelap karena terisi udara.</p>",
      pat_PNEUMONIA: "<p>AI melihat pola yang <strong>mirip radang/infeksi paru (pneumonia)</strong> di area kotak oranye.</p>" +
        "<ul><li>Pada paru normal (gambar kanan) area ini tampak <strong>gelap</strong> karena berisi udara.</li>" +
        "<li>Pada pneumonia, area tersebut tampak <strong>lebih putih/berkabut</strong> karena kantong udara terisi cairan radang.</li></ul>",
      pat_LUNG_LESION: "<p>AI melihat <strong>bayangan bulat atau benjolan</strong> (nodul/massa) di area kotak merah.</p>" +
        "<ul><li>Pada paru normal (gambar kanan) tidak tampak bayangan putih bulat seperti ini.</li>" +
        "<li><strong>Tidak semua benjolan adalah kanker.</strong> Banyak yang jinak, misalnya bekas infeksi lama.</li>" +
        "<li>Temuan seperti ini biasanya perlu dipastikan dengan <strong>CT scan dada</strong>.</li></ul>",
      next_NORMAL: "Dokter tetap akan mencocokkan hasil ini dengan keluhan dan pemeriksaan Anda.",
      next_PNEUMONIA: "Dokter akan memastikan diagnosis melalui pemeriksaan fisik, gejala, dan bila perlu tes laboratorium.",
      next_LUNG_LESION: "Dokter akan menentukan apakah perlu CT scan atau rujukan ke spesialis paru.",
      pat_uncertain: "<p>Hasil AI kali ini <strong>tidak pasti</strong>, sehingga gambar akan ditinjau langsung oleh radiolog.</p>",
      next_label: "Langkah berikutnya:",
      doc_loc_item: (k, pg, r) => `${k}: pointing game ${pg} (acak ≈ ${r})`,
      doc_perf: (ps, pp, ls, lp) => `Sens/Spes uji per kelas (argmax): Pneumonia ${ps}/${pp}, Lesi ${ls}/${lp}.`,
      doc_items: (T, n, pn, l, thr, perf, loc) => [
        `Probabilitas terkalibrasi (T = ${T}): Normal ${n}, Pneumonia ${pn}, Lesi ${l}.`,
        `Ambang skrining P(abnormal) ≥ ${thr} ditetapkan pada data validasi untuk sensitivitas ≈ 90%. ${perf}`,
        `Kotak berasal dari Grad-CAM (<em>weakly supervised</em>): menunjukkan area yang memengaruhi keputusan model, <strong>bukan kontur lesi tervalidasi</strong>. Kesesuaian dengan kotak radiolog NIH: ${loc}.`,
        `Kelas "Lesi paru" = label Mass/Nodule NIH (NLP dari laporan), bukan konfirmasi histopatologi keganasan.`,
        `Resolusi input 224 px membatasi deteksi nodul kecil (&lt; 1 cm). Belum divalidasi eksternal pada populasi Indonesia.`,
      ],
      print_patient: "Pasien",
      print_date: "Tanggal",
      err_no_file: "Tidak ada file yang diunggah.",
      err_bad_format: "Format tidak didukung. Gunakan PNG, JPG, TIFF, atau DICOM (.dcm).",
      err_unreadable: "File tidak dapat dibaca sebagai gambar.",
      err_color_image: "Gambar tampak berwarna, kemungkinan bukan foto rontgen dada. Unggah citra rontgen dada (PA/AP) asli.",
      err_too_large: "Ukuran file terlalu besar (maks 25 MB).",
      warn_aspect_ratio: "Rasio aspek gambar tidak lazim untuk rontgen dada; pastikan gambar tidak terpotong.",
      warn_low_resolution: "Resolusi gambar rendah (<224 px); hasil dapat kurang andal.",
    },

    en: {
      _locale: "en-US",
      _name: "English",
      title: "LungScreen AI - Chest X-ray Screening Assistant",
      skip: "Skip to main content",
      lang_label: "Language",
      brand_sub: "Chest X-ray screening assistant",
      badge_cds: "Clinical decision support, not a diagnosis",
      h1: "AI-assisted chest X-ray screening",
      lead: "Upload a chest X-ray (PA/AP). The system estimates the likelihood of <strong>Normal</strong>, <strong>Pneumonia</strong>, or " +
        "<strong>Lung lesion (nodule/mass)</strong>, highlights the areas the AI focused on, and shows them side by side with a normal lung " +
        "example to help doctors explain the results to patients.",
      h_upload: "Upload X-ray",
      drop_title: "Drag & drop an image here",
      drop_sub: "or click to choose a file. PNG, JPG, TIFF, DICOM, max 25 MB",
      patient_legend: "Patient details",
      patient_note: "(optional, used only for the printed report; not stored)",
      pname_label: "Name / Medical record no.",
      pname_ph: "e.g. MRN-000123",
      pdate_label: "Examination date",
      btn_analyze: "Analyze image",
      btn_analyzing: "Analyzing…",
      btn_reset: "New image",
      h_model: "About the model",
      model_loading: "Loading…",
      model_note: "Performance was measured on the patient-level held-out NIH ChestX-ray14 test set. Not yet validated on local hospital data.",
      h_result: "Analysis results",
      empty_title: "No image analyzed yet",
      empty_sub: "Results, the AI attention map, and the comparison with a normal lung will appear here.",
      print_title: "LungScreen AI - Chest X-ray screening report",
      h_compare: "Comparison with a normal lung",
      layers_label: "Display layer",
      layer_overlay: "Combined",
      layer_boxes: "Boxes",
      layer_heatmap: "Heatmap",
      layer_original: "Original",
      alt_patient: "Patient X-ray with the areas the AI focused on marked",
      alt_ref: "Example of a normal chest X-ray for comparison",
      cap_patient: "Patient X-ray",
      cap_ref: "Normal lung example",
      ref_note: "Reference image, not the same patient.",
      next_ref: "Show another",
      legend_label: "Colour key",
      legend_pneu: "Orange box: pneumonia-like area",
      legend_les: "Red box: nodule/mass-like area",
      legend_heat: "Heatmap: redder = more attention from the AI",
      h_prob: "Model probabilities",
      prob_note: "Percentages are the model's <em>calibrated probabilities</em> (temperature scaling), not the percentage of lung area affected by disease.",
      h_explain: "Explanation",
      explain_label: "Explanation audience",
      tab_pat: "For the patient",
      tab_doc: "For the doctor",
      btn_print: "Print report",
      footer: "<strong>Important:</strong> LungScreen AI is a research prototype that supports, and does not replace, the judgement of doctors and radiologists. " +
        "Clinical decisions must be based on a complete examination. The model was trained on NIH ChestX-ray14 (Wang et al., CVPR 2017).",

      name_NORMAL: "Normal",
      name_PNEUMONIA: "Pneumonia",
      name_LUNG_LESION: "Lung lesion (nodule/mass)",
      short_LUNG_LESION: "Lesion",
      m_arch: "Architecture",
      m_input: "Input resolution",
      m_macro_auc: "Macro-AUC (test)",
      m_auc_pneu: "AUC Pneumonia",
      m_auc_les: "AUC Lung lesion",
      m_sens: "Screening sensitivity",
      m_spec: "Screening specificity",
      m_n_test: "Test images",
      m_status: "Status",
      m_unavailable: "Model unavailable",
      analysis_failed: "Analysis failed.",
      no_area: "No suspicious area was marked.",
      unc_title: "Uncertain result: radiologist review needed",
      unc_sub: (a) => `No class has a probability above 50%. Probability of abnormality ${a}.`,
      flag_title: (n) => `Review needed: possible ${n.toLowerCase()}`,
      flag_sub: (a, t) => `Probability of abnormality ${a} exceeds the screening threshold of ${t}.`,
      ok_title: "No suspicious findings detected by the AI",
      ok_sub: (a, t) => `Probability of abnormality ${a}, below the screening threshold of ${t}.`,
      highest: "HIGHEST",
      pat_NORMAL: "<p>The AI <strong>did not find the patterns</strong> usually seen in lung inflammation (pneumonia) or lung lumps. " +
        "Your lungs look similar to the normal lung example on the right: the lung areas look dark because they are filled with air.</p>",
      pat_PNEUMONIA: "<p>The AI sees a pattern that <strong>resembles lung inflammation/infection (pneumonia)</strong> in the orange box.</p>" +
        "<ul><li>In a normal lung (right image) this area looks <strong>dark</strong> because it contains air.</li>" +
        "<li>In pneumonia, the area looks <strong>whiter or hazier</strong> because the air sacs are filled with inflammatory fluid.</li></ul>",
      pat_LUNG_LESION: "<p>The AI sees a <strong>round shadow or lump</strong> (nodule/mass) in the red box.</p>" +
        "<ul><li>A normal lung (right image) shows no round white shadow like this.</li>" +
        "<li><strong>Not every lump is cancer.</strong> Many are benign, for example scars from an old infection.</li>" +
        "<li>Findings like this usually need to be confirmed with a <strong>chest CT scan</strong>.</li></ul>",
      next_NORMAL: "Your doctor will still compare this result with your symptoms and examination.",
      next_PNEUMONIA: "Your doctor will confirm the diagnosis through a physical examination, your symptoms, and laboratory tests if needed.",
      next_LUNG_LESION: "Your doctor will decide whether a CT scan or referral to a lung specialist is needed.",
      pat_uncertain: "<p>This time the AI result is <strong>uncertain</strong>, so a radiologist will review the image directly.</p>",
      next_label: "Next step:",
      doc_loc_item: (k, pg, r) => `${k}: pointing game ${pg} (random ≈ ${r})`,
      doc_perf: (ps, pp, ls, lp) => `Per-class test sens/spec (argmax): Pneumonia ${ps}/${pp}, Lesion ${ls}/${lp}.`,
      doc_items: (T, n, pn, l, thr, perf, loc) => [
        `Calibrated probabilities (T = ${T}): Normal ${n}, Pneumonia ${pn}, Lesion ${l}.`,
        `Screening threshold P(abnormal) ≥ ${thr} was set on validation data for ≈ 90% sensitivity. ${perf}`,
        `Boxes come from Grad-CAM (<em>weakly supervised</em>): they show the areas that influenced the model's decision, <strong>not validated lesion contours</strong>. Agreement with NIH radiologist boxes: ${loc}.`,
        `The "Lung lesion" class = NIH Mass/Nodule labels (NLP-mined from reports), not histopathological confirmation of malignancy.`,
        `The 224 px input resolution limits detection of small nodules (&lt; 1 cm). Not yet externally validated on the Indonesian population.`,
      ],
      print_patient: "Patient",
      print_date: "Date",
      err_no_file: "No file was uploaded.",
      err_bad_format: "Unsupported format. Use PNG, JPG, TIFF, or DICOM (.dcm).",
      err_unreadable: "The file could not be read as an image.",
      err_color_image: "The image appears to be in colour and is probably not a chest X-ray. Please upload an original chest X-ray (PA/AP).",
      err_too_large: "The file is too large (max 25 MB).",
      warn_aspect_ratio: "Unusual aspect ratio for a chest X-ray; make sure the image is not cropped.",
      warn_low_resolution: "Low image resolution (<224 px); results may be less reliable.",
    },

    ja: {
      _locale: "ja-JP",
      _name: "日本語",
      title: "LungScreen AI - 胸部X線スクリーニング支援",
      skip: "メインコンテンツへスキップ",
      lang_label: "言語",
      brand_sub: "胸部X線スクリーニング支援ツール",
      badge_cds: "臨床判断の支援ツールであり、診断ではありません",
      h1: "AIによる胸部X線スクリーニング",
      lead: "胸部X線画像（PA/AP）をアップロードしてください。システムは<strong>正常</strong>、<strong>肺炎</strong>、" +
        "<strong>肺病変（結節/腫瘤）</strong>の可能性を推定し、AIが注目した領域を示します。正常な肺の例と並べて表示することで、" +
        "医師が患者さんに結果を説明しやすくなります。",
      h_upload: "X線画像をアップロード",
      drop_title: "ここに画像をドラッグ＆ドロップ",
      drop_sub: "またはクリックしてファイルを選択。PNG、JPG、TIFF、DICOM、最大25 MB",
      patient_legend: "患者情報",
      patient_note: "（任意。印刷用レポートにのみ使用し、保存されません）",
      pname_label: "氏名 / カルテ番号",
      pname_ph: "例：MRN-000123",
      pdate_label: "検査日",
      btn_analyze: "画像を解析",
      btn_analyzing: "解析中…",
      btn_reset: "新しい画像",
      h_model: "モデルについて",
      model_loading: "読み込み中…",
      model_note: "性能は患者単位で分割したNIH ChestX-ray14のテストデータで測定しています。地域の病院データではまだ検証されていません。",
      h_result: "解析結果",
      empty_title: "まだ解析された画像はありません",
      empty_sub: "結果、AIの注目マップ、正常な肺との比較がここに表示されます。",
      print_title: "LungScreen AI - 胸部X線スクリーニングレポート",
      h_compare: "正常な肺との比較",
      layers_label: "表示レイヤー",
      layer_overlay: "合成",
      layer_boxes: "枠",
      layer_heatmap: "ヒートマップ",
      layer_original: "元画像",
      alt_patient: "AIが注目した領域を示した患者のX線画像",
      alt_ref: "比較用の正常な胸部X線画像の例",
      cap_patient: "患者のX線画像",
      cap_ref: "正常な肺の例",
      ref_note: "参考画像であり、同じ患者ではありません。",
      next_ref: "別の例を表示",
      legend_label: "色の説明",
      legend_pneu: "オレンジの枠：肺炎に似た領域",
      legend_les: "赤の枠：結節/腫瘤に似た領域",
      legend_heat: "ヒートマップ：赤いほどAIが強く注目した領域",
      h_prob: "モデルの確率",
      prob_note: "パーセンテージはモデル出力の<em>較正済み確率</em>（temperature scaling）であり、病気に侵された肺の面積の割合ではありません。",
      h_explain: "説明",
      explain_label: "説明の対象",
      tab_pat: "患者さん向け",
      tab_doc: "医師向け",
      btn_print: "レポートを印刷",
      footer: "<strong>重要：</strong>LungScreen AIは医師・放射線科医の判断を支援する研究用プロトタイプであり、その判断に代わるものではありません。" +
        "臨床的な判断は総合的な診察に基づいて行ってください。モデルはNIH ChestX-ray14（Wang et al., CVPR 2017）で学習されています。",

      name_NORMAL: "正常",
      name_PNEUMONIA: "肺炎",
      name_LUNG_LESION: "肺病変（結節/腫瘤）",
      short_LUNG_LESION: "Lesion",
      m_arch: "アーキテクチャ",
      m_input: "入力解像度",
      m_macro_auc: "Macro-AUC（テスト）",
      m_auc_pneu: "AUC 肺炎",
      m_auc_les: "AUC 肺病変",
      m_sens: "スクリーニング感度",
      m_spec: "スクリーニング特異度",
      m_n_test: "テスト画像数",
      m_status: "状態",
      m_unavailable: "モデルを利用できません",
      analysis_failed: "解析に失敗しました。",
      no_area: "疑わしい領域は表示されていません。",
      unc_title: "結果が不確実：放射線科医による確認が必要です",
      unc_sub: (a) => `確率が50%を超えるクラスがありません。異常の確率は${a}です。`,
      flag_title: (n) => `要確認：${n}の可能性`,
      flag_sub: (a, t) => `異常の確率${a}がスクリーニング閾値${t}を超えています。`,
      ok_title: "AIは疑わしい所見を検出しませんでした",
      ok_sub: (a, t) => `異常の確率は${a}で、スクリーニング閾値${t}未満です。`,
      highest: "最高",
      pat_NORMAL: "<p>AIは、肺炎や肺のしこりで通常みられるパターンを<strong>検出しませんでした</strong>。" +
        "あなたの肺は右側の正常な肺の例と似ています。肺の部分は空気で満たされているため黒っぽく見えます。</p>",
      pat_PNEUMONIA: "<p>AIはオレンジの枠の領域に、<strong>肺の炎症・感染（肺炎）に似たパターン</strong>を認めました。</p>" +
        "<ul><li>正常な肺（右の画像）では、この領域は空気を含むため<strong>黒っぽく</strong>見えます。</li>" +
        "<li>肺炎では、肺胞が炎症による液体で満たされるため、その領域が<strong>白っぽく、もやがかかったように</strong>見えます。</li></ul>",
      pat_LUNG_LESION: "<p>AIは赤の枠の領域に、<strong>丸い影やしこり</strong>（結節/腫瘤）を認めました。</p>" +
        "<ul><li>正常な肺（右の画像）には、このような丸く白い影はみられません。</li>" +
        "<li><strong>しこりがすべてがんというわけではありません。</strong>古い感染の跡など、良性のものも多くあります。</li>" +
        "<li>このような所見は、通常<strong>胸部CT検査</strong>で確認する必要があります。</li></ul>",
      next_NORMAL: "医師が症状や診察結果と照らし合わせて、この結果を確認します。",
      next_PNEUMONIA: "医師が身体診察や症状、必要に応じて検査結果をもとに診断を確定します。",
      next_LUNG_LESION: "CT検査や呼吸器専門医への紹介が必要かどうかを医師が判断します。",
      pat_uncertain: "<p>今回のAIの結果は<strong>不確実</strong>なため、放射線科医が画像を直接確認します。</p>",
      next_label: "次のステップ：",
      doc_loc_item: (k, pg, r) => `${k}：pointing game ${pg}（ランダム ≈ ${r}）`,
      doc_perf: (ps, pp, ls, lp) => `クラス別テスト感度/特異度（argmax）：肺炎 ${ps}/${pp}、病変 ${ls}/${lp}。`,
      doc_items: (T, n, pn, l, thr, perf, loc) => [
        `較正済み確率（T = ${T}）：正常 ${n}、肺炎 ${pn}、病変 ${l}。`,
        `スクリーニング閾値 P(異常) ≥ ${thr} は、感度 ≈ 90% となるよう検証データで設定しました。${perf}`,
        `枠はGrad-CAM（<em>弱教師あり</em>）によるもので、モデルの判断に影響した領域を示しますが、<strong>検証済みの病変輪郭ではありません</strong>。NIH放射線科医の枠との一致度：${loc}。`,
        `「肺病変」クラスはNIHのMass/Noduleラベル（読影レポートからNLPで抽出）であり、病理組織学的な悪性の確定ではありません。`,
        `入力解像度224 pxのため、小結節（1 cm未満）の検出には限界があります。インドネシアの患者集団での外部検証はまだ行われていません。`,
      ],
      print_patient: "患者",
      print_date: "検査日",
      err_no_file: "ファイルがアップロードされていません。",
      err_bad_format: "対応していない形式です。PNG、JPG、TIFF、DICOM（.dcm）を使用してください。",
      err_unreadable: "ファイルを画像として読み込めません。",
      err_color_image: "カラー画像のため、胸部X線画像ではない可能性があります。元の胸部X線画像（PA/AP）をアップロードしてください。",
      err_too_large: "ファイルサイズが大きすぎます（最大25 MB）。",
      warn_aspect_ratio: "胸部X線としては一般的でない縦横比です。画像が切り取られていないか確認してください。",
      warn_low_resolution: "画像の解像度が低い（224 px未満）ため、結果の信頼性が低下する可能性があります。",
    },
  };

  const KEY = "lungscreen.lang";
  const listeners = [];
  let lang = "id";

  function pick() {
    const q = new URLSearchParams(location.search).get("lang");
    if (q && DICT[q]) return q;
    try { const s = localStorage.getItem(KEY); if (s && DICT[s]) return s; } catch (_) { /* storage blocked */ }
    return "id";
  }

  function t(key, ...args) {
    const v = DICT[lang][key] ?? DICT.id[key];
    if (v === undefined) return key;
    return typeof v === "function" ? v(...args) : v;
  }
  const has = (key) => key in DICT[lang] || key in DICT.id;

  function apply() {
    document.documentElement.lang = lang;
    document.title = t("title");
    document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
    document.querySelectorAll("[data-i18n-html]").forEach((el) => { el.innerHTML = t(el.dataset.i18nHtml); });
    document.querySelectorAll("[data-i18n-attr]").forEach((el) => {
      el.dataset.i18nAttr.split(";").forEach((pair) => {
        const [attr, key] = pair.split(":");
        if (attr && key) el.setAttribute(attr.trim(), t(key.trim()));
      });
    });
    document.querySelectorAll("[data-lang]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === lang)));
  }

  function set(next) {
    if (!DICT[next] || next === lang) return;
    lang = next;
    try { localStorage.setItem(KEY, lang); } catch (_) { /* storage blocked */ }
    apply();
    listeners.forEach((fn) => fn(lang));
  }

  lang = pick();
  window.I18N = {
    t, has, set, apply,
    get lang() { return lang; },
    get locale() { return DICT[lang]._locale; },
    onChange: (fn) => listeners.push(fn),
  };
  // Loaded at the end of <body>, so the DOM is ready: translate before first paint.
  apply();
  document.querySelectorAll("[data-lang]").forEach((b) => b.addEventListener("click", () => set(b.dataset.lang)));
})();
