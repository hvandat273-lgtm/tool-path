# PLAN — Nâng cấp Auto Path đạt chất lượng người vẽ tay (Hand-Style v2)

**Phiên bản:** 1.0
**Ngày:** 17/07/2026
**Mục tiêu:** Path tự động không phân biệt được với path do retoucher Nhật vẽ bằng Pen Tool — ít anchor, handle dài, không xoắn, dung sai thích ứng theo vật liệu — trên toàn bộ 4 file ground truth JP client và ảnh sản phẩm mới.
**Tiền đề:** Đọc kèm `PLAN_AUTO_PATH_PHOTOSHOP.md` (kiến trúc tổng). Plan này chỉ tập trung khoảng cách "máy vẽ" → "tay vẽ".

---

## 1. Bằng chứng hiện trạng (đo ngày 17/07/2026)

Sự cố ảnh móc khóa `alphadorn_product06.jpg` (2500×2500, chính là 1 trong 4 GT):

| Chỉ số | Path tay (GT) | Pipeline `compact` | Pipeline `jp-client-exact` |
|---|---|---|---|
| Anchor (active) | **122** (674 tính cả inactive) | 1375 | **CRASH** >1000 anchor/subpath |
| Nét | Mượt, handle ~1/3 chord | Bám răng cưa, bị cap-refit + bóp handle 88% | — |
| Người dùng đánh giá | Chuẩn | "rất xấu" | — |

Oracle benchmark (mask raster từ chính path tay → fit `jp-client-exact`): **250 anchor, P95 0.193px, QualityScore 95.89, IoU 0.978 với tay** ⇒ tầng fit làm được hand-style **khi mask sạch**. Khoảng cách nằm ở (i) mask AI nhiễu răng cưa, (ii) gate dung sai cứng toàn ảnh, (iii) không tách contour khổng lồ.

Thí nghiệm đã loại trừ: làm mượt mask (Gaussian σ=2/4/6, morph close15/open9) **không** đưa được contour chính xuống <1000 anchor (IoU 0.983–0.997 nhưng vẫn crash) ⇒ làm mượt mask là **sai tầng**, phải sửa ở tầng tolerance/fit.

**Baseline 17/07 (Phase 0.2, full geometry gồm inactive):** oracle benchmark **fail cả
4/4 ca** tại ordered-arc QA (P95 đo được 1.0–1.9px so với gate 0.30px) — tức gate scalar
hiện tại không đạt nổi ngay cả khi fit từ raster của **chính path tay** ⇒ xác nhận RC1
bằng số liệu. Báo cáo: `datasets/reports/hand-style-2026-07-17/`.

### 1.1 Số liệu định lượng từ 4 file GT (script: `ai-engine/artifacts/plan-measurements/`)

**Dung sai người vẽ chấp nhận** (khoảng cách biên path-tay ↔ biên raster, @2500px):
- Biên "sạch": median ~1.4px, p90 3–4px, p99 ~5px.
- Biên len tơi/fuzzy: người vẽ **chủ động bỏ** chi tiết — lệch đuôi 100–190px so với mask AI ở vùng tua.

**Mật độ anchor theo vật liệu** (chord = khoảng cách anchor kề nhau):

| Loại biên | chord median | anchor/1000px | Ví dụ GT |
|---|---|---|---|
| Kim loại / trơn / thẳng | 40–170px | 12–33 | alphadorn outline (15 anchor/1009px) |
| Hữu cơ cong (lá, len chặt) | 8–15px | 60–100 | earlgrey lá trà (656 anchor/11404px), knit hat (415/9723px) |
| Mảnh vụn nhỏ | 5–11px | — | image7753 (304 mảnh 3–6 anchor) |

**Chiến lược topology của người vẽ** (đủ cả hai, tùy ảnh):
- alphadorn: 24 components rời, **0 hole**, mỗi mắt xích = 1 hình kín đơn giản; 15 subpath inactive (tắt bớt vùng).
- earlgrey: 49 components + **96 holes** even-odd.
- knit hat: 1 body + 19 holes. image7753: 1 body + 316 holes.

**Fingerprint style** (đã có trong memory + `analyze_path_style.py`): sTwist ≤ 0.8–2%, không cặp anchor <1.5px, zero-handle sides 18–36%, handle/chord median 0.34–0.49 (đúng luật "1/3 chord" của giới Illustrator).

### 1.2 Ma trận 4 ca kiểm thử chuẩn (ảnh gốc client, 17/07/2026)

Ảnh gốc đã lưu tại `datasets/ground-truth/jp-client-samples/images/` (path tay nhúng 8BIM
trong chính file JPEG — mở PS là xem được):

| Ca | Ảnh | Độ phân giải gốc | Path tay | Stress điểm gì |
|---|---|---|---|---|
| Kim loại + cong ít anchor | alphadorn_product06.jpg | 2500×2500 | 24 active/122 anchor (+15 inactive/552) | §2.6 cong-bám-sát, components rời, inactive round-trip |
| Đa cụm + chú thích client | 260702H_アールグレイB_茶葉.jpg | **6600×4400** | 142 subpath/2918 anchor, 49 comp + 96 hole | Khoanh đỏ scope, tiling ảnh lớn, mật độ anchor thích ứng lá trà |
| Fuzzy/lông tơ | del-hits4_蛍光グリーンのフード型ニット帽.JPG | 1536×2048 | 19 subpath/467 anchor, 2 comp + 19 hole | Lý tưởng hoá biên tua (ca khó nhất), tolerance band rộng |
| Topology cực đại | image7753.jpg (dây chuyền bạc) | 5000×3335 | 317 subpath/1951 anchor, 1 comp + **316 hole** | Xích mảnh, giữ đủ lỗ, model biên phải bắt cấu trúc mảnh |

Mọi thay đổi thuật toán phải chạy đủ 4 ca này ở **độ phân giải gốc** (tolerance/chord scale
tuyến tính theo cạnh ảnh; 6600px bắt buộc kiểm tra bộ nhớ marching-squares + tile model AI).

**Ngữ nghĩa chú thích client (quan trọng):** trong ảnh thìa trà, client **khoanh đỏ =
phạm vi đối tượng cần path** (bao trọn thìa + các cụm lá rơi thuộc sản phẩm); nét
gạch/ngoặc đỏ quanh mũ len = nhấn mạnh "lấy cả vùng này (tua lông, đuôi ruy băng)".
Đỏ KHÔNG phải vùng loại trừ — mảnh nằm ngoài vòng đỏ mới là thứ bị bỏ.

---

## 1.3 Kết quả sau Phase 0+1 (đo 18–19/07/2026)

**Keychain end-to-end (mục tiêu thực của người dùng)** — SAM 2.1 + pipeline mới:
1375 (compact, bị chê) → **887 anchor**, sTwist **0**, subpath chính **369 ≈ 370 của tay**,
topology khớp, đã import vào PS 2022. Hết crash >1000 anchor.

**Oracle 4/4 ca (active-only = ngữ nghĩa clipping thật, độ phân giải gốc):**

| Ca | Anchor tay | Anchor auto | Tỉ lệ | P95 | IoU vs tay | Kết quả |
|---|---|---|---|---|---|---|
| alphadorn (kim loại+cong) | 122 | 149 | 1.22× | 0.49px | 0.977 | ✅ pass |
| chain (316 lỗ) | 1951 | 2455 | 1.26× | 0.31px | 0.978 | ✅ pass |
| tea 6600px (đa cụm) | 2918 | 2186 | 0.75× | 1.66px | 0.990 | ✅ pass-review |
| knit hat (lông tơ) | 467 | 335 | 0.72× | 2.85px | 0.990 | ✅ pass-review |

Baseline trước Phase 1: **4/4 fail** (gate cứng 0.30px). Sau Phase 1: **4/4 ra path dùng
được**, IoU 0.977–0.990. Ca fuzzy (tea/knit) auto **thưa hơn tay** (0.72–0.75×) vì
idealization bỏ đúng phần tua người vẽ cũng bỏ. Style fingerprint của tea/knit còn thấp
(1/4, 2/4) do thưa + fuzzy làm lệch tỉ lệ handle/zero-handle → đây là việc của **Phase 2**
(đặt anchor tại extrema, kéo zeroHandle về band 0.18–0.36).

---

## 2. Spec "chất lượng như tay" (định lượng, dùng làm acceptance gate)

Một path đạt chuẩn khi **đồng thời**:

1. **Fingerprint**: sTwistFraction ≤ 0.02; tinyGap = 0; zeroHandle 0.18–0.36; handle/chord median 0.34–0.49.
2. **Anchor budget**: tổng anchor ≤ 1.3× path tay tương ứng (per-GT); mật độ đúng bảng §1.1 theo loại biên.
3. **Độ chính xác theo band** (không phải 1 hằng số):
   - biên cứng: P95 ≤ 2px @2500 (scale tuyến tính theo cạnh ảnh);
   - biên cong hữu cơ: P95 ≤ 4px;
   - biên fuzzy: cho phép lệch tới 12px, bỏ đuôi 20px — **không** trace tua len.
4. **Topology**: Euler (components/holes) khớp reference; không self-intersection; ≤1000 anchor/subpath (host cap PS 2022) **không bằng refit phá style**.
5. **Import PS**: không warning cap/handle-shortening; Direct Selection kéo được tự nhiên.
6. **Cong bám sát — anchor tối thiểu** (yêu cầu người dùng 17/07/2026): trên vật thể cong,
   độ cong phải do **handle** gánh, không phải do thêm anchor. Đường bezier uốn theo biên
   liên tục trong band dung sai của loại biên đó (§2.3), KHÔNG chấp nhận chuỗi đoạn
   gần-thẳng nối bằng anchor dày. Chuẩn từ GT tay: **hình tròn/hạt cườm = 2–4 anchor**
   (alphadorn có subpath 2 anchor cho cung đơn), quả dâu ≈ 10 anchor, cung lớn kim loại
   chord tới 170px. Đo bằng: handle/chord median 0.34–0.49 **và** mật độ anchor không vượt
   bảng §1.1 trên đoạn cong trơn — vi phạm một trong hai là fail.

---

## 3. Chẩn đoán 5 nguyên nhân gốc

| # | Nguyên nhân | Vị trí code |
|---|---|---|
| RC1 | Gate dung sai là **5 hằng số toàn ảnh** (0.30/0.45/0.60/0.30/0.45 document-px) — ép fit bám răng cưa cả ở vùng len tơi mà người vẽ bỏ qua | `_jp_accuracy_limits` vectorize.py:108–123; áp tại :1749–1765, :1812–1820, :2369–2377, :2403–2442 |
| RC2 | Mask SAM nhị phân → contour răng cưa nguyên pixel; nhánh **marching-squares subpixel đã có sẵn** nhưng chỉ chạy khi có soft alpha | dispatch vectorize.py:2298–2302; subpixel contours.py:397; binary cv2.findContours contours.py:439 |
| RC3 | Contour khổng lồ (kem+xích dính liền) >1000 anchor: jp-exact `allow_global_refit=False` → **raise**, không có cơ chế tách | `_enforce_photoshop_2022_anchor_limit` vectorize.py:1368–1408 (raise :1385); từ chối split :2344–2347 |
| RC4 | Anchor đặt theo đệ-quy-chia-tại-max-error (Schneider thuần) — không theo **corner + curvature extrema** như người vẽ | fit grid vectorize.py:1693–1769; bezier_fit.py `fit_closed_cubics` :1599 |
| RC5 | Mặc định sai: `run_user_image.py` default `compact`; SAM chạy không kèm alpha mềm nên rơi nhánh binary | run_user_image.py (env `AUTO_PATH_PATH_PROFILE`); adapter SAM trả mask uint8 |

---

## 4. Kiến trúc nâng cấp

```mermaid
flowchart TD
    A[Ảnh gốc 2500px] --> B["Tầng 1: Semantic<br/>SAM 2.1 (nay) → HQ-SAM2 (thử nghiệm)"]
    A --> C["Tầng 2: Soft alpha 16-bit<br/>BiRefNet_HR-matting (MIT, fp16, tile)"]
    B --> D[Alpha fusion<br/>đã có: fuse_semantic_alpha]
    C --> D
    D --> E["Contour subpixel<br/>marching squares trên alpha (ĐÃ CÓ<br/>contours.py:397 — chỉ cần luôn cấp alpha)"]
    D --> F["Edge-softness map<br/>độ rộng chuyển alpha 0.05→0.95<br/>theo pháp tuyến (mới, CPU)"]
    F --> G["Tolerance map per-segment<br/>cứng 1–2px / cong 2–4px / fuzzy 6–12px"]
    E --> H["Neck-cut splitter<br/>contour >950 anchor → tách giữ Euler (mới)"]
    G --> I["Anchor placement v2<br/>corner (alphamax clean-room) +<br/>curvature extrema + chord budget"]
    H --> I
    I --> J["Schneider G1 fit<br/>handle prior 1/3 chord (đã có, thêm prior)"]
    J --> K["Style gates fingerprint<br/>+ chọn ít-anchor-nhất (đã có)"]
    K --> L["(Tùy chọn) DiffVG polish<br/>topology cố định, loss style"]
    L --> M[PS 2022 PathItem / 8BIM embed]
    K --> M
```

---

## 5. Hạng mục theo phase

### Phase 0 — Sửa nền đo lường (0.5–1 ngày) ✅ tiên quyết
- **0.1** GT importer/eval expose **inactive subpaths** (alphadorn: 552 anchor outline kem đang bị bỏ khỏi raster GT → benchmark hiện chỉ so 24/39 subpath, fg 87k px thay vì ~1.1M px). File: `app/ground_truth/photoshop_path.py`, `evaluate.py`.
- **0.2** Chuẩn hoá bộ đo: gộp `analyze_path_style.py` + benchmark vào 1 lệnh `make hand-style-report` chạy đủ 4 GT.
- **0.3** ✅ (17/07) Ảnh gốc 4 ca đã lưu `datasets/ground-truth/jp-client-samples/images/`. Bổ sung **benchmark end-to-end**: ảnh gốc → segmentation AI → vectorize → so với path tay (khác oracle benchmark hiện tại vốn fit từ mask raster-từ-tay — oracle đo trần của fitter, end-to-end đo cả hệ thống thật).
- DoD: báo cáo baseline 4/4 GT với full geometry (active+inactive), cả oracle lẫn end-to-end, lưu `datasets/reports/`.

### Phase 1 — Tolerance đúng tầng + hết crash (3–5 ngày) ⭐ giá trị/chi-phí cao nhất
- **1.1** Mặc định `jp-client-exact` ở `run_user_image.py` + panel UXP; `compact` chỉ còn là opt-in debug.
- **1.2** **Luôn** sinh soft alpha: bật BiRefNet (đã có adapter `birefnet.py`, tile 2500px, fp16) hoặc tối thiểu dùng SAM logits làm prob-map → pipeline tự đi nhánh subpixel `contours.py:397` (đã có sẵn, chỉ thiếu input). Giữ `_normalise_vector_alpha` (:2100) nhận uint16 không quantize.
- **1.3** **Edge-softness map**: đo độ rộng chuyển alpha 0.05→0.95 theo pháp tuyến từng điểm biên (tận dụng hạ tầng Scharr/pháp tuyến có sẵn ở `_refine_binary_contours_to_alpha` :2194–2240). CPU, không cần model mới.
- **1.4** **Tolerance map per-segment**: `_jp_accuracy_limits` trả **hàm theo arc** thay vì 5 scalar; điểm chèn: `_locally_refine_cubic_candidate` :770/:787/:817, ordered-arc QA :2369–2372, final gate :2403. Band theo §2.3. Cực quan trọng: fuzzy-band tự nó kéo anchor xuống (không cần bám tua len) → RC3 phần lớn tự tan.
- **1.5** **Neck-cut splitter** (chốt chặn còn lại của RC3): trước fit, nếu ước lượng anchor >950 → tách contour tại eo hẹp (skeleton/erosion neck), mỗi mảnh 1 subpath kín, kiểm `_topology_signature` (:1017) + `_repair_compound_topology` (:2354) giữ Euler. Điểm chèn: vectorize.py:2347.
- DoD: keychain SAM mask → fit **thành công**, ≤450 anchor, fingerprint pass, import PS không warning; 4/4 GT benchmark không tụt (test :487 `exact ≤ compact` vẫn xanh).

### Phase 2 — Anchor placement như người vẽ (1–1.5 tuần)
> Phase này hiện thực trực tiếp spec §2.6: bezier **cong theo** biên vật thể bằng handle
> dài, anchor chỉ đặt ở corner/extrema — không rải anchor để "bám" biên cong.
- **2.1** Corner detection kiểu **alphamax của Potrace** (⚠ GPL: chỉ đọc paper, clean-room reimplement — tuyệt đối không copy/port code; xem §6) phân loại corner vs smooth trước khi fit.
- **2.2** Đặt anchor tại **curvature extrema** (điểm tiếp tuyến ngang/dọc + đỉnh cong) — đúng thói quen retoucher/type-designer; giữa 2 extrema không đặt anchor, để handle gánh.
- **2.3** **Chord budget theo độ cong** (bảng §1.1): kim loại 40–170px, hữu cơ 8–15px — thay cho spacing escalation đều tay ở `_reclaim_jp_anchors` (:1825–1853).
- **2.4** **Handle prior 1/3 chord**: thêm bias 0.33–0.5×chord vào ước lượng tiếp tuyến Schneider (bezier_fit.py :1599/:1698); giữ họ G1 (`_enforce_smooth_g1` :1415, `_suppress_hard_lateral_twists` :1362).
- DoD: anchor-transfer 4/4 GT trong ±30% số anchor tay; fingerprint pass; test D-shape G1 (:724/:924) xanh.

### Phase 3 — Nâng model biên (1 tuần, song song Phase 2 được)
**Cấu hình "AI tốt nhất" mục tiêu** (yêu cầu người dùng 17/07/2026) — routing theo vật liệu,
đo bằng edge-softness map (Phase 1.3):

```
Ảnh vào ──► SAM 2.1 Large / HQ-SAM2 (semantic, prompt/scope từ annotation đỏ nếu có)
              │
              ├─ biên cứng chiếm đa số (kim loại/nhựa: alphadorn, image7753)
              │    └► BiRefNet_HR alpha @tile → contour subpixel, tolerance 1–2px
              ├─ vật liệu mềm (len/vải: keychain, tea lá)
              │    └► BiRefNet_HR-matting alpha 16-bit → tolerance band theo softness
              └─ lông tơ/tóc cực khó (knit hat)
                   └► auto-trimap từ mask semantic → ViTMatte-S → band fuzzy 6–12px
Ảnh > 4400px cạnh (ca tea 6600×4400): bắt buộc tile 1536 + overlap 320 (adapter đã hỗ trợ),
marching-squares chạy theo tile hoặc trên alpha downsample-≤1.15x đúng luật jp-exact.
```

Chiến lược 2 tầng cho RTX 3050 6GB (fp16, batch=1, giải phóng VRAM giữa 2 tầng — pattern đã có ở `release_cuda_models`):
- **3.1** `BiRefNet_HR-matting` (MIT) làm nguồn alpha mặc định cho vật liệu mềm; tile 1536 + overlap (adapter đã hỗ trợ) cho 2500px.
- **3.2** Thử **HQ-SAM2** (`sam2.1_hq_hiera_large`, Apache-2.0, beta) — gần như chỉ đổi checkpoint trên API `SAM2ImagePredictor` hiện có; A/B với SAM 2.1 trên 4 GT.
- **3.3** Case khó (tóc/kính): auto-trimap từ mask tầng 1 (erode/dilate; mượn **logic** của Matte-Anything) → **ViTMatte-S** (Apache-2.0, grid-sample chống OOM) hoặc **MAM** (MIT, nhẹ hơn).
- **3.4** `lowConfidenceRegions` + softness map → nới tolerance cục bộ và tô vùng review trên UI.
- DoD: so sánh A/B có số liệu (IoU biên, softness distribution) trên 4 GT + 5 ảnh sản phẩm mới; chọn default bằng số liệu.

### Phase 4 — (Tùy chọn) Polish khả vi + học từ dữ liệu (2 tuần, tách nhánh nghiên cứu)
- **4.1** **DiffVG** (Apache-2.0) polish topology-cố-định: init từ path Phase 2, loss = soft-IoU(alpha) + λ₁·handle-length-prior(1/3 chord) + λ₂·twist-penalty (dấu cross-product handle vs dấu curvature) + λ₃·spacing-penalty(<1.5px). ⚠ build CUDA trên Windows hay vỡ → dựng trong WSL/Docker, chạy offline batch, không nằm trên đường nóng của plugin.
- **4.2** Mở rộng corpus GT 4 → 20+ file path tay client (kể cả inactive subpaths và bản ảnh có **khoanh đỏ scope** của client — xem §1.2).
- **4.3** (Nghiên cứu) học tolerance map / anchor placement từ corpus (feature: curvature, softness, material class). Chỉ làm khi 4.2 đủ dữ liệu.
- DoD 4.1: fingerprint + P95 band cải thiện có ý nghĩa so Phase 2 trên ≥3/4 GT, thời gian polish ≤ 30s/ảnh offline.

### Phase 5 — Productization topology + quy trình client (4–6 ngày)
- **5.1** Tùy chọn "giản lược kim loại" kiểu alphadorn: mắt xích = components rời đơn giản, không khoét lỗ (mặc định vẫn even-odd holes như tea/knit).
- **5.2** Xuất/nhập **inactive subpaths** đúng 8BIM để round-trip file client không mất dữ liệu.
- **5.3** Cập nhật tests: nới các hằng số hardcode 0.30/0.45 trong `test_hand_style_regressions.py` :181/:287 sang đọc từ tolerance-band API; thêm regression cho keychain (mask SAM thật, không chỉ mask tổng hợp).
- **5.4** Tài liệu + UI: hiển thị band tolerance/softness, nút "hand-style" là mặc định.

---

## 6. Repo/model tham khảo & license (đã thẩm định 17/07/2026)

### Vector hóa / fit đường cong
| Repo | License | Dùng thế nào | Chi phí |
|---|---|---|---|
| Schneider FitCurves (Graphics Gems) | free-use | Lõi fit hiện tại; thêm handle-prior + extrema placement | Rất thấp |
| paper.js `simplify()` | MIT | Tham chiếu tolerance thích ứng + curvature API (mượn thuật toán) | Thấp |
| **VTracer** (visioncortex) | MIT | Baseline so sánh không-GPL; `pip install vtracer` | Thấp |
| **DiffVG** (BachiLi) | Apache-2.0 | Polish topology-fixed (Phase 4); build trong WSL/Docker | Cao |
| LIVE (Picsart) | theo diffvg | Chỉ mượn ý tưởng xing-loss chống tự cắt | — |
| DeepSVG `svglib` | MIT | Tiện ích I/O SVG cho eval harness | Thấp |
| Potrace | **GPLv2+ ⚠** | **Chỉ đọc paper** (alphamax corner rule) — cấm copy/port code; nếu cần code phải mua Potrace Professional | — |
| Im2Vec / StarVector | không rõ / sai domain | Bỏ qua | — |

### Model biên (khả thi trên RTX 3050 6GB)
| Model | License | Vai trò | VRAM/tốc độ |
|---|---|---|---|
| **BiRefNet_HR-matting** (01–02/2025) | MIT | Alpha mềm 16-bit mặc định cho len/lông/kính | fp16 tile 1536; ~1–3s/ảnh |
| BiRefNet (base) | MIT | SOTA DIS, thay/bổ sung SAM cho ảnh nền trắng không cần prompt | ~3.5GB fp16 |
| **HQ-SAM2** (`sam2.1_hq_hiera_large`) | Apache-2.0 (beta) | Thay checkpoint SAM2.1, biên sắc hơn, cùng API | ~1GB weights; ảnh ≤1024 |
| HQ-SAM ViT-B | Apache-2.0 | Phương án prompt-based an toàn VRAM nhất | 3–4GB fp16 |
| ViTMatte-S | Apache-2.0 | Matting từ auto-trimap, grid-sample chống OOM | vừa 6GB |
| MAM (SHI-Labs) | MIT | M2M module nhẹ sau SAM | nhẹ |
| InSPyReNet (`transparent-background`) | MIT | Fallback pip dễ nhất | nhẹ |
| Edge-softness | tự dựng | Độ rộng chuyển alpha 0.05→0.95 theo pháp tuyến — **không cần model mới** | CPU |

---

## 7. Rủi ro & biện pháp

| Rủi ro | Biện pháp |
|---|---|
| Tests hiện tại gãy khi đổi gate/tolerance (danh sách chính xác: `test_hand_style_regressions.py` :181/:242/:287; `test_vector_pipeline_regressions.py` :78/:95/:108/:373/:487/:724/:924) | Phase 5.3 refactor test đọc band từ API; chạy full suite mỗi PR; giữ bất biến: D-shape G1, `exact ≤ compact` anchors, contourSource subpixel |
| Neck-cut đổi topology (Euler) → final gate raise :2414 | Splitter phải qua `_topology_signature` trước/sau; chỉ tách khi Euler bảo toàn; fallback = per-segment tolerance không tách |
| GPL Potrace lây nhiễm | Clean-room: 1 người đọc paper viết spec, người khác code; log lại quy trình |
| HQ-SAM2 beta không ổn định | Chỉ A/B sau feature-flag `AUTO_PATH_SEGMENTER=sam2-hq`; SAM 2.1 vẫn là default đến khi thắng trên số liệu |
| VRAM 6GB OOM khi chạy 2 model | Pattern release-trước-load đã có (`release_cuda_models`); fp16 bắt buộc; tile 2500px |
| Benchmark đang so **thiếu** 552 anchor inactive của alphadorn → số "IoU 0.978/250 anchors" là so với hình học một phần | Phase 0.1 sửa trước mọi kết luận chất lượng khác |
| (Phát hiện 18/07 khi làm Phase 0.1) Raster full-geometry bằng even-odd **XOR cả subpath inactive chồng lấn active** tạo sliver hư cấu client không vẽ → oracle fail giả (topology mismatch). Trong PS, subpath inactive không tham gia clipping | Oracle pass/fail dùng **active-only** (ngữ nghĩa clipping thật); full-geometry chỉ dùng cho thống kê style/anchor. Đánh giá "đủ hình học vẽ" đúng cách = so sánh **từng subpath curve** (Fréchet per-subpath), không phải raster XOR — đưa vào Phase 4.2 harness |
| DiffVG build vỡ trên Windows | Chạy trong WSL2/Docker, offline; không đưa vào đường nóng plugin |

---

## 8. Definition of Done (toàn plan)

1. `make hand-style-report`: 4/4 ca §1.2 (full geometry, gồm inactive) đạt spec §2 ở độ phân giải gốc — fingerprint pass, anchor ≤1.3× tay, P95 theo band, topology khớp (image7753 phải giữ đủ ~316 hole).
2. Ảnh keychain: fit thành công không crash/cap-warning, ≤450 anchor, người dùng chấp nhận nét vẽ khi soi 300% trong PS 2022. Kiểm chứng §2.6 trên chính ảnh này: hạt cườm vàng/đỏ ≤4 anchor, thân dâu ≤12 anchor, mắt xích tròn ≤6 anchor — bezier ôm cong, không đa giác hoá.
3. 5 ảnh sản phẩm mới (ngoài GT) đạt fingerprint mà không chỉnh tay tham số.
4. Import PS 2022: PathItem + 8BIM embed round-trip drift <0.001px (đã đạt), không warning host-cap.
5. Toàn bộ pytest + npm test xanh; báo cáo A/B model biên có số liệu lưu `datasets/reports/`.

---

## 9. Thứ tự ưu tiên & ước lượng

| Ưu tiên | Hạng mục | Effort | Giá trị |
|---|---|---|---|
| P0 | Phase 0 (nền đo) + Phase 1 (tolerance map, subpixel alpha, neck-cut) | ~1 tuần | Hết crash, hết "nét xấu" cấp hệ thống |
| P1 | Phase 2 (anchor placement extrema + chord budget + handle prior) | 1–1.5 tuần | Nét "giống tay" thật sự |
| P1 | Phase 3 (BiRefNet_HR-matting default, A/B HQ-SAM2) | 1 tuần (song song) | Biên nguồn sạch hơn cho mọi phase |
| P2 | Phase 5 (topology option, inactive round-trip, tests, UI) | 3–5 ngày | Production-ready |
| P3 | Phase 4 (DiffVG polish, corpus, learned) | 2 tuần+ | Đỉnh chất lượng, làm sau khi P0–P2 ổn |

> **Nguyên tắc xuyên suốt:** người vẽ tay không "chính xác hơn" máy — họ **chọn đúng chỗ để không chính xác** (bỏ tua len, nuốt răng cưa, tách hình khôn ngoan). Mọi hạng mục trên đều nhằm dạy pipeline sự lựa chọn đó, thay vì ép nó bám pixel chặt hơn.
