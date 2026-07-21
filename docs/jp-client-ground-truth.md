# JP Client Exact: hiệu chỉnh từ path Photoshop vẽ tay

## Ground truth đã nhập

Bốn JPEG khách hàng cung cấp có Photoshop clipping path thật trong APP13/8BIM.
Hệ thống đọc trực tiếp anchor, left/right handle, trạng thái subpath và even-odd
fill; nét đỏ hiển thị trên ảnh không được dùng làm mask huấn luyện.

| Mẫu | Kích thước | Subpath hoạt động | Anchor vẽ tay |
|---|---:|---:|---:|
| Earl Grey / tea | 6600×4400 | 142 | 2918 |
| Alphadorn | 2500×2500 | 24 | 122 |
| Knit hat | 1536×2048 | 19 | 467 |
| Necklace | 5000×3335 | 317 | 1951 |

`alphadorn_product06.jpg` còn 15 subpath compatibility bị Photoshop vô hiệu hóa;
importer lưu chúng để audit nhưng không dùng làm ground truth hoạt động.

JSON đã trích xuất nằm tại:

```text
datasets/ground-truth/jp-client-samples/*.path.json
```

Nhập thêm ảnh có embedded path:

```powershell
cd D:\PS\pluginpath\ai-engine
.\.venv\Scripts\python.exe .\scripts\import_photoshop_ground_truth.py `
  "C:\path\sample.jpg" `
  "..\datasets\ground-truth\jp-client-samples\sample.path.json"
```

## Thuật toán `jp-client-exact`

Profile mới không thay đổi hành vi của profile `compact`:

1. Giữ micro-component tới khoảng 1 px² thay vì lọc cứng 48 px².
2. Fit song song cubic Schneider có tangent khóa và cubic least-squares có hai
   handle độc lập. Trong 5.458 anchor hoạt động của bốn mẫu, 79,8% knot có
   handle unlinked; fitter tự do vì vậy thường gần phong cách Pen Tool thật hơn.
3. Mỗi cubic được ánh xạ xác định vào đúng cung nguồn theo thứ tự quanh contour.
   QA cục bộ chặn dây cung cắt qua hõm mà metric nearest-boundary toàn contour
   có thể bỏ sót. Ngưỡng sản xuất là P95 cục bộ khoảng 0,6–0,75 px và hard
   Hausdorff 1,25 px tài liệu.
4. Candidate thô đạt global QA được sửa theo kiểu hybrid: giữ nguyên các cubic
   tốt, chỉ refit những span sai bằng open-cubic fitter. Sau hard gate hình học,
   một regularizer nhỏ chọn điểm gối ít anchor; không tối thiểu anchor bằng mọi
   giá.
5. Tính tangent split bằng khoảng cách cung vật lý khi mật độ sample hai phía
   lệch mạnh, tránh hook do staircase/marching-squares.
6. Giữ closed cubic chỉ có hai anchor; CEP/UXP không còn loại các micro-loop này.
7. Nếu một loop dưới pixel bị thoái hóa khi simplify, chỉ loop đó dùng convex
   envelope cục bộ; toàn tài liệu không bị hủy.
8. Ground-truth oracle raster bằng supersampling rồi area-downsample. Cách cũ
   dùng `LINE_AA` làm biên path tay phình ra khoảng 1–2 px và cho metric sai.
9. Với `jp-client-exact`, giới hạn 1.000 anchor/subpath của Photoshop 2022 là
   hard gate. Hệ thống không refit lại toàn contour sau QA chỉ để ép dưới cap;
   nếu không thể giữ chất lượng trong giới hạn host thì trả lỗi để review.

Regression ảnh hoa 5.184×3.456 tạo subpath chính 333 anchor, tổng 418 anchor,
P95 0,435 px, P99 0,582 px, Hausdorff 0,855 px và topology khớp. Hai lần chạy
độc lập cho cùng SHA-256 của `path.json`.

## Hand-style fidelity (2026-07)

So sánh thống kê bốn path tay với kết quả tự động cho thấy bốn "dấu vân tay
máy": cubic xoắn chữ S do fit nhiễu răng cưa (flower thực tế: 23% segment),
cụm anchor cách nhau dưới 1,5 px (tay: 0), cạnh thẳng mang handle giả 1/3
chord (tay: 18–36% side có handle = 0), và lựa chọn accuracy-first mua 438
anchor cho alphadorn khi retoucher chỉ dùng 122. Các thay đổi:

1. **Guard xoắn ngang chord**: `_cubic_lateral_offsets`/`has_cubic_lateral_twist`
   phát hiện hai control nằm hai phía chord. Fitter chỉ chấp nhận cubic chữ S
   khi nó nằm trong **lateral envelope của chính nguồn** (S thật được giữ —
   path tay có S với biên độ tới 33% chord; S bịa từ nhiễu bị loại). Trước khi
   split, thử "detwist" bằng cách co handle phía lệch nhỏ. Sau G1/fairness có
   pass `_suppress_hard_lateral_twists` vì hai bước đó xoay handle sau khi
   acceptance đã chạy.
2. **Chord-first (Occam)**: nếu chord thẳng đã thỏa tolerance thì vẽ đoạn
   thẳng như retoucher, không cho least-squares tiêu handle vào nhiễu; đoạn
   chordal xuất ra với **handle thu về 0** (fit_closed_cubics chỉ collapse tại
   seam corner để giữ bất biến G1 của profile compact).
3. **Fairness floor guard**: `_fair_handle_length` không được "thổi" handle
   về 0,85×chord trên nguồn đo được là thẳng (lỗi curvature-floor cũ).
4. **Merge cluster**: `_merge_short_cubic_spans` gộp anchor cách nhau < 2 px
   (batch theo pass, kiểm topology một lần mỗi pass); khi vượt cap 1000 của
   host thì leo thang khoảng cách merge — mọi merge vẫn phải qua gates
   ordered-arc nên chỉ đổi anchor lấy sự gọn gàng, không đổi lấy sai số.
5. **Sparse-first trong gates**: `_select_hand_style_first` — khi mọi candidate
   đã đạt gates tuyệt đối thì ưu tiên ít anchor (đúng hành vi tay);
   `_select_accuracy_first` chỉ còn dùng cho fallback ngoài gates.
   `_select_topology_safe_replacements` cũng sparse-first cùng lý do.
6. **De-spur + binary-refine fallback**: contour pixel retrace 1 px
   (`remove_contour_spurs`) và contour snap-gradient tự cắt được xử lý thay vì
   hủy cả document; nguồn được định hướng theo operation trước khi fit để
   mapping ordered-arc luôn khả thi.

Kết quả oracle sau thay đổi (alphadorn 2500 px, jp-client-exact): 227 anchor
(trước: 438; tay: 122), sTwist 0,88% (tay 0,82%), backtrack/overlap 0/0,
zero-handle side 36,6% (tay 17,6%), P95 0,217 / P99 0,294 / Hausdorff 0,583 px,
`meetsExactGeometry=true`, không cần review. Profile compact cùng ảnh: 0%
sTwist, IoU 0,991. Regression style nằm ở
`ai-engine/tests/test_hand_style_regressions.py`.

Đo "vân tay phong cách" của bất kỳ path JSON nào (ground truth hoặc
`auto-path.json`):

```powershell
.\.venv\Scripts\python.exe .\scripts\analyze_path_style.py <file.json>
```

Lưu ý: ngưỡng nhiễu xoắn 0,15 px tính ở **analysis raster**. Trên một lần chạy
downsample (ví dụ necklace 1536/5000 ≈ 3,26×), lobe dưới sàn nhiễu analysis có
thể hiện thành ~0,4–0,5 px document trong thống kê — đúng với cảnh báo sẵn có
rằng kết quả downsample mạnh không dùng để duyệt production; ở độ phân giải
gốc hiện tượng này không xảy ra.

Giới hạn đã xác minh (không phải regression — hành vi cũ fail giống hệt, đã
kiểm chứng bằng cách tắt toàn bộ guard mới):

- **Tea 1536 (downsample 4,3×), compact/maximum**: outline chính quá xù xì —
  mọi cubic fit tự cắt ở mọi tolerance kể cả khi thu handle; pipeline trả lỗi
  review thay vì polygon. Chạy ở độ phân giải gốc hoặc dùng alpha matte cho
  vùng lông (đúng thiết kế mục 4.2 của PLAN).
- **Knit hat 2048 (native), jp-client-exact**: subpath lông chính không thể
  vừa đạt gate 0,30/0,45 px vừa nằm dưới cap 1.000 anchor của host (tay dùng
  415 anchor vì retoucher chủ động làm mượt qua lông — một lựa chọn ngữ nghĩa,
  không phải fit hình học). Lỗi trả về là gate rejection trung thực; lông theo
  spec thuộc về alpha matte.

Request API:

```json
{
  "offsetPx": 0,
  "anchorDensity": "normal",
  "accuracy": "maximum",
  "pathProfile": "jp-client-exact",
  "minComponentArea": 1,
  "keepHoles": true
}
```

Runner offline:

```powershell
$env:AUTO_PATH_PATH_PROFILE = "jp-client-exact"
$env:AUTO_PATH_MIN_COMPONENT_AREA = "1"
```

Panel Photoshop 2022 đã có mục **Profile → JP Client Exact** và chọn profile này
làm mặc định.

## Benchmark oracle

Benchmark `ground-truth path → alpha → vectorizer` tách lỗi Bézier khỏi lỗi
SAM2/BiRefNet. Kết quả đại diện:

| Mẫu / analysis | Manual | Auto | IoU | Ghi chú |
|---|---:|---:|---:|---|
| Alphadorn 2500 px | 24 / 122 | 24 / 181 | 0.9910 | topology khớp |
| Alphadorn 1024 px | 24 / 122 | 24 / 169 | 0.9862 | topology khớp |
| Knit hat 1024 px | 19 / 467 | 24 / 730 | 0.9950 | downsample 2× làm đổi micro-topology |
| Tea 1024 px | 142 / 2918 | 128 / 1588 | 0.9872 | downsample 6.44× làm mất loop cực nhỏ |
| Necklace 1024 px | 317 / 1951 | 306 / 1967 | 0.9356 | downsample 4.88×, không dùng để duyệt production |

Chạy lại benchmark:

```powershell
cd D:\PS\pluginpath\ai-engine
.\.venv\Scripts\python.exe .\scripts\benchmark_ground_truth.py `
  "..\datasets\ground-truth\jp-client-samples\alphadorn_product06.path.json" `
  --output ".\artifacts\gt-benchmark\alphadorn-full" `
  --max-edge 2500 --profile jp-client-exact
```

Các mẫu bị downsample mạnh chỉ kiểm tra độ ổn định, không phải tiêu chuẩn duyệt
micro-component. Production cần vector hóa alpha ở độ phân giải gốc hoặc gần
độ phân giải gốc và chỉ auto-accept khi topology/metric đạt ngưỡng.

## Giới hạn

Bốn ảnh đủ làm golden regression và hiệu chỉnh phong cách path, chưa đủ để
huấn luyện một mô hình tổng quát. Embedded path chỉ dạy cách vector hóa biên;
nó không tự giải quyết việc chọn đúng vật thể. Chất lượng cuối vẫn gồm hai bài
toán riêng: SAM2/BiRefNet tạo alpha đúng và vectorizer chuyển alpha thành path.
