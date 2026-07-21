# PLAN — Plugin AI Auto Clipping Path cho Adobe Photoshop

**Phiên bản:** 1.0  
**Ngày:** 10/07/2026  
**Mục tiêu:** Tạo plugin/phần mềm tự động sinh clipping path dạng Bézier giống thao tác Pen Tool thủ công, xử lý được ảnh sản phẩm và ảnh khó, đồng thời cho phép chỉnh sửa trực tiếp trong Photoshop và xuất SVG.

---

## 1. Kết luận kiến trúc

Giải pháp nên gồm **hai thành phần**:

1. **Photoshop UXP Plugin**
   - Giao diện chọn đối tượng, cấu hình chất lượng và xem trước.
   - Đọc pixel trực tiếp từ tài liệu Photoshop.
   - Nhận kết quả Bézier từ AI Engine.
   - Tạo **Photoshop PathItem native** trong bảng Paths.
   - Đặt path thành clipping path, tạo selection/vector mask và xuất SVG.

2. **Local AI Engine**
   - Chạy mô hình segmentation/matting.
   - Làm sạch biên, phát hiện lỗ và nhiều đối tượng.
   - Chuyển mask thành cubic Bézier ít anchor.
   - Tối ưu đường cong theo pixel gốc.
   - Trả về JSON chứa anchor và tay nắm Bézier.

> Không nên chạy PyTorch trực tiếp trong UXP. Plugin chỉ xử lý UI và tích hợp Photoshop; AI chạy ở tiến trình Python/ONNX/TensorRT riêng trên máy hoặc server.

```mermaid
flowchart LR
    A[Photoshop Document] --> B[UXP Plugin]
    B -->|pixels + prompts| C[Local AI Engine]
    C --> D[Segmentation / Matting]
    D --> E[Boundary Refinement]
    E --> F[Bezier Vectorization]
    F --> G[QC + Confidence]
    G -->|Path JSON| B
    B --> H[Photoshop Native Path]
    B --> I[SVG]
    B --> J[Selection / Vector Mask]
```

---

## 2. Nguyên tắc sản phẩm

### 2.1 Không hứa “100% tự động” cho mọi ảnh

Một clipping path vector không thể biểu diễn hoàn hảo tóc, lông, vải xuyên sáng, kính trong hoặc motion blur. Sản phẩm phải dùng mô hình **AI + human-in-the-loop**:

- Ảnh biên cứng: tạo path tự động hoàn chỉnh.
- Ảnh biên phức tạp: AI tạo path ban đầu và đánh dấu vùng cần kiểm tra.
- Tóc/lông/transparency: xuất kết hợp **hard path + alpha mask**, thay vì cố nhồi toàn bộ chi tiết vào hàng nghìn anchor.

### 2.2 Photoshop native path là đầu ra chính

SVG là đầu ra trao đổi, không phải cơ chế chỉnh sửa chính trong Photoshop. Plugin phải tạo trực tiếp `Document.pathItems.add(...)`, bởi Photoshop hỗ trợ anchor, left/right direction handle và compound subpath dưới dạng native PathItem từ phiên bản 23.3.

Đầu ra mỗi lần chạy:

- `AUTO_MAIN` — path chính trong bảng Paths.
- `AUTO_DETAIL` — path phụ cho chi tiết hoặc bộ phận riêng.
- `AUTO_HAIR_MASK` — alpha/layer mask khi cần.
- File `.svg` — vector trao đổi.
- File `.json` — dữ liệu anchor để tái tạo và debug.

### 2.3 Đường path phải giống người dùng Pen Tool

Ưu tiên:

- Anchor nằm tại corner, điểm đổi độ cong và vùng biên quan trọng.
- Ít anchor nhưng không làm mất hình dáng.
- Tay nắm liên tục G1 ở đoạn trơn.
- Corner point có tay nắm độc lập.
- Không tự cắt nhau.
- Giữ đúng lỗ, vùng rỗng và nhiều thành phần.
- Hỗ trợ offset vào trong `0 / 1 / 2 / 3 px`, tương tự Auto Path.

---

## 3. Yêu cầu chức năng

### 3.1 Chế độ chọn đối tượng

1. **Auto Subject** — tự tìm chủ thể chính.
2. **Click Select** — click vào đối tượng cần cắt.
3. **Box Select** — kéo khung quanh đối tượng.
4. **Photoshop Selection** — dùng selection hiện tại làm prompt.
5. **Add / Remove Prompt** — click thêm vùng giữ hoặc loại bỏ.
6. **Multi-object** — chọn nhiều vật thể và tạo nhiều path.

### 3.2 Preset ảnh

- Product — nền trắng/xám, biên cứng.
- Fashion — người, tóc, vải.
- Jewelry — phản xạ, khe nhỏ, lỗ.
- Bicycle/Machine — nhiều chi tiết và lỗ.
- Footwear — nhiều bộ phận chồng lấn.
- Transparent — kính, nhựa trong.
- Custom — cấu hình thủ công.

### 3.3 Tùy chọn path

- Offset: `-3 px` đến `+3 px`.
- Smoothness: Low / Medium / High.
- Accuracy: Fast / Balanced / Maximum.
- Anchor density: Sparse / Normal / Dense.
- Keep holes.
- Ignore components nhỏ hơn N pixel.
- Include/exclude shadow.
- Hard path only / Hybrid path + alpha.
- Tách thành nhiều Photoshop PathItem hoặc compound path.

### 3.4 Công cụ chỉnh sửa nhanh

Plugin không cần thay thế Direct Selection/Pen Tool của Photoshop, nhưng phải hỗ trợ:

- Regenerate vùng cục bộ bằng box nhỏ.
- Add foreground point.
- Add background point.
- Khóa các đoạn path đã đúng.
- Refit đoạn được chọn với ít/nhiều anchor hơn.
- Smooth selected segment.
- Convert smooth ↔ corner.
- Undo/redo trong một history state rõ ràng.

### 3.5 Xuất kết quả

- Tạo native Path trong bảng Paths.
- Đặt thành clipping path bằng `makeClippingPath()`.
- Tạo selection từ path.
- Tạo layer/vector mask.
- Xuất SVG với compound path và `fill-rule="evenodd"`.
- Lưu PSD/PSB giữ nguyên path.
- Tùy chọn lưu JPEG/TIFF có clipping path.

---

## 4. Xử lý các loại ảnh minh họa

### 4.1 Vật thể có lỗ — nhẫn, vòng, tay cầm

- Sinh một outer subpath.
- Sinh một hoặc nhiều inner subpath.
- Gán inner subpath là subtract/even-odd.
- Kiểm tra chiều winding và topology trước khi đưa vào Photoshop.

### 4.2 Người, tóc và lông

- Thân người/quần áo: cubic Bézier path.
- Tóc xõa, tua rua, lông: alpha matte riêng.
- Nếu người dùng chọn “Hard path only”, chỉ giữ silhouette chính và bỏ sợi nhỏ dưới ngưỡng.
- Nếu chọn “Hybrid”, path dùng cho phần biên cứng, alpha mask dùng cho phần bán trong suốt.

### 4.3 Giày và nhiều vật thể chồng nhau

- Instance segmentation tách từng chiếc hoặc từng bộ phận.
- Cho phép chọn compound output hoặc nhiều path độc lập.
- Không tự nối hai vùng chỉ vì khoảng cách gần nhau.

### 4.4 Mũ, chai, sản phẩm biên trơn

- Dùng ít anchor.
- Ưu tiên đoạn cubic dài, tay nắm cân đối.
- Anchor chỉ xuất hiện ở đỉnh, đáy, corner và điểm đổi độ cong.

### 4.5 Xe đạp, máy móc, phụ kiện nhỏ

- Giữ outer frame và các lỗ lớn.
- Nhóm chi tiết theo kích thước và độ quan trọng.
- Cho phép tạo `Path 1 = outer`, `Path 2 = holes`, `Path 3 = accessories`.
- Các chi tiết mảnh như nan hoa phải có tùy chọn giữ/bỏ theo `minimum stroke width`.

---

## 5. Pipeline AI và vector hóa

### 5.1 Bước 1 — Lấy dữ liệu ảnh từ Photoshop

Dùng UXP Imaging API:

- Preview nhanh: lấy ảnh giảm kích thước.
- Final refinement: lấy vùng biên ở độ phân giải gốc.
- Luôn lưu `sourceBounds`, kích thước và scale factor.
- Nếu Photoshop trả về pyramid level khác 0, phải map tọa độ chính xác về canvas gốc.
- Dispose `PhotoshopImageData` sau khi sử dụng để tránh giữ bộ nhớ.

### 5.2 Bước 2 — Model router

Không dùng một model cho mọi ảnh.

| Loại nhiệm vụ | Model đề xuất | Vai trò |
|---|---|---|
| Chủ thể tổng quát, prompt point/box | SAM 2.1 | Chọn instance và refine tương tác |
| Biên sản phẩm độ phân giải cao | BiRefNet Dynamic/HR | Mask foreground sắc nét |
| Biên phức tạp | HQ-SAM | Cải thiện chi tiết mask promptable |
| Tóc/lông/transparency | BiRefNet HR Matting hoặc Matting Anything | Alpha matte |
| Model nhẹ/CPU | ONNX model rút gọn | Fallback |

Chiến lược mặc định:

1. SAM 2.1 xác định instance từ click/box.
2. BiRefNet tạo mask độ phân giải cao.
3. Giao/hợp mask theo confidence.
4. Matting model chỉ chạy trên dải biên không chắc chắn.
5. Người dùng sửa bằng positive/negative prompts nếu confidence thấp.

### 5.3 Bước 3 — Boundary refinement

- Tạo uncertainty band quanh mask thô.
- Chạy model/refiner trên tile full-resolution chỉ tại dải biên.
- Edge snapping theo gradient màu, Lab distance và local contrast.
- Loại halo nền trắng bằng color decontamination tùy chọn.
- Morphology chỉ dùng với kernel nhỏ; không làm tròn corner.
- Giữ topology của lỗ và các thành phần nhỏ được cấu hình.

### 5.4 Bước 4 — Trích contour

- Marching Squares hoặc OpenCV `findContours` với hierarchy.
- Chuẩn hóa contour theo tọa độ pixel center.
- Xác định outer/inner contour bằng hierarchy và winding.
- Loại contour nhiễu theo diện tích, chiều dài và confidence.
- Tách corner candidate trước khi simplify.

### 5.5 Bước 5 — Phát hiện corner và anchor candidate

Kết hợp:

- Curvature extrema.
- Thay đổi tangent.
- Harris/Shi-Tomasi trên dải biên.
- Gradient discontinuity.
- Semantic corner từ model phụ nếu cần.

Corner được khóa để bước simplify không làm mất góc thật.

### 5.6 Bước 6 — Simplify contour

- Dùng Ramer–Douglas–Peucker hoặc Visvalingam theo từng đoạn giữa hai corner.
- Tolerance tính theo độ phân giải ảnh và local curvature.
- Vùng biên thẳng: tolerance cao hơn.
- Vùng cong gắt/chi tiết nhỏ: tolerance thấp hơn.
- Không simplify qua lỗ hoặc điểm tiếp xúc quan trọng.

### 5.7 Bước 7 — Fit cubic Bézier

Áp dụng thuật toán Philip J. Schneider:

- Fit một hoặc nhiều cubic Bézier vào polyline.
- Tách đoạn tại điểm lỗi lớn nhất.
- Re-parameterize bằng Newton-Raphson.
- Giữ corner thành `CORNERPOINT`.
- Đoạn trơn thành `SMOOTHPOINT`.

Sau fit:

- Merge hai segment nếu sai số vẫn dưới ngưỡng.
- Prune anchor thừa.
- Ép G1 continuity ở điểm smooth.
- Giới hạn handle không vượt quá chiều dài segment hợp lý.

### 5.8 Bước 8 — Offset path

Offset thực hiện **trước bước fit cuối**, không chỉ dịch anchor:

1. Tạo signed-distance field hoặc polygon offset.
2. Offset contour `-3...+3 px`.
3. Sửa self-intersection và miter spike.
4. Fit lại cubic Bézier.

Cách này cho kết quả ổn định hơn so với dịch tay nắm trực tiếp.

### 5.9 Bước 9 — Pixel-guided optimization

Ở chế độ Maximum:

- Rasterize path hiện tại.
- So sánh với alpha/mask gốc.
- Tối ưu anchor và handle trong giới hạn nhỏ.
- Loss gồm:
  - Boundary distance/chamfer.
  - Signed-distance loss.
  - Edge alignment loss.
  - Curvature regularization.
  - Anchor-count penalty.
  - Self-intersection penalty.

Có thể dùng DiffVG cho bước tối ưu cuối, nhưng không dùng DiffVG làm toàn bộ pipeline vì chậm và khó kiểm soát topology.

### 5.10 Bước 10 — Quality control

Tự động từ chối hoặc cảnh báo nếu:

- Path tự cắt.
- Lỗ bị đảo.
- Có segment quá ngắn.
- Handle dài bất thường.
- Boundary error vượt ngưỡng.
- Số anchor quá cao.
- Có vùng confidence thấp kéo dài.

Mỗi path trả về:

- `qualityScore`.
- `boundaryErrorP95`.
- `anchorCount`.
- `lowConfidenceRegions`.
- `warnings`.

---

## 6. Tích hợp Photoshop UXP

### 6.1 Phiên bản hỗ trợ

- Mục tiêu tối thiểu: Photoshop **23.3 trở lên**.
- Từ 23.3, UXP DOM có `Document.pathItems`, `PathItems.add`, `PathPointInfo`, `SubPathInfo` và `PathItem.makeClippingPath`.
- Nếu cần hỗ trợ phiên bản cũ hơn, phải có adapter `batchPlay`; không nên đưa adapter này vào MVP.

### 6.2 Mapping JSON sang Photoshop path

Schema trả về từ AI Engine:

```json
{
  "width": 4000,
  "height": 3000,
  "paths": [
    {
      "name": "AUTO_MAIN",
      "closed": true,
      "operation": "add",
      "points": [
        {
          "anchor": [122.4, 87.1],
          "left": [117.0, 91.0],
          "right": [129.0, 82.5],
          "kind": "smooth"
        }
      ]
    }
  ]
}
```

UXP adapter:

```ts
// PathPointInfo numeric arrays are PostScript points, while the engine
// contract is pixels. This conversion is required for non-72-ppi documents.
const pixelToPoint = 72 / Number(document.resolution || 72);
const toPathUnits = ([x, y]: [number, number]) => [
  x * pixelToPoint,
  y * pixelToPoint
];

const point = new app.PathPointInfo();
point.anchor = toPathUnits(p.anchor);
point.leftDirection = toPathUnits(p.left);
point.rightDirection = toPathUnits(p.right);
point.kind = p.kind === "corner"
  ? constants.PointKind.CORNERPOINT
  : constants.PointKind.SMOOTHPOINT;

const subPath = new app.SubPathInfo();
subPath.closed = true;
subPath.operation = mapShapeOperation(path.operation);
subPath.entireSubPath = points;

const pathItem = document.pathItems.add("AUTO_MAIN", subPaths);
await pathItem.select();
await pathItem.makeClippingPath(flatness);
```

Mọi thao tác thay đổi document phải chạy trong `core.executeAsModal()` và nên gom vào một history state.

### 6.3 Giao tiếp với AI Engine

- HTTP trên `127.0.0.1`.
- WebSocket hoặc polling để cập nhật tiến độ.
- Manifest v5 chỉ cho phép domain đã khai báo.
- Không bind `0.0.0.0` mặc định.
- Mỗi phiên sinh local token.
- Không upload ảnh ra cloud nếu người dùng chưa bật tùy chọn.

API đề xuất:

```text
GET  /v1/health
POST /v1/jobs
GET  /v1/jobs/{jobId}
POST /v1/jobs/{jobId}/refine
POST /v1/jobs/{jobId}/vectorize
GET  /v1/jobs/{jobId}/result
DELETE /v1/jobs/{jobId}
```

### 6.4 Xuất SVG

SVG phải chứa:

- Canvas đúng kích thước document.
- Tọa độ không bị scale sai.
- Cubic command `C`.
- Compound paths.
- `fill-rule="evenodd"` cho lỗ.
- Metadata: model, offset, quality score và ảnh nguồn hash.

Không nên quảng cáo rằng người dùng chỉ cần mở SVG để có native editable path trong Photoshop. Quy trình đúng là:

1. Plugin tạo native PathItem ngay trong PSD.
2. SVG là bản sao trao đổi với Illustrator/web.
3. Khi cần nhập lại SVG, plugin parse SVG và tái tạo PathItem bằng UXP.

---

## 7. Giao diện plugin

### 7.1 Panel chính

```text
┌──────────────────────────────────┐
│ AI AUTO PATH                     │
├──────────────────────────────────┤
│ Mode: Auto / Click / Box / Select│
│ Preset: Product                  │
│ Offset: [ 0 px ]                 │
│ Quality: Maximum                 │
│ Anchor: Sparse                   │
│ ☑ Keep holes                     │
│ ☑ Create Photoshop Path          │
│ ☐ Hybrid hair alpha mask         │
│                                  │
│ [Analyze] [Create Path]          │
├──────────────────────────────────┤
│ Quality: 96                      │
│ Anchors: 38                      │
│ Warning: 2 low-confidence areas  │
│ [Review Areas] [Export SVG]      │
└──────────────────────────────────┘
```

### 7.2 Trải nghiệm thao tác

1. Mở ảnh.
2. Chọn chế độ Auto hoặc click vào vật thể.
3. Plugin hiển thị mask preview.
4. Người dùng add/remove prompt nếu cần.
5. Bấm Create Path.
6. Plugin tạo `AUTO_MAIN` trong Paths.
7. Photoshop tự chọn path để người dùng chỉnh anchor bằng Direct Selection/Pen Tool.
8. Bấm Export SVG hoặc Save PSD.

---

## 8. Kiến trúc mã nguồn

```text
auto-path/
├─ plugin-uxp/
│  ├─ manifest.json
│  ├─ src/
│  │  ├─ ui/
│  │  ├─ photoshop/
│  │  │  ├─ imaging.ts
│  │  │  ├─ path-writer.ts
│  │  │  ├─ selection.ts
│  │  │  └─ history.ts
│  │  ├─ api/
│  │  ├─ svg/
│  │  └─ state/
│  └─ tests/
├─ ai-engine/
│  ├─ app/
│  │  ├─ api/
│  │  ├─ models/
│  │  │  ├─ sam2/
│  │  │  ├─ birefnet/
│  │  │  └─ matting/
│  │  ├─ segmentation/
│  │  ├─ boundary/
│  │  ├─ vectorize/
│  │  │  ├─ contours.py
│  │  │  ├─ corners.py
│  │  │  ├─ simplify.py
│  │  │  ├─ bezier_fit.py
│  │  │  ├─ optimize.py
│  │  │  └─ validate.py
│  │  ├─ export/
│  │  └─ jobs/
│  ├─ tests/
│  └─ models/
├─ datasets/
│  ├─ easy/
│  ├─ medium/
│  ├─ hard/
│  └─ ground-truth/
├─ installers/
└─ docs/
```

---

## 9. Công nghệ đề xuất

### Plugin

- UXP Manifest v5.
- TypeScript.
- React nhỏ gọn hoặc vanilla TypeScript + Spectrum UXP.
- Zod cho kiểm tra schema JSON.
- Vitest cho unit test phần thuần TypeScript.

### AI Engine

- Python 3.11.
- FastAPI + Uvicorn.
- PyTorch cho nghiên cứu.
- ONNX Runtime/TensorRT cho bản phát hành.
- OpenCV, NumPy, SciPy, scikit-image.
- Shapely/Clipper cho polygon offset và topology.
- PyTorch3D/DiffVG chỉ cho bước tối ưu tùy chọn.

### Đóng gói

- Plugin: `.ccx` bằng UXP Developer Tool.
- AI Engine Windows: MSI/EXE, chạy background service theo user.
- macOS: signed `.pkg`/app helper.
- Model download riêng để giảm kích thước installer.

---

## 10. Dữ liệu huấn luyện và benchmark

### 10.1 Bộ dữ liệu nội bộ bắt buộc

Tạo tối thiểu 1.000–3.000 ảnh có ground-truth path thủ công:

- 30% product nền đơn giản.
- 20% footwear/bag.
- 15% jewelry/reflective.
- 15% fashion/hair.
- 10% bicycle/machine.
- 10% transparent/shadow.

Ground truth phải lưu:

- Native Photoshop path.
- SVG.
- Rasterized mask.
- Loại ảnh.
- Mức khó.
- Vùng cần alpha mask.
- Thời gian chỉnh tay.

### 10.2 Metric

Không dùng IoU đơn lẻ.

- Boundary F-score ở 1 px, 2 px và 4 px.
- 95th percentile Hausdorff distance.
- Mean signed boundary error.
- Topology accuracy.
- Self-intersection count.
- Anchor count.
- Anchor count so với path thủ công.
- Thời gian chỉnh sửa còn lại.
- Tỉ lệ ảnh đạt chuẩn mà không sửa.

### 10.3 Mục tiêu chấp nhận

#### Easy — sản phẩm nền rõ

- Boundary F1@2px ≥ 0.97.
- Không self-intersection.
- Topology đúng 100% trên bộ test.
- Median chỉnh tay ≤ 20 giây.

#### Medium — nền phức tạp, nhiều lỗ

- Boundary F1@2px ≥ 0.94.
- Median chỉnh tay ≤ 60 giây.
- Anchor count không vượt 1.5 lần path thủ công chuẩn.

#### Hard — tóc, lông, kính, shadow

- Hybrid output bắt buộc khi clipping path không đủ biểu diễn.
- Plugin phải tự đánh dấu vùng confidence thấp.
- Median chỉnh tay ≤ 2–3 phút, thay vì cam kết không cần sửa.

---

## 11. Kế hoạch triển khai

### Giai đoạn 0 — Khảo sát và baseline, 1 tuần

- Chốt phiên bản Photoshop tối thiểu.
- Thu thập 100 ảnh đại diện.
- Tạo 30–50 ground-truth path bằng Pen Tool.
- Đo Auto Path hiện có: thời gian, anchor count, lỗi biên, offset.
- Chốt Definition of Done.

### Giai đoạn 1 — UXP plugin skeleton, 2 tuần

- Panel UI.
- Imaging API đọc preview/full-resolution.
- Local service health check.
- Tạo native PathItem từ JSON mẫu.
- `makeClippingPath`, selection và export SVG.
- Kiểm tra tọa độ với document resize/zoom/high DPI.

**Kết quả:** Chưa có AI nhưng đã tạo/edit path native hoàn chỉnh.

### Giai đoạn 2 — Segmentation MVP, 2 tuần

- Tích hợp SAM 2.1 và BiRefNet.
- Auto/click/box prompt.
- Preview mask.
- Positive/negative correction.
- Job queue và progress.

**Kết quả:** Mask đúng nhưng path còn nhiều điểm.

### Giai đoạn 3 — Vectorization engine, 3 tuần

- Contour hierarchy.
- Corner detection.
- Simplification.
- Schneider cubic fitting.
- Compound paths và holes.
- Offset -3 đến +3 px.
- Self-intersection validation.

**Kết quả:** Path có hình thức gần Pen Tool thủ công.

### Giai đoạn 4 — Maximum quality, 2–3 tuần

- Full-resolution boundary tiles.
- Pixel-guided optimization.
- Anchor prune/merge.
- Confidence heatmap.
- Local regenerate và khóa segment.

### Giai đoạn 5 — Hair/transparency và multi-path, 2 tuần

- Matting model.
- Hybrid path + alpha mask.
- Component grouping.
- Preset fashion/jewelry/bicycle.

### Giai đoạn 6 — QA, packaging và pilot, 2 tuần

- Benchmark 1.000+ ảnh.
- Crash recovery.
- Installer và model manager.
- Offline mode.
- Logging ẩn dữ liệu ảnh.
- Pilot với người dùng clipping path chuyên nghiệp.

**Ước lượng:**

- Nhóm 2–3 người: khoảng 12–15 tuần cho bản production đầu tiên.
- Một lập trình viên toàn thời gian: khoảng 18–24 tuần.

---

## 12. Test plan

### Unit test

- Coordinate transform.
- Winding/compound path.
- SVG parser/writer.
- Bézier evaluation.
- Segment merge/prune.
- Offset và self-intersection.

### Golden image test

Mỗi ảnh test có:

- Ground-truth mask.
- Ground-truth SVG/path.
- Expected topology.
- Max anchor count.
- Max boundary error.

CI rasterize path kết quả rồi so với ground truth.

### Photoshop integration test

- RGB/CMYK/Grayscale.
- 8/16/32-bit document.
- PSD và PSB lớn.
- Layer có transform.
- Document có crop offset.
- Nhiều path đã tồn tại.
- Undo/redo.
- Save/reopen vẫn giữ path.
- Path chỉnh được bằng Direct Selection Tool.

### Stress test

- 10.000 × 10.000 px.
- 100+ lỗ.
- 5.000 anchor input trước prune.
- Engine bị dừng giữa chừng.
- Photoshop đóng document khi job đang chạy.

---

## 13. Rủi ro và biện pháp

| Rủi ro | Biện pháp |
|---|---|
| Mask đẹp nhưng path quá nhiều anchor | Anchor penalty, prune/merge và benchmark với path thủ công |
| Làm tròn corner | Khóa corner trước simplify và fit |
| Sai lỗ/compound path | Contour hierarchy + winding validation + raster round-trip test |
| Tóc/lông không thể biểu diễn bằng path | Hybrid alpha mask |
| SVG mở trong Photoshop không thành path editable | Plugin import SVG và tái tạo native PathItem |
| Sai tọa độ khi preview bị scale | Lưu sourceBounds, level và matrix transform |
| UXP khóa UI khi ghi path | Chỉ chạy thao tác ghi document trong executeAsModal ngắn |
| AI dùng quá nhiều VRAM | Model router, tiled inference, ONNX FP16, CPU fallback |
| Dữ liệu ảnh nhạy cảm | Local-first, localhost only, tự xóa temp, cloud opt-in |
| Kết quả “99–100%” không thực tế | Hiển thị confidence và yêu cầu review vùng khó |

---

## 14. Phạm vi MVP nên giữ

MVP chỉ gồm:

- Windows trước.
- Photoshop 23.3+.
- UXP panel.
- Auto/click/box selection.
- Product và hard-edge object.
- Outer path + holes.
- Offset 0–3 px.
- Native PathItem + clipping path.
- SVG export.
- Chỉnh lại bằng Pen Tool Photoshop.

Chưa làm trong MVP:

- Batch hàng nghìn ảnh.
- Cloud multi-user.
- Video.
- Tự động vector hóa từng sợi tóc.
- Thay thế hoàn toàn người retoucher.

---

## 15. Definition of Done

Sản phẩm được coi là hoàn thành bản đầu khi:

1. Người dùng mở ảnh và tạo path trong tối đa ba thao tác.
2. Path xuất hiện trong bảng Paths, chọn được và chỉnh bằng Pen Tool/Direct Selection.
3. Vật thể có lỗ tạo đúng compound path.
4. Offset 0–3 px đúng theo độ phân giải gốc.
5. SVG rasterize lại khớp với Photoshop path.
6. Không có self-intersection trên bộ test chuẩn.
7. Easy dataset đạt mục tiêu boundary và thời gian chỉnh tay.
8. Ảnh tóc/lông tự chuyển sang hybrid mode thay vì tạo path rác.
9. Save/reopen PSD vẫn giữ path.
10. Plugin hoạt động offline, ảnh không rời khỏi máy mặc định.

---

## 16. Thứ tự ưu tiên kỹ thuật

1. **Native Photoshop path đúng và chỉnh được.**
2. **Topology đúng: lỗ, nhiều vật thể, compound path.**
3. **Ít anchor, curve tự nhiên như Pen Tool.**
4. **Biên khớp ảnh ở độ phân giải gốc.**
5. **Human correction nhanh.**
6. Hair/transparency hybrid.
7. Batch và cloud triển khai sau.

---

## 17. Tài liệu tham khảo

1. Adobe UXP Photoshop documentation: https://developer.adobe.com/photoshop/uxp/2022/
2. Adobe PathItems API: https://developer.adobe.com/photoshop/uxp/2022/ps-reference/classes/pathitems/
3. Adobe PathPointInfo API: https://developer.adobe.com/photoshop/uxp/2022/ps-reference/classes/pathpointinfo/
4. Adobe PathItem API: https://developer.adobe.com/photoshop/uxp/2022/ps-reference/classes/pathitem/
5. Adobe Imaging API: https://developer.adobe.com/photoshop/uxp/2022/ps-reference/media/imaging/
6. Adobe executeAsModal: https://developer.adobe.com/photoshop/uxp/2022/ps-reference/media/executeasmodal/
7. Adobe UXP Manifest v5: https://developer.adobe.com/photoshop/uxp/2022/guides/uxp-guide/uxp-misc/manifest-v5/
8. Adobe plugin samples: https://github.com/AdobeDocs/uxp-photoshop-plugin-samples
9. Adobe Exchange Auto Path: https://exchange.adobe.com/apps/cc/cec9a1eb/auto-path
10. Adobe Exchange Auto Path Select: https://exchange.adobe.com/apps/cc/af8c5993/auto-path-select
11. Auto Path documentation: https://shadowsplitter.com/clipping-path-provider/
12. Meta SAM 2: https://github.com/facebookresearch/sam2
13. BiRefNet: https://github.com/ZhengPeng7/BiRefNet
14. HQ-SAM paper: https://arxiv.org/abs/2306.01567
15. Matting Anything paper: https://arxiv.org/abs/2306.05399
16. Matte Anything paper: https://arxiv.org/abs/2306.04121
17. Schneider cubic Bézier fitting: https://www.realtimerendering.com/resources/GraphicsGems/gems/FitCurves.c
18. DiffVG: https://github.com/BachiLi/diffvg
19. VTracer baseline: https://github.com/visioncortex/vtracer
