# Chế độ Maximum / chất lượng Pen Tool

Chế độ `maximum` dành cho clipping path vật thể có biên cứng. Pipeline hiện tại
không dùng mask nhị phân của SAM2 làm đường biên cuối cùng. SAM 2.1 Large chọn
**đúng vật thể/ROI**, còn BiRefNet_HR tạo **alpha mềm float32 ở độ phân giải ảnh
gốc** để định vị biên dưới mức một pixel.

Không thể cam kết “chính xác tuyệt đối” trên JPEG bị nhòe, out nét, ringing hoặc
biên bán trong suốt: ảnh đó không còn một vị trí biên duy nhất có thể suy ra từ
pixel. Các chỉ số bên dưới đo độ khớp với alpha mà hệ thống đã suy luận, không
phải ground truth vô hình. Với lông, tóc, kính và vải bán trong suốt, nên giữ
alpha matte; clipping path chỉ là xấp xỉ biên cứng.

## Pipeline đã triển khai

1. **SAM 2.1 `hiera_large` chọn ngữ nghĩa.** Click foreground/background hoặc
   box quyết định chiếc xe/vật thể nào cần lấy. Mask SAM2 chỉ tạo semantic
   envelope; các lỗ nằm trong vòng ngoài vẫn được giữ trong ROI để BiRefNet có
   thể phục hồi nan hoa và chi tiết rời mảnh.
2. **BiRefNet_HR tạo alpha độ phân giải cao.** Ảnh lớn được chia tile chồng lấn,
   ghép bằng trọng số Hann và trả về `float32 [0,1]` đúng kích thước ảnh gốc.
   SAM2 và alpha được fusion để loại phản hồi ngoài ROI nhưng không threshold
   sớm, không xóa component nhỏ. Bản lưu trung gian là PNG xám 16-bit; `.npy`
   giữ nguyên float32 khi cần chạy lại.
3. **Marching squares tại iso-value `0.5`.** Bộ vector hóa nội suy giao điểm trên
   alpha mềm thay vì chạy `findContours` trên mask 8-bit. Zero-padding, xử lý ô
   mơ hồ, hierarchy và winding chẵn/lẻ bảo toàn chuỗi `add/subtract/add` của
   component và hole.
4. **Bezier theo cách thao tác Pen Tool.** Biên được phát hiện góc ở nhiều thang
   đo rồi fit cubic theo Schneider/Graphics Gems. Góc thật giữ handle độc lập;
   các điểm smooth được ép liên tục tiếp tuyến G1. Hệ thống kiểm tra
   self-intersection, giới hạn/thu ngắn handle khi cần và trong `maximum` không
   âm thầm đổi cả đường cong thành polygon zero-handle.
5. **QA liên tục và topology.** Khoảng cách hai chiều point-to-segment được báo
   bằng `boundaryErrorP95`, `boundaryErrorP99` và `boundaryHausdorff` theo pixel
   tài liệu gốc. `topologyMatch` so component, hole và Euler characteristic của
   path với biên tham chiếu. Với `maximum + normal`, ngưỡng cảnh báo hiện tại là
   P95 `0.35 px`, P99 `0.56 px`, Hausdorff `1.05 px`, và topology phải khớp.
   Một đoạn có Hausdorff cục bộ lớn được refit với tolerance nhỏ hơn.
6. **Ràng buộc host Photoshop 2022.** Thử nghiệm với Photoshop 23 cho thấy một
   subpath 1.000 điểm được chấp nhận nhưng khoảng 1.500 điểm có thể bị từ chối.
   Mặc định hệ thống refit riêng contour quá lớn, tăng tolerance từng bước và
   lấy bản chính xác nhất có tối đa 1.000 anchor/subpath. Riêng profile
   `jp-client-exact` không được global-refit sau QA: giới hạn này là hard gate,
   vì refit toàn contour có thể tái tạo lại các dây cung sai vừa bị QA cục bộ
   loại bỏ.

## Cài môi trường Maximum

Các lệnh sau khớp với layout hiện tại `D:\PS\pluginpath` và model tại
`D:\PS\models`. Chạy trong Windows PowerShell:

```powershell
cd D:\PS\pluginpath\ai-engine

py -3.11 -m venv .venv-sam2
.\.venv-sam2\Scripts\python.exe -m pip install --upgrade pip
.\.venv-sam2\Scripts\python.exe -m pip install -r .\requirements.txt

git clone https://github.com/facebookresearch/sam2.git D:\PS\models\sam2
.\.venv-sam2\Scripts\python.exe -m pip install -e D:\PS\models\sam2
.\.venv-sam2\Scripts\python.exe -m pip install -r .\requirements-birefnet.txt

New-Item -ItemType Directory -Force D:\PS\models\sam2\checkpoints | Out-Null
Invoke-WebRequest `
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt `
  -OutFile D:\PS\models\sam2\checkpoints\sam2.1_hiera_large.pt
```

`BiRefNetAlphaSegmenter` dùng
[`ZhengPeng7/BiRefNet_HR`](https://huggingface.co/ZhengPeng7/BiRefNet_HR) và tải
weight vào Hugging Face cache ở lần chạy đầu. Sau khi cache xong, CLI alpha có
thể thêm `--local-files-only` để cấm tải mạng. SAM2 dùng mã nguồn chính thức tại
[`facebookresearch/sam2`](https://github.com/facebookresearch/sam2).

## Chạy engine cho panel Photoshop

Launcher có sẵn dưới đây khởi động backend **chỉ SAM2** và in token mới:

```powershell
cd D:\PS\pluginpath\ai-engine
powershell -ExecutionPolicy Bypass -File .\scripts\start-sam2-engine.ps1 -Port 8766
```

Để panel dùng pipeline hybrid SAM2 + BiRefNet_HR, khởi động thủ công như sau.
Token trong panel phải đúng bằng `AUTO_PATH_TOKEN`, Engine URL là
`http://127.0.0.1:8766`:

```powershell
cd D:\PS\pluginpath\ai-engine

$env:AUTO_PATH_TOKEN = "thay-bang-token-ngau-nhien-dai"
$env:AUTO_PATH_SEGMENTER = "hybrid"
$env:AUTO_PATH_SAM2_CHECKPOINT = "D:\PS\models\sam2\checkpoints\sam2.1_hiera_large.pt"
$env:AUTO_PATH_SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
$env:AUTO_PATH_DEVICE = "cuda"

$env:AUTO_PATH_BIREFNET_MODEL = "hr"
$env:AUTO_PATH_BIREFNET_DEVICE = "auto"
$env:AUTO_PATH_BIREFNET_PRECISION = "auto"
$env:AUTO_PATH_BIREFNET_MODE = "tile"
$env:AUTO_PATH_BIREFNET_INPUT_SIZE = "1536"
$env:AUTO_PATH_BIREFNET_TILE_SIZE = "1536"
$env:AUTO_PATH_BIREFNET_OVERLAP = "320"
$env:AUTO_PATH_BACKGROUND_SUPPRESSION = "0"
$env:AUTO_PATH_MAX_ANCHORS_PER_SUBPATH = "1000"

.\.venv-sam2\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8766
```

`auto` chọn FP16 khi chạy CUDA và FP32 khi chạy CPU. Nếu CUDA hết VRAM,
BiRefNet tự thử lại trên CPU; giảm tile về `1280` hoặc `1024` nếu cần. Chỉ bind
engine ở `127.0.0.1` vì request chứa pixel tài liệu và token cục bộ.

## Chạy một ảnh ở chất lượng cao nhất

Với GPU 6 GB, runner offline là cách ổn định nhất: nó giải phóng SAM2/CUDA trước
khi nạp BiRefNet. Tọa độ trong `AUTO_PATH_PROMPTS_JSON` là pixel của ảnh gốc;
phải đặt foreground trên đúng vật thể và background ngoài vật thể hoặc trong
lỗ thật cần loại bỏ.

```powershell
cd D:\PS\pluginpath\ai-engine

$env:AUTO_PATH_SEGMENTER = "sam2"
$env:AUTO_PATH_SAM2_CHECKPOINT = "D:\PS\models\sam2\checkpoints\sam2.1_hiera_large.pt"
$env:AUTO_PATH_SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
$env:AUTO_PATH_DEVICE = "cuda"
$env:AUTO_PATH_PROMPTS_JSON = '[{"x":1650,"y":1800,"label":"foreground"},{"x":2050,"y":2900,"label":"foreground"},{"x":1050,"y":4300,"label":"foreground"},{"x":300,"y":300,"label":"background"}]'

$env:AUTO_PATH_USE_BIREFNET = "true"
$env:AUTO_PATH_BIREFNET_MODEL = "hr"
$env:AUTO_PATH_BIREFNET_DEVICE = "auto"
$env:AUTO_PATH_BIREFNET_PRECISION = "auto"
$env:AUTO_PATH_BIREFNET_MODE = "tile"
$env:AUTO_PATH_BIREFNET_INPUT_SIZE = "1536"
$env:AUTO_PATH_BIREFNET_TILE_SIZE = "1536"
$env:AUTO_PATH_BIREFNET_OVERLAP = "320"
$env:AUTO_PATH_BACKGROUND_SUPPRESSION = "0"
$env:AUTO_PATH_KEEP_HOLES = "true"
$env:AUTO_PATH_MIN_COMPONENT_AREA = "48"
$env:AUTO_PATH_RECOVER_THIN_DETAILS = "false"
$env:AUTO_PATH_MAX_ANCHORS_PER_SUBPATH = "1000"

.\.venv-sam2\Scripts\python.exe .\scripts\run_user_image.py `
  "D:\New folder (3)\pexels-brunxs-18491459.jpg" `
  ".\artifacts\bike-maximum-ps2022"
```

Không bật `AUTO_PATH_RECOVER_THIN_DETAILS` trong quy trình này. Bộ high-pass cũ
có thể nhầm highlight, texture và bóng thành nan hoa; alpha HR + semantic ROI là
nguồn biên chính xác hơn.

### Tách bước BiRefNet và tái sử dụng alpha

CLI này xuất cả PNG 16-bit và `.npy` float32:

```powershell
cd D:\PS\pluginpath\ai-engine

.\.venv-sam2\Scripts\python.exe .\scripts\run_birefnet_alpha.py `
  "D:\New folder (3)\pexels-brunxs-18491459.jpg" `
  ".\artifacts\bike-alpha\alpha-16.png" `
  --model hr --device auto --precision auto --mode tile `
  --input-size 1536 --tile-size 1536 --overlap 320 `
  --npy ".\artifacts\bike-alpha\alpha-float32.npy" `
  --cutout ".\artifacts\bike-alpha\cutout.png"
```

Để vector hóa lại mà không chạy BiRefNet lần nữa:

```powershell
$env:AUTO_PATH_USE_BIREFNET = "false"
$env:AUTO_PATH_ALPHA_FILE = "D:\PS\pluginpath\ai-engine\artifacts\bike-alpha\alpha-float32.npy"
.\.venv-sam2\Scripts\python.exe .\scripts\run_user_image.py `
  "D:\New folder (3)\pexels-brunxs-18491459.jpg" `
  ".\artifacts\bike-from-reused-alpha"
```

Có thể tái sử dụng cả semantic mask bằng `AUTO_PATH_REUSE_MASK`; khi đó đặt thêm
`AUTO_PATH_REUSE_CONFIDENCE` và `AUTO_PATH_REUSE_MODEL` để metadata không gây
nhầm lẫn.

## Hai loại artifact Maximum

Không nên dùng một file cho cả kiểm định cực đại và Photoshop 2022:

- **Archival Maximum:** đặt `AUTO_PATH_MAX_ANCHORS_PER_SUBPATH=0`. Không áp cap,
  nên giữ được cubic fit/QA tốt nhất và thích hợp làm `path.json`, `path.svg`,
  overlay hoặc dữ liệu so sánh. Một contour có thể vượt 1.000 điểm; file này
  **không được bảo đảm import vào Photoshop 2022**.
- **PS2022 host-constrained:** đặt giá trị mặc định `1000`. Contour quá lớn được
  adaptive-refit tới bản dày nhất mà host chấp nhận. Đây là file phải dùng để
  import, dù P99/Hausdorff có thể cao hơn bản archival.

Ví dụ tạo hai bản từ cùng alpha/mask đã cache:

```powershell
cd D:\PS\pluginpath\ai-engine
$env:AUTO_PATH_REUSE_MASK = ".\artifacts\bike-maximum-ps2022\mask-sam2.png"
$env:AUTO_PATH_ALPHA_FILE = ".\artifacts\bike-maximum-ps2022\alpha-fused-16.png"
$env:AUTO_PATH_REUSE_CONFIDENCE = "0.7859"
$env:AUTO_PATH_REUSE_MODEL = "sam2.1-hiera-large+birefnet-hr-cached"

$env:AUTO_PATH_MAX_ANCHORS_PER_SUBPATH = "0"
.\.venv-sam2\Scripts\python.exe .\scripts\run_user_image.py `
  "D:\New folder (3)\pexels-brunxs-18491459.jpg" `
  ".\artifacts\bike-maximum-archival"

$env:AUTO_PATH_MAX_ANCHORS_PER_SUBPATH = "1000"
.\.venv-sam2\Scripts\python.exe .\scripts\run_user_image.py `
  "D:\New folder (3)\pexels-brunxs-18491459.jpg" `
  ".\artifacts\bike-maximum-ps2022-final"
```

Mỗi thư mục có `path.json`, `path.svg`, `path-overlay.png`, `mask.png`, cutout,
alpha 16-bit và `summary.json`. Chỉ chấp nhận tự động khi `topologyMatch=true`
và các metric nằm trong ngưỡng của công việc; warning không nên bị bỏ qua.

## Import bản host-constrained vào Photoshop 2022

Mở đúng ảnh nguồn trong Photoshop, để nó là active document, rồi chạy:

```powershell
cd D:\PS\pluginpath
powershell -ExecutionPolicy Bypass -File .\scripts\apply-path-to-photoshop.ps1 `
  -PathJson ".\ai-engine\artifacts\bike-maximum-ps2022-final\path.json" `
  -ExpectedDocument "pexels-brunxs-18491459.jpg"
```

Bridge từ chối import nếu kích thước `path.json` khác active document. Khi
thành công, panel Paths có path tên **AI Auto Path**; output PowerShell trả về
tên tài liệu, số subpath, tổng anchor, P95 và quality score.

## Biến môi trường quan trọng

| Biến | Ý nghĩa / giá trị nên dùng |
|---|---|
| `AUTO_PATH_SEGMENTER` | `sam2` cho runner tuần tự; `hybrid` cho API SAM2 + BiRefNet. |
| `AUTO_PATH_SAM2_CHECKPOINT` | File `sam2.1_hiera_large.pt`. |
| `AUTO_PATH_SAM2_CONFIG` | `configs/sam2.1/sam2.1_hiera_l.yaml`. |
| `AUTO_PATH_DEVICE` | Thiết bị SAM2: `cuda`, `cpu` hoặc `auto`. |
| `AUTO_PATH_USE_BIREFNET` | `true` để runner tự chạy alpha HR sau SAM2. |
| `AUTO_PATH_ALPHA_FILE` | Alpha `.npy`, PNG 16-bit hoặc 8-bit đã cache; ưu tiên `.npy`. |
| `AUTO_PATH_BIREFNET_MODEL` | `hr`, `dynamic`, hoặc model id/path Hugging Face. |
| `AUTO_PATH_BIREFNET_DEVICE` | `auto`, `cuda`, `cpu`. |
| `AUTO_PATH_BIREFNET_PRECISION` | `auto`, `fp32`, `fp16`, `bf16`. |
| `AUTO_PATH_BIREFNET_MODE` | `tile` khuyến nghị cho ảnh lớn; có `auto`, `resize`, `dynamic`. |
| `AUTO_PATH_BIREFNET_INPUT_SIZE` | Kích thước input model/tile, mặc định runner `1536`. |
| `AUTO_PATH_BIREFNET_TILE_SIZE` | Kích thước tile ảnh gốc, mặc định runner `1536`. |
| `AUTO_PATH_BIREFNET_OVERLAP` | Phần chồng tile, mặc định runner `320`; phải nhỏ hơn tile. |
| `AUTO_PATH_BACKGROUND_SUPPRESSION` | Mức prior màu nền `0..1`; để `0` khi phải giữ nan hoa mảnh. |
| `AUTO_PATH_PROMPTS_JSON` | Danh sách click ở tọa độ ảnh gốc cho runner. |
| `AUTO_PATH_MAX_ANALYSIS_EDGE` | Giới hạn analysis SAM2, mặc định `4096`; alpha HR vẫn có thể vector ở full-res. |
| `AUTO_PATH_KEEP_HOLES` | `true` để xuất subpath subtract. |
| `AUTO_PATH_MIN_COMPONENT_AREA` | Diện tích component nhỏ nhất theo pixel tài liệu, mặc định runner `48`. |
| `AUTO_PATH_MAX_ANCHORS_PER_SUBPATH` | `1000` để import PS2022; `0` cho archival không cap. |
| `AUTO_PATH_REUSE_MASK` | Mask SAM2 đã lưu để bỏ qua inference semantic. |
| `AUTO_PATH_REUSE_CONFIDENCE` | Confidence đi kèm reused mask. |
| `AUTO_PATH_REUSE_MODEL` | Tên model ghi vào metadata khi tái sử dụng mask. |
