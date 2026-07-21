# AI Auto Path Desktop

Ứng dụng Windows độc lập cho workflow:

1. Khởi chạy local AI Engine từ file `.exe` (hoặc để nút tạo Path tự khởi chạy
   và chờ Engine sẵn sàng).
2. Chọn PNG/JPEG/TIFF/WEBP và gửi ảnh qua API loopback.
3. Theo dõi segmentation + vectorization, xem Bezier Path trực tiếp trên ảnh.
4. Khi job hoàn tất, nút **Import ảnh + Path vào Photoshop** được bật. Photoshop
   sẽ mở đúng ảnh nguồn và tạo native Path tên `AI Auto Path`.

## Chạy từ source

```powershell
cd ai-engine
.\.venv\Scripts\python.exe ..\desktop-app\app.py
```

Engine có thể chạy từ source bằng `python engine_entry.py --port 8766 --token <token>`;
giao diện sản phẩm dùng file `AI-Auto-Path-Engine.exe` tạo bởi script build bên dưới.

## Tạo EXE

Từ thư mục gốc repository:

```powershell
.\scripts\build-desktop-exe.ps1
```

Output nằm trong `dist\AI-Auto-Path`. Build tạo hai tiến trình riêng:

- `AI-Auto-Path.exe`: giao diện desktop.
- `AI-Auto-Path-Engine.exe`: backend API mà giao diện khởi chạy/dừng.

SAM2/BiRefNet vẫn lấy cấu hình checkpoint từ các biến môi trường hiện có. Build
mặc định với `.venv` hỗ trợ OpenCV fallback và không đóng gói checkpoint vào
EXE. Để tạo bản production có SAM2/BiRefNet, build trực tiếp từ environment đó:

```powershell
.\scripts\build-desktop-exe.ps1 -Python .\ai-engine\.venv-sam2\Scripts\python.exe
```

Script tự phát hiện và đóng gói runtime SAM2/PyTorch/Transformers; checkpoint
vẫn nằm ngoài EXE và được chỉ định bằng các biến môi trường như trước.
