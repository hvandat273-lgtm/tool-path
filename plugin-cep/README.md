# AI Auto Path — Photoshop 2022 (CEP)

Đây là bản tương thích Photoshop 2022 / 23.0. Nó không dùng UXP `PathItems`
(API này chỉ có ở Photoshop 23.3+). Panel CEP xuất ảnh tạm, gửi sang local
SAM2 engine, rồi dùng ExtendScript `PathItem` để tạo native path tên
`AI Auto Path` trong bảng **Paths**.

## Cài đặt

1. Chạy `scripts/install-cep-photoshop2022.ps1` từ thư mục gốc với quyền người dùng hiện tại.
2. Khởi động lại Photoshop, mở **Window → Extensions (Legacy) → AI Auto Path (Photoshop 2022)**.
3. Khởi động engine bằng `ai-engine/scripts/start-sam2-engine.ps1`, sao chép token in ra panel.
4. Mở ảnh. Để kiểm soát chính xác chủ thể, tạo vùng chọn thô trước khi bấm **Tạo AI Path**.

Panel sử dụng `http://127.0.0.1:8766` mặc định. Dữ liệu ảnh chỉ được gửi tới
local engine trên máy này.
