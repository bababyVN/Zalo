# Gói Docker LifeMate

Gói nguồn này dùng adapter Qwen3-4B checkpoint267 đã train đủ1epoch.
Đây là build context, **chưa phải Docker image để nộp**. Image cuối phải được
build, chạy thử offline, xuất bằng docker save và nén thành .tar.gz kèm MD5.

## Build

Chạy trong thư mục gói nguồn, trên Docker Linux đang hoạt động:

```bash
docker build -f docker/Dockerfile -t zac2026-lifemate:v2 .
```

Build cần Internet để cài thư viện và tải các revision model đã cố định trong
docker/model-revisions.json. Inference không tải model, không dùng API ngoài.
Base CUDA13.2 theo Docker Guide; PyTorch2.7.1 CUDA12.8 có hỗ trợ RTX5090.
Không kèm thêm checkpoint base chỉ phục vụ training; weights base Qwen trong
image được sử dụng trực tiếp cùng adapter cho inference.

## Kiểm tra theo BTC

```bash
docker run --rm --gpus '"device=0"' --network none \
  -v /absolute/data:/data:ro -v /absolute/result:/result \
  zac2026-lifemate:v2 /bin/bash /code/predict.sh
```

Mount thư mục chứa private_test/ hoặc public_test/ ở /data. Mỗi mẫu dùng đúng
một ToolEnv từ thư viện do BTC mount. Inference chỉ dùng validate, call,
get_tool_calls, get_state_hash. File /result/submission.jsonl có id, tool_calls,
state_hash và time (milliseconds), theo Docker Guide. File public round từ
Kaggle dùng3 trường gốc theo mô tả public submission.

```bash
docker run --rm --gpus '"device=0"' -p 9777:9777 \
  -v /absolute/data:/data:ro -v /absolute/result:/result \
  zac2026-lifemate:v2 /bin/bash /code/start_jupyter.sh
```

Mở notebook /code/predict_notebook.ipynb, Run All. Token notebook theo hướng dẫn
BTC: zac2026. Notebook xuất /result/jupyter_submission.jsonl với time.
Chạy notebook ở một container mới; không chạy đồng thời với predict.sh.

## Xuất file nộp

```bash
docker save zac2026-lifemate:v2 | gzip > zac2026_lifemate_v2.tar.gz
md5sum zac2026_lifemate_v2.tar.gz > zac2026_lifemate_v2.tar.gz.md5
docker load -i zac2026_lifemate_v2.tar.gz
```

Sau khi kiểm tra load và chạy lại thành công, upload .tar.gz lên Google Drive,
bật Anyone with the link và nộp URL cùng MD5 theo biểu mẫu BTC. Không nộp ZIP
nguồn này thay cho Docker image.

## Các kiểm chứng còn thiếu

Trạng thái build/export được ghi trong docker-export-report.json khi xuất image.
Gói nguồn ZIP không thay thế cho image .tar.gz và báo cáo kiểm tra đó.
Inference mới dùng SDPA; phiên public Kaggle đã chạy trước đó dùng eager.
Chưa đo thời gian trên RTX5090 hoặc A30, chưa xác nhận dưới30giây mỗi mẫu.
Deadline26giây trong code là kiểm soát hợp tác: một lần ASR/generation có thể
vượt deadline trước khi trả quyền điều khiển. Không coi đây là đảm bảo30giây.
Chưa có điểm thi và không cam kết80+. Cần so sánh kết quả notebook/predict và
chốt toàn bộ gói trước deadline16/11/2026 23:59 GMT+7.

Image v2 bổ sung python3-dev cho Triton/NF4 trên GPU. Archive v1 đã gửi trước đó
thiếu Python.h và không nên dùng để nộp. NF4 đã chạy thử trên RTX3070;
JSONL local và phép đo RTX5090 vẫn cần được phân biệt rõ.
