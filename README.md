# LifeMate: Kaggle training

Code cho Zalo AI Challenge 2026 LifeMate. Không chứa dữ liệu thi, API key hay model weights.
Dữ liệu thi chỉ được lưu trong Kaggle dataset **private** theo README của ban tổ chức.

## Những gì đã kiểm tra

- Đọc thành công 1.545 mẫu train và 634 mẫu public input.
- Chuyển nhãn train thành dữ liệu next-action: 4.262 dòng train, 1.091 dòng validation.
- Chỉ truy cập state qua ToolEnv; code agent không đọc `state.json`.
- Unit tests cho kiểm tra schema, grounding, log, lặp thao tác, deadline và tạo đúng một ToolEnv.
- Script Kaggle tự chứa mã nguồn, không cần token GitHub để clone private repo.

Đây là baseline. Chưa có điểm leaderboard hay benchmark A30; deadline của Hugging Face generation
là cooperative. Cần kiểm tra lại chất lượng hỏi thiếu thông tin và coverage của result-ID adapters.

## Chạy trên Kaggle

1. Gắn hai dataset private `huyle234/lifemate-train-public-test` và
   `huyle234/lifemate-train-asr-cache` vào Inputs.
2. Import notebook có sẵn tại `notebooks/lifemate_kaggle.ipynb`, hoặc tạo lại
   `build/kaggle/lifemate_kaggle.ipynb` bằng lệnh dưới.
3. Bật Internet cho bước cài thư viện/tải weights, chọn GPU T4 ×2.
4. Run All. Cấu hình dưới train Qwen3 4B QLoRA, rank16 trên các linear layer,
   1 epoch, global batch16. Bộ dữ liệu hiện tại tương ứng 267 optimizer steps.

```bash
python tools/build_kaggle.py --isolated-torch --mode train --backend peft --profile 16gb \
  --gpus 2 --grad-accum 8 --seq-length 6144 --max-steps -1 --epochs 1 \
  --time-budget-hours 7.5 --asr-views --reuse-inputs --attention xformers
```

Đầu ra nằm tại `/kaggle/working/lifemate/`:

```text
adapter/                      adapter và checkpoint
prepared/                     dữ liệu next-action từ train
prepared/result_exports.json  ID paths học từ tool_results của train
result/submission.jsonl       634 dòng nếu không đặt --limit-predict
result/submission.diagnostics.jsonl
packages.txt
```

Bootstrap tạo môi trường riêng ở `/tmp`, ghim torch2.7.1/CUDA12.6 và xformers.
Attention causal tiết kiệm bộ nhớ và loss chỉ trên token assistant giữ nguyên
schema/lịch sử. Preflight hiện đo được độ dài lớn nhất 5.545 token trên train.

Lượt kiểm tra2 bước ban đầu giữ lịch learning rate của2 epoch (534 bước),
loss cuối1,1684 và VRAM đỉnh5,76GiB. Bước thứ hai mất khoảng270s; do đó
cấu hình chính chuyển sang1 epoch (267 bước), ước tính20–23h trên2 T4.
Đây là ước tính từ lượt ngắn, cần cập nhật khi có thêm bước train thực tế.
Khi resume checkpoint2, optimizer/RNG được nạp lại và lịch cosine/warmup
được tính theo mục tiêu mới267 bước; không khởi tạo lại adapter.

Optimizer dùng `adamw_8bit` không paging. Checkpoint từ optimizer paging có thể
giữ thuộc tính `is_paged/page_deviceid` dù dữ liệu nạp lại nằm ở vùng nhớ thông thường.
Hook resume chuyển đúng các buffer đó sang vùng nhớ GPU mới, giữ nguyên giá trị,
kiểu dữ liệu, step, các moment và RNG. Checkpoint2 thực tế có216 buffer như vậy;
27 kiểm thử CPU đã đạt, bao gồm đối chiếu các moment trước/sau khi chuyển.
Lượt resume Budget04 đã COMPLETE ở checkpoint4: loss bước cuối0,9532,
VRAM đỉnh6,27GiB trên2 T4. Lượt dài tiếp tục từ checkpoint4.

Theo dõi `LIVE_METRICS.loss` theo từng bước và `session_steps_per_second`.
Các số tổng hợp `train_loss/train_steps_per_second` mặc định của Trainer khi
dừng sớm/resume dùng bộ đếm khác; không dùng chúng để tính ETA của phiên.

Muốn kiểm tra2 bước mà giữ lịch learning rate của cả lượt train:

```python
ARGS += ['--stop-after-step', '2']
```

`--stop-after-step` là bước global: từ checkpoint2, dùng4 để kiểm tra thêm2 bước.

Nếu preflight báo prompt dài hơn giới hạn, không bỏ mẫu hoặc cắt schema. Tăng `--seq-length`
theo VRAM thực tế hoặc dùng model nhỏ hơn. Script cố ý dừng để tránh train sai.
Tải weights chỉ xảy ra ở setup; ASR/LLM chạy trong môi trường Kaggle,
không gọi dịch vụ suy luận bên ngoài.
ASR public được dùng cho prediction, tuyệt đối không nhập vào dữ liệu train/tuning.
Train ASR có thể đọc từ Inputs; ASR public luôn ghi vào Working để không ghi lên
dataset cache chỉ đọc. Để dự đoán sau khi train, gắn output cuối và outputBudget02
(chứa base weights), chạy `--mode predict --reuse-inputs --gpus 1`.
Có thể chỉ định trực tiếp `--model-dir`, `--adapter-dir` và `--exports`.

Kaggle2 T4 có thể chạy `--mode predict --reuse-inputs --gpus 2`: chia các mẫu
thành2 nhóm độc lập, mỗi nhóm dùng cùng weights trên một GPU. Mỗi mẫu vẫn tạo
đúng một ToolEnv; kết quả được ghép về thứ tự gốc và kiểm tra thiếu/trùng ID.
Một worker lỗi sẽ dừng worker còn lại và giữ các shard để kiểm tra.
Đích triển khai A30 dùng `--gpus 1`, một bản model; đây không phải ensemble.
Phần điều phối đã qua kiểm thử CPU, chạy GPU thực tế sau khi train còn chờ xác minh.
Notebook dự đoán riêng: `notebooks/predict_kaggle.ipynb` (bản script:
`notebooks/predict_kaggle.py`). Gắn output train đã COMPLETE với checkpoint cuối,
outputBudget02 chứa base weights, cùng dataset private. Notebook đặt sẵn
`--mode predict --gpus 2 --reuse-inputs --limit-predict 0` để xử lý toàn bộ public.
Trước khi chạy lượt cuối, xác minh checkpoint267 và quota còn lại.

Phiên train dừng có lưu optimizer/RNG checkpoint khi hết ngân sách phiên.
Để tiếp tục, gắn output của phiên **COMPLETE** làm Input, giữ `--reuse-inputs`
và bỏ `--stop-after-step`. Output của phiên ERROR không gắn được làm kernel source.
Model weights, ASR và checkpoint được tìm lại trong Inputs; dữ liệu không bị cắt.

Script điều phối hữu hạn dưới chạy trên máy quản lý, chỉ khởi chạy train trên Kaggle:

```powershell
.\.venv\Scripts\python.exe -u tools/run_kaggle_budget.py `
  --start-kernel huyle234/lifemate-qwen3-budget-04 --next-run 5 `
  --model-source huyle234/lifemate-qwen3-budget-02 --epochs 1 --quota-rate 1.05
```

Nó chỉ nối phiên sau khi đã tải và kiểm tra trainer state/checkpoint, không chạy song song
nhiều phiên. Mỗi phiên hard timeout tối đa8h; kiểm tra quota trước lần tiếp theo,
dành ít nhất1h dự phòng và tính bảo thủ2 GPU-hours cho mỗi giờ chạy.
Mặc định `--quota-rate 2` vẫn bảo thủ. Tài khoản hiện tại đã đo được phiên2 T4
tiêu thụ khoảng1 giờ quota/giờ chạy; `--quota-rate 1.05` thêm5% dự phòng theo
đơn vị quota thực tế. Mỗi lần nối phiên vẫn đọc lại quota từ Kaggle.
Tiến độ lưu trong `.publish/kaggle-budget/controller-state.json` (không commit).
Tổng hợp các log đã ghi bằng `python tools/report_kaggle.py <log1> <log2>
--output runs/kaggle/progress-report.json`. Công cụ đọc được cả log follow và
JSON snapshot, báo validation là `null` khi chưa có; trạng thái RUNNING và
checkpoint cuối vẫn phải xác minh riêng qua Kaggle.
Máy quản lý chỉ theo dõi/nối phiên, không train GPU local; cần giữ máy bật để tự nối phiên.
Hết1 epoch thì dừng, không cố sử dụng hết30h. Các chỉ số loss chưa phải điểm thực thi
hay độ chính xác trạng thái cuối của cuộc thi.

## Chạy local trên RTX 3070

Train local đã dừng theo yêu cầu người dùng; checkpoint50 vẫn được giữ trong
`runs/local/adapter-live`. Các lệnh sau chỉ để tham khảo, không tự chạy lại local.

Môi trường Python riêng `.venv`; không thay Python hệ thống. Nếu nhiều ứng dụng khác đang chiếm VRAM,
dùng `Qwen/Qwen2.5-1.5B-Instruct` và profile 8gb thay cho model 4B của Kaggle.
Loss PEFT chỉ tạo logits cho token assistant được chấm, có cùng mục tiêu cross entropy,
giảm đáng kể bộ nhớ so với tạo logits cho toàn bộ prompt dài.

```powershell
python -m venv .venv
$env:PIP_CACHE_DIR = "$PWD\.tools\pip-cache"
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements-kaggle.txt
.\.venv\Scripts\python.exe kaggle_pipeline.py --mode train `
  --data-root "C:\Users\Admin\Downloads\train+public_test" `
  --work-dir "C:\Users\Admin\Desktop\zalo\runs\local" `
  --model Qwen/Qwen2.5-1.5B-Instruct --backend peft --profile 8gb `
  --seq-length 6144 --max-steps 100 --grad-accum 8
```

Preflight tính độ dài tất cả dòng trước khi train. Checkpoint lưu mỗi 25 steps;
resume bằng `--resume <đường-dẫn-checkpoint>`. Tăng max-steps khi resume để học tiếp.
Với `--max-steps -1`, script dùng số epochs (`--epochs`, mặc định 2).

## Tải data lên Kaggle

Cài Kaggle CLI vào môi trường riêng rồi đăng nhập theo hướng dẫn của CLI.
Không gửi mật khẩu hoặc token vào chat, không commit file xác thực vào repo.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-publish.txt
.\.venv\Scripts\python.exe tools/kaggle_cli.py auth login
.\.venv\Scripts\python.exe tools/publish_kaggle.py `
  --data-root "C:\Users\Admin\Downloads\train+public_test" `
  --archive "C:\Users\Admin\Downloads\train+public_test.zip" `
  --owner huyle234 --upload
```

Không truyền `--public`. Nếu dataset đã tồn tại, dùng thêm `--new-version`.
Mặc định **không** khởi chạy GPU Kaggle; `--push-kernel` mới upload và bắt đầu một run Kaggle.
Notebook có thể import thủ công mà không dùng tùy chọn đó.
Đóng gói/upload/extract archive là thao tác lưu trữ dữ liệu; code suy luận không phân tích state files.

Trên máy đang làm việc có thể chạy `login_kaggle.cmd` để đăng nhập và lưu credentials
trong `.publish/kaggle-auth` đã được gitignore. Không gửi verification code/token vào chat.

## Kiểm thử và phương án chi tiết

`tools/evaluate_train_agent.py` là công cụ đánh giá **chỉ dành cho train**.
Scorer dùng `get_state()` trước khi gọi agent để ghép nhãn `final_state` và
kiểm tra hash; dữ liệu state và label không được đưa vào policy. Agent vẫn
chỉ dùng validate/call/get_tool_calls/get_state_hash. Không dùng công cụ đánh
giá này cho public_test/private_test. Hash/strict-trace trên holdout là chẩn
đoán, không thay thế điểm chấm BTC hoặc phép đo RTX5090.

Code hiện tại đã sửa ASR-history augmentation và học ID-path từ lịch sử có
tool result thành công. Để reproduce riêng checkpoint267 cũ, dùng source tại
commit6742bde (lịch sử train còn dùng transcript chuẩn). Phiên sửa tiếp dùng
`--initial-adapter` để tải LoRA trainable với optimizer mới; `--resume` dành
cho checkpoint có optimizer/RNG của cùng phiên. Hai chế độ không dùng chung.

Phiên sửa chỉ chạy trên Kaggle có thể đóng gói bằng
`python tools/build_kaggle_repair.py --output build/kaggle-repair` rồi đẩy bằng
`python tools/kaggle_cli.py kernels push -p build/kaggle-repair`. Đây là thao tác
khởi chạy GPU Kaggle, không chạy model local. Phiên private gắn checkpoint267,
base weights và hai dataset đã có; đo baseline với ASR trên64episode holdout,
warm-start optimizer mới với dữ liệu đã sửa, giới hạn75bước hoặc4giờ train,
rồi đo candidate trên cùng64episode. Hai điều kiện dùng cùng ID-path đã sửa.
Kết quả nằm trong `repair/comparison.json`; checkpoint và nhật ký cũng được lưu.
Phiên này không tạo dự đoán public hay tự nộp bài lên leaderboard.

Đánh giá theo episode dùng đúng holdout seed42 đã tách khi train (342 episode).
Trên Kaggle, gắn kernel checkpoint đã COMPLETE, kernel base weights và hai dataset
private, sau đó dùng các đối số sau cho `kaggle_pipeline.py`:

```bash
python kaggle_pipeline.py --mode predict --reuse-inputs --gpus 2 \
  --predict-split train --holdout-size 64
```

Lệnh tạo tập chẩn đoán phân tầng 64 episode trong thư mục `evaluation`, rồi ghi
`result/holdout.jsonl` và chẩn đoán riêng. Có thể dùng `--holdout-size 342` để chạy
toàn bộ holdout, hoặc `--predict-ids /path/to/validation_ids.json`. Script từ chối
ID trùng, ID không tồn tại và mẫu thuộc tập train. Mặc định vẫn predict public_test.
Các kết quả này chưa phải điểm thi: cần scorer đã xác minh để chấm trạng thái cuối.
Loss validation không quy đổi thành điểm /100; mục tiêu 80+ chưa được chứng minh.

```bash
python -m unittest discover -s lifemate -p 'test_*.py' -v
python -m compileall -q lifemate tools kaggle_pipeline.py
python lifemate/budget_audit.py
python kaggle_pipeline.py --mode check --data-root /path/to/train+public_test
```

`lifemate/PROPOSAL.md` giải thích kiến trúc, ngân sách tham số, augmentation và giới hạn runtime.
