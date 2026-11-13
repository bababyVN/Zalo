# Training Code & Data - LifeMate

## Phương pháp đã chạy

ASR frozen: openai/whisper-large-v3-turbo,808878080tham số. LLM:
Qwen/Qwen3-4B-Instruct-2507,4022468096tham số; LoRA rank16 toàn bộ7 loại
projection,33030144tham số. Tổng hệ thống4864376320(<6B); LLM+adapter
4055498240(<5B). Context giới hạn16384token, greedy decoding, seed42.
Các số này được audit từ config và adapter, không tính trùng tied weights.

Train1545episode, chia cố định seed42 thành1203train/342validation. Có4262
dòng quyết định train và1091validation. Một epoch267optimizersteps, NF4QLoRA,
2TeslaT4 DDP, microbatch1/GPU, gradient accumulation8, sequence6144,
adamw_8bit không paged. Checkpoint cuối267,epoch1.0. Train GPU quota26.19h.
ASR views thay50% transcript/history bằng frozen ASR đã cache, không tạo thêm
nhãn test. Có các góc nhìn out-of-scope từ dữ liệu train. Không dùng dữ liệu
tổng hợp từ mô hình ngoài, không fine-tune ASR trong phiên này.

Chuẩn bị dữ liệu bằng tools/prepare_data và module lifemate.prepare_data.
Agent chỉ nhận yêu cầu, context, lịch sử và các tool result đã quan sát;
không nhận label hoặc final_state. Chỉ dùng tool đã cài, schema-constrained
JSON, ID từ kết quả đọc và luôn giữ mọi call trong env.get_tool_calls().

## Dữ liệu để reproduce

Thư mục data/train/ có train.jsonl và train_tools_catalog.json do BTC cấp;
data/train_asr.json là transcript frozen5036audio train/history đã dùng.
Đủ để tạo lại SFT examples mà không tải audio hoặc đọc state.json. Không có
public/private labels, app environment, credentials hoặc optimizer trong image.
Data thuộc BTC; chỉ phục vụ kiểm chứng giải pháp, không phân phối lại riêng.

Bản gốc để BTC đối chiếu:
https://www.kaggle.com/datasets/huyle234/lifemate-train-public-test
https://www.kaggle.com/datasets/huyle234/lifemate-train-asr-cache
Đây là dataset private. Không đổi dữ liệu nguồn sau deadline; hash của các
file thực tế được cố định trong build-manifest.json ở root gói nguồn.

## Chạy lại training

Dùng Linux,2GPU T4 với môi trường torch2.7.1cu126,xformers0.0.31.post1 và
requirements-kaggle.txt. Base model revision được cố định trong
docker/model-revisions.json ở root gói. Download base lúc training là hợp lệ;
inference chỉ dùng weights có sẵn trong image.

```bash
python3 -m lifemate.prepare_data --root training_code/data \
  --output /tmp/lifemate_prepared --asr-cache training_code/data/train_asr.json
python3 -m torch.distributed.run --standalone --nproc_per_node=2 \
  -m lifemate.train_lora --backend peft --profile 16gb --seq-length 6144 \
  --model /models/llm --train /tmp/lifemate_prepared/train_steps.jsonl \
  --valid /tmp/lifemate_prepared/valid_steps.jsonl --output /tmp/reproduced_adapter \
  --max-steps -1 --epochs 1 --grad-accum 8 --save-steps 25 \
  --logging-steps 1 --attention xformers --optim adamw_8bit
```

Chạy từ /code; lifemate và tools bản đầy đủ cũng nằm trong training_code/.
Không cần tiếp tục các phiên budget04-08 để reproduce từ đầu. Các phiên đó
chỉ chia thời gian Kaggle và giữ optimizer/RNG khi resume. Validation loss
bước200 là0.06944328546524048 trên128decisionrows, không phải điểm thi.
Chưa kiểm chứng reproduce hoàn chỉnh hoặc độ trễ RTX5090. Không cam kết80+.
