"""Read competition INPUT metadata and train labels, never app state files."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

try:
    from .reference_controller import canonical, compact_catalog
except ImportError:
    from reference_controller import canonical, compact_catalog

SYSTEM = """Bạn là trợ lý LifeMate. Xuất đúng một JSON, không giải thích.
Quyết định: {\"op\":\"call\",\"name\":\"app.tool\",\"arguments\":{...}} hoặc {\"op\":\"done\"}.
Chỉ dùng công cụ đã cài đặt. Không có công cụ phù hợp thì done, không gọi công cụ khác.
Lấy ID từ kết quả công cụ đọc; không đoán ID. Lịch sử đã thực hiện, không chạy lại.
Giải quyết ngày giờ theo current_time và timezone của mẫu, không theo đồng hồ máy.
Dùng thông tin người dùng, lịch sử, hồ sơ và công cụ đọc để điền tham số.
Chỉ hỏi sys.ask_missing_info nếu thực sự còn thiếu thông tin; không hỏi ID có thể tra cứu.
Hoàn thành các việc độc lập có đủ thông tin. Không lặp lại thao tác đã thành công.
Khi hoàn thành hoặc không còn thao tác hợp lệ thì done.
"""


def checked_input(path: Path) -> Path:
    path = Path(path).resolve()
    if any(p.lower().endswith("_environment") for p in path.parts) or path.name == "state.json":
        raise PermissionError("Solution code must not read environment files")
    return path


def read_json(path: Path):
    return json.loads(checked_input(path).read_text(encoding="utf-8-sig"))


def load_items(root: Path, split: str) -> list[dict]:
    path = checked_input(Path(root) / split / f"{split}.jsonl")
    with path.open(encoding="utf-8-sig") as handle:
        items = [json.loads(line) for line in handle if line.strip()]
    ids = [str(item["id"]) for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate sample IDs in {path}")
    return items


def find_data_root(start: Path, max_depth: int = 6) -> Path:
    """Bounded metadata discovery, pruning every environment directory."""
    start = Path(start).resolve()
    if not start.is_dir():
        raise FileNotFoundError(f"Không thấy thư mục dữ liệu: {start}")
    candidates = []
    for current, directories, files in os.walk(start):
        current = Path(current)
        depth = len(current.relative_to(start).parts)
        directories[:] = [d for d in directories if not d.endswith("_environment")
                          and not d.startswith(".") and d not in {"audio", "zaic_tools"}]
        if depth >= max_depth:
            directories[:] = []
        if "train.jsonl" in files and current.name == "train":
            parent = current.parent
            if (parent / "public_test" / "public_test.jsonl").is_file():
                candidates.append(parent)
    if len(candidates) != 1:
        raise ValueError(f"Cần đúng một bộ train/public_test, tìm thấy {len(candidates)} trong {start}")
    return candidates[0]


def catalog_path(root: Path, split: str) -> Path:
    return Path(root) / split / f"{split}_tools_catalog.json"


def extract_text(value) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, dict):
        for key in ("text", "transcript", "audio_text", "content"):
            if isinstance(value.get(key), str):
                return value[key].strip() or None
    return None


def latest_train_text(item: dict) -> str:
    value = item.get("audio_text")
    text = extract_text(value)
    if text:
        return text
    if isinstance(value, list) and value:
        text = extract_text(value[-1])
        if text:
            return text
    if isinstance(value, dict):
        for key in ("current", "latest", item["id"], item.get("audio", "")):
            text = extract_text(value.get(key))
            if text:
                return text
    raise ValueError(f"Chưa hỗ trợ cấu trúc audio_text ở mẫu {item['id']}; không dùng label làm transcript")


def visible_history(item: dict, transcripts: dict | None = None) -> list:
    history = copy.deepcopy(item.get("history", []))
    texts = item.get("audio_text")
    earlier = texts[:-1] if isinstance(texts, list) else []
    user_index = 0
    for turn in history:
        if not isinstance(turn, dict) or turn.get("role") != "user":
            continue
        audio = turn.get("audio")
        if transcripts is not None and audio:
            if str(audio) not in transcripts:
                raise ValueError(f"Thiếu ASR cache lịch sử của {item['id']}: {audio}")
            text = extract_text(transcripts[str(audio)])
        else:
            text = extract_text(turn)
        if not text and transcripts is None and user_index < len(earlier):
            text = extract_text(earlier[user_index])
        if audio and not text:
            raise ValueError(f"Thiếu transcript lịch sử của {item['id']}: chạy bước ASR trước")
        if text:
            turn["content"] = text
            turn.pop("audio", None)
            turn.pop("audio_text", None)
        user_index += 1
    return history


def make_messages(view: dict) -> list[dict]:
    context = copy.deepcopy(view["context"])
    installed = context.get("installed_apps", {})
    context["installed_apps"] = list(installed)
    payload = {"context": context, "history": view.get("history", []),
               "request": view["transcript"], "observations": view.get("observations", [])}
    return [{"role": "system", "content": SYSTEM + "\nTOOLS\n" + view["catalog"]},
            {"role": "user", "content": canonical(payload)}]


def gold_trace(item: dict) -> list[tuple[str, dict, dict]]:
    calls = item["label"]["tool_calls"]
    results = item["label"].get("tool_results", [])
    if len(calls) != len(results):
        raise ValueError(f"tool_calls/tool_results lệch độ dài ở {item['id']}")
    trace = []
    for call, result in zip(calls, results):
        arguments = call["arguments"]
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if isinstance(result, dict) and "result" in result and "ok" not in result:
            result = result["result"]
        if not isinstance(result, dict):
            raise ValueError(f"Cần adapter tool_results cho mẫu {item['id']}")
        trace.append((call["name"], arguments, result))
    return trace


def group_key(item: dict) -> str:
    for container in (item, item.get("context", {})):
        for key in ("conversation_id", "speaker_id", "session_id"):
            if container.get(key) is not None:
                return f"{key}:{container[key]}"
    return "id:" + item["id"]


def partition(items: list[dict], valid_fraction: float = .2) -> tuple[list, list]:
    train, valid = [], []
    for item in items:
        digest = hashlib.sha256(("42:" + group_key(item)).encode()).digest()
        (valid if int.from_bytes(digest[:8], "big") / 2**64 < valid_fraction else train).append(item)
    if not train or not valid:
        raise ValueError("Split train/valid trống; cần nhiều nhóm độc lập hoặc chỉnh seed/tỷ lệ")
    return train, valid


def step_rows(item: dict, tools: dict, transcript: str, history: list) -> list[dict]:
    rows, observations = [], []
    view = {"context": item["context"], "history": history, "transcript": transcript,
            "catalog": compact_catalog(tools, prompt=True), "observations": observations}
    for name, arguments, result in gold_trace(item):
        if name not in tools:
            raise ValueError(f"Gold tool không được phép: {item['id']} {name}")
        rows.append({"messages": make_messages(view), "target": {
            "op": "call", "name": name, "arguments": arguments}})
        observations.append({"name": name, "arguments": arguments, "result": result})
    rows.append({"messages": make_messages(view), "target": {"op": "done"}})
    return rows
