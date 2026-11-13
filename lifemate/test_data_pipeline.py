import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lifemate.data import checked_input, find_data_root, step_rows, visible_history
from lifemate.prepare_data import learn_exports
from tools.build_kaggle import build
from tools.materialize_data import materialize


class DataTests(unittest.TestCase):
    def test_export_paths_include_successful_history_created_objects(self):
        catalog = {'apps': [{'id': 'orders', 'tools': [
            {'name': 'orders.create', 'kind': 'write', 'parameters': {'properties': {}}},
            {'name': 'orders.cancel', 'kind': 'write', 'parameters': {'properties': {
                'order_id': {'type': 'string', 'x-ref': 'orders.orders'}}}}]}]}
        item = {'id': 'fixture', 'history': [{'role': 'assistant',
            'tool_calls': [{'name': 'orders.create', 'arguments': {}}],
            'tool_results': [{'result': {'ok': True, 'item': {'id': 'OBSERVED_HISTORY_ID'}}}]}],
            'label': {'tool_calls': [{'name': 'orders.cancel', 'arguments': {'order_id': 'OBSERVED_HISTORY_ID'}}],
                'tool_results': [{'ok': True}]}}
        exports, _ = learn_exports([item], catalog)
        self.assertEqual(exports['orders.create']['orders.orders'], 'item.id')

    def test_app_state_file_reads_are_denied(self):
        with self.assertRaises(PermissionError):
            checked_input(Path("train/train_environment/fixture/state.json"))

    def test_rows_never_expose_future_results(self):
        item = {"id": "fixture", "context": {"installed_apps": {}}, "history": [], "label": {
            "tool_calls": [{"name": "x.list", "arguments": {}},
                           {"name": "x.update", "arguments": {"id": "OBSERVED_ID"}}],
            "tool_results": [{"ok": True, "items": [{"id": "OBSERVED_ID"}]},
                             {"ok": True, "marker": "FUTURE_RESULT"}]}}
        specs = {"x.list": {"kind": "read", "parameters": {}},
                 "x.update": {"kind": "write", "parameters": {}}}
        rows = step_rows(item, specs, "fixture request", [])
        self.assertNotIn("OBSERVED_ID", json.dumps(rows[0]["messages"]))
        self.assertIn("OBSERVED_ID", json.dumps(rows[1]["messages"]))
        self.assertNotIn("FUTURE_RESULT", json.dumps(rows[1]["messages"]))
        self.assertEqual(rows[-1]["target"], {"op": "done"})

    def test_history_user_audio_is_replaced_by_its_train_transcript(self):
        item = {"id": "fixture", "history": [{"role": "user", "audio": "a.wav", "audio_text": "chào"}]}
        result = visible_history(item)
        self.assertEqual(result[0]["content"], "chào")
        self.assertNotIn("audio", result[0])

    def test_explicit_asr_cache_overrides_gold_history_and_never_falls_back(self):
        item = {'id': 'fixture', 'history': [{'role': 'user', 'audio': 'a.wav',
                'audio_text': 'CLEAN_GOLD_HISTORY'}]}
        result = visible_history(item, {'a.wav': 'NOISY_ASR_HISTORY'})
        self.assertEqual(result[0]['content'], 'NOISY_ASR_HISTORY')
        self.assertNotIn('CLEAN_GOLD_HISTORY', json.dumps(result))
        self.assertEqual(item['history'][0]['audio_text'], 'CLEAN_GOLD_HISTORY')
        with self.assertRaises(ValueError):
            visible_history(item, {})

    def test_code_bundle_contains_only_allowlisted_source(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            out = build(root, Path(tmp))
            manifest = json.loads((out / "source_manifest.json").read_text())
            self.assertTrue(manifest["files"])
            self.assertFalse(any("environment" in p or p.endswith((".wav", ".jsonl")) for p in manifest["files"]))
            compile((out / "run_kaggle.py").read_text(), "run_kaggle.py", "exec")
            nb = json.loads((out / "lifemate_kaggle.ipynb").read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)

    def test_storage_setup_rejects_archive_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp)/"bad.zip"
            with zipfile.ZipFile(archive, "w") as handle:
                handle.writestr("../outside.txt", "fixture")
            with self.assertRaises(ValueError):
                materialize(archive, Path(tmp)/"inside")


class LossTests(unittest.TestCase):
    def test_patched_model_forward_matches_standard_qwen_loss(self):
        try:
            import torch
            from transformers import Qwen2Config, Qwen2ForCausalLM
            from peft import LoraConfig, get_peft_model
        except ImportError:
            self.skipTest("Training dependencies are unavailable")
        from lifemate.loss import install_assistant_forward
        torch.manual_seed(42)
        base = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16,
            intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, attention_dropout=0))
        model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4,
            target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
        ids = torch.tensor([[1,2,3,4,5,6]])
        labels = torch.tensor([[-100,-100,-100,4,5,6]])
        expected = model(input_ids=ids, labels=labels).loss
        expected.backward()
        gradients = {n: p.grad.clone() for n,p in model.named_parameters() if p.grad is not None}
        model.zero_grad()
        install_assistant_forward(model, torch.float32)
        actual = model(input_ids=ids, labels=labels)["loss"]
        actual.backward()
        torch.testing.assert_close(actual, expected)
        for name, parameter in model.named_parameters():
            if name in gradients:
                torch.testing.assert_close(parameter.grad, gradients[name])

    def test_assistant_only_loss_and_gradient_equal_full_logits(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed in this Python environment")
        from lifemate.loss import assistant_causal_loss
        torch.manual_seed(42)
        head = torch.nn.Linear(5, 13, bias=False)
        head.weight.requires_grad_(False)
        hidden_a = torch.randn(2, 7, 5, requires_grad=True)
        hidden_b = hidden_a.detach().clone().requires_grad_(True)
        labels = torch.tensor([[-100,-100,-100,-100,2,3,4],[-100,-100,1,2,3,4,5]])
        expected = torch.nn.functional.cross_entropy(head(hidden_a[:,:-1]).reshape(-1,13),
                                                     labels[:,1:].reshape(-1), ignore_index=-100)
        actual = assistant_causal_loss(hidden_b, labels, head, chunk_size=2)
        expected.backward()
        actual.backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(hidden_b.grad, hidden_a.grad)


if __name__ == "__main__":
    unittest.main()
