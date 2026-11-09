import unittest
from types import SimpleNamespace


class OptimizerStateTests(unittest.TestCase):
    def test_restored_paged_metadata_is_removed_without_changing_moments(self):
        import torch
        from lifemate.optimizer_state import normalize_restored_bnb_state
        parameter = torch.nn.Parameter(torch.zeros(4))
        first = torch.tensor([0, 127, 128, 255], dtype=torch.uint8)
        second = torch.tensor([.125, .25, .5, 1.0])
        for value in (first, second):
            value.is_paged = True
            value.page_deviceid = 1
        qmap = torch.linspace(-1, 1, 256)
        state = {"state1": first, "state2": second, "qmap1": qmap, "step": 2}
        optimizer = SimpleNamespace(is_paged=False, state={parameter: state})
        wrapped = SimpleNamespace(optimizer=optimizer)
        self.assertEqual(normalize_restored_bnb_state(wrapped), 2)
        for key, original in (("state1", first), ("state2", second)):
            torch.testing.assert_close(state[key], original, rtol=0, atol=0)
            self.assertEqual(state[key].dtype, original.dtype)
            self.assertFalse(hasattr(state[key], "is_paged"))
            self.assertFalse(hasattr(state[key], "page_deviceid"))
            self.assertNotEqual(state[key].data_ptr(), original.data_ptr())
        self.assertIs(state["qmap1"], qmap)
        self.assertEqual(state["step"], 2)
        self.assertEqual(normalize_restored_bnb_state(wrapped), 0)

    def test_paged_resume_requires_nonpaged_optimizer(self):
        from lifemate.optimizer_state import normalize_restored_bnb_state
        with self.assertRaisesRegex(ValueError, "adamw_8bit"):
            normalize_restored_bnb_state(SimpleNamespace(is_paged=True))

    def test_standard_torch_optimizer_is_unchanged(self):
        import torch
        from lifemate.optimizer_state import normalize_restored_bnb_state
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))])
        self.assertEqual(normalize_restored_bnb_state(optimizer), 0)


if __name__ == "__main__":
    unittest.main()
