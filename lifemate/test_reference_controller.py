import copy
import hashlib
import unittest

from budget_audit import audit
from reference_controller import (
    ASK, Controller, Limits, TokenBudgetExceeded, canonical, compact_catalog, decision_schema, infer, select_tools,
)


def catalog():
    return {"apps": [
        {"id": "smart_home", "tools": [
            {"name": "smart_home.get_status", "kind": "read", "parameters": {
                "type": "object", "properties": {}, "additionalProperties": False}},
            {"name": "smart_home.light_set", "kind": "write", "parameters": {
                "type": "object", "properties": {
                    "device_id": {"type": "string", "x-ref": "smart_home.devices"},
                    "power": {"type": "string", "enum": ["on", "off"]}},
                "required": ["device_id", "power"]}},
        ]},
        {"id": "ride", "tools": [
            {"name": "ride.book", "kind": "write", "parameters": {
                "type": "object", "properties": {
                    "from": {"type": "string"}, "to": {"type": "string"}},
                "required": ["from", "to"]}},
        ]},
        {"id": "sys", "tools": [
            {"name": ASK, "kind": "meta", "parameters": {
                "type": "object", "properties": {
                    "tool_name": {"type": "string"},
                    "params": {"type": "array", "items": {"type": "string"}}},
                "required": ["tool_name", "params"]}},
        ]},
    ]}


def call(name, **arguments):
    return {"op": "call", "name": name, "arguments": arguments}


def policy(*decisions):
    iterator = iter(decisions)
    return lambda view, schema, deadline: next(iterator, {"op": "done"})


class FakeEnv:
    """Local mock; makes NO assertions about the official hash implementation."""
    def __init__(self, tools):
        self.tools = tools
        self.log = []
        self.state = {"light": "off", "rides": 0}

    def validate(self, name, args):
        required = self.tools[name]["parameters"].get("required", [])
        missing = [key for key in required if key not in args]
        return {"ok": not missing, "error": str(missing)}

    def call(self, name, args):
        self.log.append({"name": name, "arguments": copy.deepcopy(args)})
        if name == "smart_home.get_status":
            return {"ok": True, "devices": [{"id": "light_living"}]}
        if name == "smart_home.light_set":
            self.state["light"] = args["power"]
        if name == "ride.book":
            self.state["rides"] += 1
        return {"ok": True}

    def get_tool_calls(self):
        return copy.deepcopy(self.log)

    def get_state_hash(self):
        return hashlib.sha256(canonical(self.state).encode()).hexdigest()


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.item = {"id": "fixture", "context": {
            "installed_apps": {"smart_home": {}, "ride": {}}}, "history": []}
        self.tools = select_tools(catalog(), self.item["context"])

    def run_policy(self, decisions, audit_missing=lambda name, params, view: False,
                   allowance=None):
        env = FakeEnv(self.tools)
        controller = Controller(self.tools, result_exports={
            "smart_home.get_status": {"smart_home.devices": "devices.*.id"}},
            ask_audit=audit_missing, write_allowance=allowance)
        result = controller.run(env, self.item, "fixture request", policy(*decisions))
        self.assertEqual(result["tool_calls"], env.get_tool_calls())
        self.assertEqual(result["state_hash"], env.get_state_hash())
        return result, env

    def test_permission_filter_and_per_app_subset(self):
        tools = select_tools(catalog(), {"installed_apps": {"smart_home": {
            "tools": ["smart_home.get_status"]}}})
        self.assertEqual(set(tools), {"smart_home.get_status", ASK})

    def test_out_of_scope_can_finish_without_calls(self):
        result, _ = self.run_policy([{"op": "done"}])
        self.assertEqual(result["tool_calls"], [])

    def test_uninstalled_tool_is_rejected_before_execution(self):
        result, _ = self.run_policy([call("email.send", to="fixture@example.com")])
        self.assertEqual(result["tool_calls"], [])

    def test_expired_sample_never_starts_decoding(self):
        env = FakeEnv(self.tools)
        controller = Controller(self.tools, result_exports={}, ask_audit=lambda *a: False,
                                limits=Limits(seconds=0))
        def must_not_decode(*args):
            self.fail("decoding started after the deadline")
        result = controller.run(env, self.item, "fixture", must_not_decode)
        self.assertEqual(result["stop_reason"], "deadline")
        self.assertEqual(result["tool_calls"], [])

    def test_token_budget_is_not_reported_as_wall_clock_timeout(self):
        env = FakeEnv(self.tools)
        controller = Controller(self.tools, result_exports={}, ask_audit=lambda *a: False)
        def exhausted(*args): raise TokenBudgetExceeded('fixture token limit')
        result = controller.run(env, self.item, 'fixture', exhausted)
        self.assertEqual(result['stop_reason'], 'token_budget')
        self.assertEqual(result['tool_calls'], [])

    def test_runner_creates_one_environment_and_emits_only_submission_fields(self):
        created = []
        def factory(split, sample_id, root):
            created.append((split, sample_id, root))
            return FakeEnv(self.tools)
        controller = Controller(self.tools, result_exports={}, ask_audit=lambda *a: False)
        result = infer(self.item, root="fixture-root", split="fixture-split",
                       env_factory=factory, transcribe=lambda *args: "fixture",
                       controller=controller, decide=policy({"op": "done"}))
        self.assertEqual(created, [("fixture-split", "fixture", "fixture-root")])
        self.assertEqual(set(result), {"id", "tool_calls", "state_hash"})

    def test_execution_error_remains_in_log_and_is_not_retried(self):
        class FailingEnv(FakeEnv):
            def call(self, name, args):
                self.log.append({"name": name, "arguments": copy.deepcopy(args)})
                return {"ok": False, "error": "fixture execution failure"}
        env = FailingEnv(self.tools)
        action = call("ride.book", **{"from": "office", "to": "home"})
        controller = Controller(self.tools, result_exports={}, ask_audit=lambda *a: False)
        result = controller.run(env, self.item, "fixture", policy(action, action))
        self.assertEqual(result["stop_reason"], "environment_error")
        self.assertEqual(len(result["tool_calls"]), 1)
        self.assertEqual(result["tool_calls"], env.get_tool_calls())

    def test_read_then_write_and_complete_log(self):
        result, env = self.run_policy([
            call("smart_home.get_status"),
            call("smart_home.light_set", device_id="light_living", power="on")])
        self.assertEqual(len(result["tool_calls"]), 2)
        self.assertEqual(env.state["light"], "on")

    def test_plausible_but_unobserved_id_never_executes(self):
        result, _ = self.run_policy([
            call("smart_home.light_set", device_id="light_living", power="on")])
        self.assertEqual(result["tool_calls"], [])

    def test_model_omission_is_repaired_without_logging_or_asking(self):
        result, env = self.run_policy([
            call("ride.book", **{"from": "office"}),
            call("ride.book", **{"from": "office", "to": "home"})])
        self.assertEqual(env.state["rides"], 1)
        self.assertEqual([x["name"] for x in result["tool_calls"]], ["ride.book"])

    def test_genuine_missing_field_routes_to_validated_meta_call(self):
        result, env = self.run_policy([
            call("ride.book", **{"from": "office"})],
            lambda name, params, view: name == "ride.book" and params == ["to"])
        self.assertEqual(result["tool_calls"], [{"name": ASK, "arguments": {
            "tool_name": "ride.book", "params": ["to"]}}])
        self.assertEqual(env.state["rides"], 0)

    def test_duplicate_write_is_blocked(self):
        action = call("ride.book", **{"from": "office", "to": "home"})
        result, env = self.run_policy([action, action])
        self.assertEqual(env.state["rides"], 1)
        self.assertEqual(len(result["tool_calls"]), 1)

    def test_explicit_repeated_goal_can_allow_same_write_twice(self):
        action = call("ride.book", **{"from": "office", "to": "home"})
        signature = canonical({"name": action["name"], "arguments": action["arguments"]})
        _, env = self.run_policy([action, action], allowance={signature: 2})
        self.assertEqual(env.state["rides"], 2)

    def test_read_refresh_is_allowed_after_write(self):
        result, _ = self.run_policy([
            call("smart_home.get_status"),
            call("smart_home.light_set", device_id="light_living", power="on"),
            call("smart_home.get_status")])
        self.assertEqual(len(result["tool_calls"]), 3)

    def test_partial_success_can_be_followed_by_clarification(self):
        result, env = self.run_policy([
            call("smart_home.get_status"),
            call("smart_home.light_set", device_id="light_living", power="on"),
            call(ASK, tool_name="ride.book", params=["to"])],
            lambda name, params, view: name == "ride.book" and params == ["to"])
        self.assertEqual(env.state["light"], "on")
        self.assertEqual(result["tool_calls"][-1]["name"], ASK)

    def test_schema_binds_name_to_correct_argument_schema(self):
        grammar = decision_schema(self.tools)
        branch = next(b for b in grammar["anyOf"]
                      if b["properties"].get("name", {}).get("const") == "ride.book")
        self.assertEqual(branch["properties"]["arguments"]["required"], ["from", "to"])

    def test_compact_schema_preserves_extensions_and_constraints(self):
        self.tools["ride.book"]["parameters"]["x-one-of"] = [["to"], ["from"]]
        self.tools["ride.book"]["parameters"]["properties"]["to"]["x-match"] = "fuzzy"
        compact = compact_catalog(self.tools)
        self.assertIn('@ref("smart_home.devices")', compact)
        self.assertIn('@match("fuzzy")', compact)
        self.assertIn('@one-of([["to"],["from"]])', compact)

    def test_parameter_budget_includes_adapter(self):
        counts = audit()
        self.assertEqual(counts["llm_unique_parameters"], 4_022_468_096)
        self.assertEqual(counts["all_linear_lora_r16"], 33_030_144)
        self.assertLess(counts["total_upper_budget"], 6_000_000_000)


if __name__ == "__main__":
    unittest.main()
