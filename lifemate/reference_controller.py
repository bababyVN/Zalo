"""Reference boundary between an LLM policy and the official ToolEnv.

No organizer package, model weights, or private app data is bundled here.
The policy, semantic clarification audit, and result-ID export paths must be
bound to the actual training catalog and traces. Only the four permitted
ToolEnv methods are used. The deadline is cooperative: the policy backend
must cancel generation at its supplied absolute monotonic deadline.
"""
from __future__ import annotations

import copy
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Mapping

ASK = "sys.ask_missing_info"


class TokenBudgetExceeded(TimeoutError):
    """Output-token budget exhausted, distinct from a wall-clock deadline."""


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def select_tools(catalog: dict, context: dict) -> dict[str, dict]:
    """Honor installed apps and explicit per-app tool subsets when supplied."""
    installed = context["installed_apps"]
    app_ids = set(installed)
    selected = {}
    for app in catalog["apps"]:
        for original in app["tools"]:
            name = original["name"]
            if name == ASK:
                selected[name] = copy.deepcopy(original)
                continue
            if app["id"] not in app_ids:
                continue
            details = installed.get(app["id"]) if isinstance(installed, dict) else None
            if isinstance(details, dict) and "tools" in details:
                subset = {t if isinstance(t, str) else t["name"]
                          for t in details["tools"]}
                if name not in subset:
                    continue
            selected[name] = copy.deepcopy(original)
    if ASK not in selected:
        raise ValueError("Load the official sys.ask_missing_info schema from the catalog")
    return selected


def compact_type(schema: dict) -> str:
    """A lossless structural DSL, retaining descriptions and unknown keywords.

    Curated short descriptions/aliases are a separate reviewed preprocessing
    pass. This compiler does not silently truncate semantic information.
    """
    consumed = set()
    if "enum" in schema:
        base = "|".join(canonical(x) for x in schema["enum"])
        consumed.add("enum")
        checks = {"string": lambda x: isinstance(x, str),
                  "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
                  "boolean": lambda x: isinstance(x, bool)}
        if schema.get("type") in checks and all(checks[schema["type"]](x) for x in schema["enum"]):
            consumed.add("type")  # logically redundant with this enum
    elif schema.get("type") == "object":
        required = set(schema.get("required", []))
        fields = [f"{key}{'' if key in required else '?'}:{compact_type(value)}"
                  for key, value in schema.get("properties", {}).items()]
        base = "{" + ",".join(fields) + "}"
        consumed.update({"type", "properties", "required"})
    elif schema.get("type") == "array":
        base = "[" + compact_type(schema.get("items", {})) + "]"
        consumed.update({"type", "items"})
    else:
        kind = schema.get("type", "any")
        base = {"string": "str", "integer": "int", "number": "num",
                "boolean": "bool", "null": "null"}.get(str(kind), canonical(kind))
        if "type" in schema:
            consumed.add("type")
    for key in ("x-ref", "x-match", "x-one-of"):
        if key in schema:
            base += "@" + key.removeprefix("x-") + "(" + canonical(schema[key]) + ")"
            consumed.add(key)
    if "description" in schema:
        base += "~" + canonical(schema["description"])
        consumed.add("description")
    remainder = {k: v for k, v in schema.items() if k not in consumed}
    if remainder:
        base += "@json(" + canonical(remainder) + ")"
    return base


def prompt_projection(value):
    """Shorten reviewed repetitive annotations; retain semantic constraints."""
    if isinstance(value, list):
        return [prompt_projection(v) for v in value]
    if not isinstance(value, dict):
        return value
    result = {key: prompt_projection(child) for key, child in value.items()}
    description = result.get("description", "")
    if re.fullmatch(r"Số nguyên, không dấu chấm(?:, phẩy hay đơn vị| hay phẩy), ví dụ [0-9]+", description):
        result.pop("description")
    elif re.fullmatch(r"YYYY-MM-DD, ví dụ \d{4}-\d{2}-\d{2}", description):
        result["description"] = "YYYY-MM-DD"
    elif re.fullmatch(r"ISO-8601 đầy đủ giây và offset múi giờ, ví dụ .+", description):
        result["description"] = "ISO8601 seconds+timezone-offset"
    elif re.fullmatch(r"ID [^,]+, lấy từ [a-z_]+\.[a-z_]+", description):
        result["description"] = "from " + description.split("lấy từ ", 1)[1]
    # Descriptions with defaults, merchant-vs-restaurant IDs, special units,
    # or other extra meaning are intentionally left unchanged.
    return result


def compact_catalog(tools: Mapping[str, dict], *, prompt=False) -> str:
    if prompt:
        tools = {name: {**spec, "parameters": prompt_projection(spec["parameters"])}
                 for name, spec in tools.items()}
    lines = []
    for name, spec in tools.items():
        line = f"{spec['kind'][0].upper()} {name} {compact_type(spec['parameters'])}"
        if spec.get("description"):
            line += " // " + spec["description"]
        if spec.get("returns"):
            line += " => " + spec["returns"]
        lines.append(line)
    return "\n".join(lines)


def decision_schema(tools: Mapping[str, dict]) -> dict:
    """Union ties each tool name to its own actual argument schema.

    Keep the original schema for env.validate. If a grammar backend cannot
    compile a catalog keyword, use a documented weaker grammar projection
    and retain that constraint in controller checks and env.validate.
    """
    branches = [{"type": "object", "properties": {"op": {"const": "done"}},
                 "required": ["op"], "additionalProperties": False}]
    for name, spec in tools.items():
        branches.append({
            "type": "object",
            "properties": {"op": {"const": "call"}, "name": {"const": name},
                           "arguments": copy.deepcopy(spec["parameters"])},
            "required": ["op", "name", "arguments"],
            "additionalProperties": False,
        })
    return {"anyOf": branches}


def path_values(value: Any, path: str) -> list[Any]:
    """Select paths such as devices.*.id from ACTUAL tool results only."""
    values = [value]
    for part in path.split("."):
        next_values = []
        for item in values:
            if part == "*" and isinstance(item, list):
                next_values.extend(item)
            elif isinstance(item, dict) and part in item:
                next_values.append(item[part])
        values = next_values
    return values


def referenced_values(schema: dict, value: Any):
    if "x-ref" in schema:
        for leaf in value if isinstance(value, list) else [value]:
            yield schema["x-ref"], leaf
    if isinstance(value, dict):
        for key, sub in schema.get("properties", {}).items():
            if key in value:
                yield from referenced_values(sub, value[key])
    elif isinstance(value, list):
        for child in value:
            yield from referenced_values(schema.get("items", {}), child)


def absent_required(schema: dict, arguments: dict) -> list[str]:
    """Top-level required fields; x-one-of needs the actual catalog semantics."""
    return [key for key in schema.get("required", []) if key not in arguments]


@dataclass(frozen=True)
class Limits:
    seconds: float = 26.0
    max_calls: int = 24
    max_proposals: int = 32
    max_local_rejections: int = 2


class Controller:
    def __init__(self, tools: dict[str, dict], *,
                 result_exports: Mapping[str, Mapping[str, str]],
                 ask_audit: Callable[[str, list[str], dict], bool],
                 write_allowance: Mapping[str, int] | None = None,
                 limits: Limits = Limits()):
        self.tools = tools
        # tool name -> {x-ref namespace: result path}. Check against train traces.
        self.result_exports = result_exports
        # Semantic hook: missing to the user, not merely omitted by the model.
        self.ask_audit = ask_audit
        # Canonical {name,arguments} -> count, ONLY for explicit repeated goals.
        self.write_allowance = write_allowance or {}
        self.limits = limits

    def run(self, env, item: dict, transcript: str, decide: Callable,
            *, sample_started: float | None = None) -> dict:
        start = time.monotonic() if sample_started is None else sample_started
        deadline = start + self.limits.seconds
        visible = defaultdict(set)
        observations = []
        # Prior tool observations are legitimate input; their actions are already
        # applied by ToolEnv and must never be replayed into its current log.
        for turn in item.get("history", []):
            if not isinstance(turn, dict) or turn.get("role") != "assistant":
                continue
            for old_call, old_result in zip(turn.get("tool_calls", []), turn.get("tool_results", [])):
                old_name = old_call.get("name")
                if isinstance(old_result, dict) and "result" in old_result and "ok" not in old_result:
                    old_result = old_result["result"]
                if not isinstance(old_result, dict) or not old_result.get("ok", False):
                    continue
                for namespace, path in self.result_exports.get(old_name, {}).items():
                    for value in path_values(old_result, path):
                        visible[namespace].add(canonical(value))
        writes = Counter()
        reads = set()
        mutation_epoch = 0
        executed = 0
        rejected = 0
        schema = decision_schema(self.tools)
        stop_reason = "proposal_limit"

        def reject(message):
            nonlocal rejected
            rejected += 1
            observations.append({"local_rejection": message})

        for _ in range(self.limits.max_proposals):
            if rejected >= self.limits.max_local_rejections:
                stop_reason = "local_rejection_limit"
                break
            if executed >= self.limits.max_calls:
                stop_reason = "call_limit"
                break
            if time.monotonic() >= deadline:
                stop_reason = "deadline"
                break
            view = {"context": item["context"], "history": item.get("history", []),
                    "transcript": transcript, "catalog": compact_catalog(self.tools, prompt=True),
                    "observations": copy.deepcopy(observations)}
            try:
                proposed = decide(view, schema, deadline)
                if not isinstance(proposed, dict):
                    raise ValueError("decision must be an object")
                if proposed == {"op": "done"}:
                    stop_reason = "done"
                    break
                if set(proposed) != {"op", "name", "arguments"} or proposed["op"] != "call":
                    raise ValueError("bad decision envelope")
                name, arguments = proposed["name"], proposed["arguments"]
                if not isinstance(name, str) or name not in self.tools:
                    raise ValueError("tool is not installed/allowed")
                if not isinstance(arguments, dict):
                    raise ValueError("arguments must be an object")
                signature = canonical({"name": name, "arguments": arguments})
            except TokenBudgetExceeded:
                stop_reason = "token_budget"
                break
            except TimeoutError:
                stop_reason = "deadline"
                break
            except (ValueError, TypeError, KeyError) as exc:
                reject(str(exc))
                continue

            spec = self.tools[name]
            if name == ASK:
                target = arguments.get("tool_name")
                params = arguments.get("params")
                if (not isinstance(target, str) or target not in self.tools or target == ASK
                        or not isinstance(params, list) or not params
                        or any(not isinstance(p, str) for p in params)
                        or len(set(params)) != len(params)
                        or any(p not in self.tools[target]["parameters"].get("properties", {})
                               for p in params)
                        or not self.ask_audit(target, params, view)):
                    reject("clarification is not justified; resolve from user/context/read tools")
                    continue

            ungrounded = [ref for ref, value in referenced_values(spec["parameters"], arguments)
                          if canonical(value) not in visible[ref]]
            if ungrounded:
                reject("read/discover IDs first for " + ",".join(sorted(set(ungrounded))))
                continue
            if spec["kind"] == "read" and (mutation_epoch, signature) in reads:
                reject("same read already observed with no intervening mutation")
                continue
            if spec["kind"] != "read" and writes[signature] >= self.write_allowance.get(signature, 1):
                reject("duplicate action exceeds explicit goal multiplicity")
                continue
            validation = env.validate(name, arguments)
            if not validation.get("ok", False):
                missing = absent_required(spec["parameters"], arguments)
                # An absent argument is not evidence it is missing from the request.
                # Only this semantic audit may authorize the automatic fallback.
                if name != ASK and missing and self.ask_audit(name, missing, view):
                    observations.append({"local_rejection": validation,
                                         "route": "genuine_missing_fields", "params": missing})
                    name, arguments = ASK, {"tool_name": name, "params": missing}
                    signature = canonical({"name": name, "arguments": arguments})
                    spec = self.tools[name]
                    if writes[signature] or not env.validate(name, arguments).get("ok", False):
                        reject("invalid or repeated clarification")
                        continue
                else:
                    reject({"validation": validation, "route": "repair_without_execution"})
                    continue
            if time.monotonic() >= deadline:
                stop_reason = "deadline"
                break
            result = env.call(name, arguments)
            executed += 1
            observations.append({"name": name, "arguments": copy.deepcopy(arguments),
                                 "result": copy.deepcopy(result)})
            if not result.get("ok", False):
                stop_reason = "environment_error"
                break  # Do not blindly repeat a possibly non-idempotent operation.
            if spec["kind"] == "read":
                reads.add((mutation_epoch, signature))
            else:
                writes[signature] += 1
                if spec["kind"] == "write":
                    mutation_epoch += 1
            for namespace, path in self.result_exports.get(name, {}).items():
                for value in path_values(result, path):
                    visible[namespace].add(canonical(value))
        # Logs and hash come from the SAME env, including every executed call.
        return {"id": item["id"], "tool_calls": env.get_tool_calls(),
                "state_hash": env.get_state_hash(), "stop_reason": stop_reason}


def infer(item, *, root, split, env_factory, transcribe, controller, decide):
    started = time.monotonic()
    env = env_factory(split, item["id"], root=root)  # Exactly one environment.
    # Adapter must include required earlier user audio in its history handling.
    transcript = transcribe(item, root, split)
    result = controller.run(env, item, transcript, decide, sample_started=started)
    return {key: result[key] for key in ("id", "tool_calls", "state_hash")}
