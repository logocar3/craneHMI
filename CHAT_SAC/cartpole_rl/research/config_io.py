"""Safe configuration parsing shared by the CLI and YAML editor.

Duplicate keys are errors rather than silent last-value wins. Scientific
notation such as 1e-4 is recognized as a number; booleans use true/false.
"""
from __future__ import annotations

import json
import re


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def parse_config_text(text: str, format: str = "yaml") -> dict:
    """Parse one YAML/JSON object without executing constructors or user code."""
    if not isinstance(text, str):
        raise ValueError("Configuration text must be a string")
    kind = format.lower().lstrip(".")
    if kind == "json":
        try:
            values = json.loads(text, object_pairs_hook=_json_object,
                                parse_constant=lambda value: (_ for _ in ()).throw(
                                    ValueError(f"Nonfinite JSON number: {value}")))
        except (json.JSONDecodeError, ValueError) as error:
            raise ValueError(f"Invalid JSON configuration: {error}") from error
    elif kind in ("yaml", "yml"):
        import yaml

        class StrictSafeLoader(yaml.SafeLoader):
            def __init__(self, stream):
                super().__init__(stream)
                self._checked_mapping_nodes = set()

            def _check_mapping(self, node, deep=False):
                # Check explicit keys before flattening YAML << merges. An
                # explicit property may intentionally replace an inherited one.
                if not isinstance(node, yaml.MappingNode) or id(node) in self._checked_mapping_nodes:
                    return
                self._checked_mapping_nodes.add(id(node))
                seen = {}
                for key_node, _ in node.value:
                    if key_node.tag == "tag:yaml.org,2002:merge":
                        continue
                    key = self.construct_object(key_node, deep=deep)
                    try:
                        if key in seen:
                            first = seen[key]
                            raise yaml.constructor.ConstructorError(
                                "while constructing a configuration mapping", node.start_mark,
                                f"duplicate key {key!r}; first defined on line {first.line + 1}",
                                key_node.start_mark)
                        seen[key] = key_node.start_mark
                    except TypeError as error:
                        raise yaml.constructor.ConstructorError(
                            "while constructing a configuration mapping", node.start_mark,
                            "configuration keys must be scalar text", key_node.start_mark) from error

            def flatten_mapping(self, node):
                # Merge-only anonymous anchors must be checked as well.
                self._check_mapping(node)
                return super().flatten_mapping(node)

            def construct_mapping(self, node, deep=False):
                self._check_mapping(node, deep=deep)
                return super().construct_mapping(node, deep=deep)

        # Isolate resolver changes from other PyYAML clients in this process.
        StrictSafeLoader.yaml_implicit_resolvers = {
            key: [(tag, pattern) for tag, pattern in entries
                  if tag != "tag:yaml.org,2002:bool"]
            for key, entries in yaml.SafeLoader.yaml_implicit_resolvers.items()}
        StrictSafeLoader.add_implicit_resolver("tag:yaml.org,2002:bool",
            re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF"))
        StrictSafeLoader.add_implicit_resolver("tag:yaml.org,2002:float",
            re.compile(r"^[-+]?(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9_]+)[eE][-+]?[0-9]+$"),
            list("-+0123456789."))
        try:
            values = yaml.load(text, Loader=StrictSafeLoader)
        except yaml.YAMLError as error:
            raise ValueError(f"Invalid YAML configuration: {error}") from error
    else:
        raise ValueError("Configuration format must be yaml, yml or json")
    if not isinstance(values, dict):
        raise ValueError("Configuration must contain a mapping/object at its root")
    if any(not isinstance(key, str) for key in values):
        raise ValueError("Configuration root keys must be text")
    return values


__all__ = ["parse_config_text"]
