#!/usr/bin/env python3
"""
Hook: block chained bash commands (&&).
Exits with code 2 to block the tool and return feedback to the assistant.
Only triggers on && used as a shell operator (not inside quoted strings).
"""
import json
import re
import sys

data = json.load(sys.stdin)
command = data.get("tool_input", {}).get("command", "")

# Strip quoted strings so && inside commit messages / strings don't trigger
stripped = re.sub(r'"(?:[^"\\]|\\.)*"', "", command)
stripped = re.sub(r"'(?:[^'\\]|\\.)*'", "", stripped)

if "&&" in stripped:
    print(
        "Chained commands (&&) are not allowed. "
        "Please run each command separately, one at a time.",
        file=sys.stderr,
    )
    sys.exit(2)
