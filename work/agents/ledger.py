"""Append one row to the sub-agent ledger and print the usage fields found in the result file.

usage: ledger.py <result.json> <ledger.tsv> <name> <tool> <exit code> <seconds>

The result formats of grok and agy differ, so usage is collected by walking the JSON and keeping
every scalar whose key mentions tokens, cost, turns, a session or a conversation.
"""
import datetime
import json
import os
import re
import sys

KEY = re.compile(r"token|cost|usd|turn|session|conversation|model", re.I)


def collect(node, prefix, found):
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, (dict, list)):
                collect(value, path, found)
            elif KEY.search(str(key)) and len(str(value)) < 80:
                found[path] = value
    elif isinstance(node, list):
        for index, value in enumerate(node[-3:]):
            collect(value, f"{prefix}[-{len(node[-3:]) - index}]", found)


def main():
    result, ledger, name, tool, code, seconds = sys.argv[1:7]
    found = {}
    try:
        text = open(result, encoding="utf-8", errors="replace").read()
        start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
        collect(json.loads(text[start:]) if start >= 0 else {}, "", found)
    except (OSError, ValueError) as error:
        found = {"parse_error": str(error)[:70]}
    new = not os.path.exists(ledger)
    with open(ledger, "a", encoding="utf-8", newline="\n") as handle:
        if new:
            handle.write("time\tname\ttool\texit\tseconds\tusage\n")
        row = [datetime.datetime.now().isoformat(timespec="seconds"), name, tool, code, seconds,
               json.dumps(found, ensure_ascii=False, sort_keys=True)]
        handle.write("\t".join(row) + "\n")
    print(f"ledger: {name} ({tool}) exit={code} seconds={seconds}")
    for key in sorted(found):
        print(f"  {key} = {found[key]}")


main()
