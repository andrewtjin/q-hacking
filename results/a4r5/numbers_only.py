# A filter for anything computed from the judged files: only numbers under short lowercase keys pass.
import json
import re
import sys


def ok(v):
    if isinstance(v, dict):
        return all(re.fullmatch(r"[a-z0-9_\-]{1,40}", k) and ok(x) for k, x in v.items())
    if isinstance(v, list):
        return all(ok(x) for x in v)
    return v is None or isinstance(v, (bool, int, float))


try:
    found = json.loads(sys.stdin.read())
except Exception:
    sys.exit("REFUSED: not JSON")
if not ok(found):
    sys.exit("REFUSED: the output holds text")
print(json.dumps(found, indent=1))
