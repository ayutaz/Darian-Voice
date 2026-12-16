"""Fill the connection settings in .env from the vast.ai API (read-only).

    python3 scripts/remote/discover.py            # show what would be written
    python3 scripts/remote/discover.py --write    # update .env
    python3 scripts/remote/discover.py --id 1234 --write

Reads VAST_API_KEY from the environment or .env, lists your instances
(GET /api/v0/instances/) and the SSH keys registered on your account
(GET /api/v0/ssh/), and sets VAST_HOST, VAST_PORT, VAST_SSH_KEY and
VAST_HOURLY_COST_USD. It never creates, starts, stops or deletes anything and
never prints the API key. Only the Python standard library is used.
"""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
API = "https://console.vast.ai/api/v0"


def read_env(path):
    values = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            m = re.match(r"\s*(?:export\s+)?([A-Za-z_]\w*)=(.*)$", line)
            if m:
                values[m.group(1)] = m.group(2).strip().strip("'\"")
    return values


def get(path, key):
    req = urllib.request.Request(f"{API}{path}", headers={"Authorization": f"Bearer {key}", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        hint = " (check VAST_API_KEY)" if e.code in (401, 403) else ""
        sys.exit(f"[discover] vast.ai API {path} returned HTTP {e.code}{hint}")


def local_key(registered):
    """Return the private key in ~/.ssh whose public key is registered on vast.ai."""
    wanted = {" ".join(k.split()[:2]) for k in registered if k}
    for pub in sorted((Path.home() / ".ssh").glob("*.pub")):
        body = " ".join(pub.read_text().split()[:2])
        private = pub.with_suffix("")
        if body in wanted and private.is_file():
            return private
    return None


def write_env(path, updates):
    lines = path.read_text().splitlines() if path.is_file() else []
    done = set()
    for i, line in enumerate(lines):
        m = re.match(r"\s*(?:export\s+)?([A-Za-z_]\w*)=", line)
        if m and m.group(1) in updates:
            lines[i] = f"{m.group(1)}={updates[m.group(1)]}"
            done.add(m.group(1))
    lines += [f"{k}={v}" for k, v in updates.items() if k not in done]
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.chmod(tmp, 0o600)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--id", type=int, help="instance id when you have more than one")
    p.add_argument("--direct", action="store_true", help="use the public IP and mapped port instead of the ssh proxy")
    p.add_argument("--write", action="store_true", help="update .env (otherwise only show the values)")
    p.add_argument("--env", default=str(ROOT / ".env"))
    a = p.parse_args()
    env_path = Path(a.env)
    key = os.environ.get("VAST_API_KEY") or read_env(env_path).get("VAST_API_KEY")
    if not key:
        sys.exit("[discover] VAST_API_KEY is empty: add VAST_API_KEY=... to .env")

    instances = get("/instances/", key).get("instances", [])
    for i in instances:
        print(f"[discover] instance {i.get('id')}: {i.get('actual_status')} {i.get('num_gpus')}x {i.get('gpu_name')} "
              f"${i.get('dph_total', 0):.3f}/h ssh {i.get('ssh_host')}:{i.get('ssh_port')}", file=sys.stderr)
    if a.id is not None:
        instances = [i for i in instances if i.get("id") == a.id]
    if not instances:
        sys.exit("[discover] no instance found on this account (rent one on vast.ai first)")
    if len(instances) > 1:
        sys.exit("[discover] several instances: choose one with --id")
    inst = instances[0]

    if a.direct:
        mapped = (inst.get("ports") or {}).get("22/tcp") or []
        if not (inst.get("public_ipaddr") and mapped):
            sys.exit("[discover] this instance has no direct SSH port; run without --direct")
        host, port = inst["public_ipaddr"].strip(), mapped[0]["HostPort"]
    else:
        host, port = inst.get("ssh_host"), inst.get("ssh_port")
    if not host or not port:
        sys.exit(f"[discover] instance {inst.get('id')} has no SSH address yet (status {inst.get('actual_status')}); retry later")

    keys = get("/ssh/", key)
    keys = keys if isinstance(keys, list) else keys.get("keys", keys.get("ssh_keys", []))
    private = local_key([k.get("public_key", k.get("ssh_key", "")) if isinstance(k, dict) else k for k in keys])

    updates = {"VAST_HOST": host, "VAST_PORT": str(port), "VAST_HOURLY_COST_USD": f"{float(inst.get('dph_total') or 0):.4f}"}
    if private:
        updates["VAST_SSH_KEY"] = "~/" + str(private.relative_to(Path.home()))
    else:
        print("[discover] none of ~/.ssh/*.pub is registered on vast.ai; add one under Account > SSH Keys "
              "(VAST_SSH_KEY left unchanged)", file=sys.stderr)
    for k, v in updates.items():
        print(f"{k}={v}")
    if inst.get("actual_status") != "running":
        print(f"[discover] note: instance status is {inst.get('actual_status')}, not running", file=sys.stderr)
    if a.write:
        write_env(env_path, updates)
        print(f"[discover] updated {env_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
