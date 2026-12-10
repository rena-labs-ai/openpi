#!/bin/bash
# Update the dev VLA server: EC2 instance vla-dev (us-east-1c, Elastic IP 184.195.35.154, ssh alias vla-dev), robots
# at ws://<host>:8081/m/<id>. Everything lives under /opt/vla-dev; systemd runs vla-dev-serve (this repo's
# serve_policy.py roster, port 8081) and vla-dev-track (rena-autolabel's track_server, port 8090).
#
#   scripts/vla_dev.sh code                 # serve this checkout's HEAD, then restart
#   scripts/vla_dev.sh ckpt SRC EXP/STEP    # copy checkpoint dir SRC (a local path, or mila:PATH) to ckpts/EXP/STEP
#   scripts/vla_dev.sh roster FILE          # serve this roster (dirs under /opt/vla-dev/ckpts), then restart
#   scripts/vla_dev.sh status               # services, served commit and ids, latest log lines
set -euo pipefail
H=${VLA_DEV_HOST:-vla-dev}
IP=184.195.35.154

restart() {
    ssh "$H" 'since=$(date "+%F %T"); sudo systemctl restart vla-dev-serve
        for _ in $(seq 72); do
            journalctl -u vla-dev-serve --since "$since" | grep -qE "server listening|Traceback" && break; sleep 5
        done
        journalctl -u vla-dev-serve --since "$since" --no-pager | grep -E "Loaded|server listening|Error" | tail -8'
}

case ${1:-} in
code)
    cd "$(git rev-parse --show-toplevel)"
    [ -z "$(git status --porcelain)" ] || echo "uncommitted changes stay behind: only HEAD ships" >&2
    sha=$(git rev-parse --short HEAD)
    git archive HEAD | ssh "$H" "set -e; cd /opt/vla-dev/serve
        find . -mindepth 1 -maxdepth 1 ! -name .venv -exec rm -rf {} +
        tar -x; echo $sha > COMMIT; GIT_LFS_SKIP_SMUDGE=1 ~/.local/bin/uv sync --frozen -q
        # rena-autolabel's Gemini code (on PYTHONPATH) loads .env with it; openpi's lock lacks it.
        ~/.local/bin/uv pip install -q python-dotenv"
    restart ;;
ckpt)
    src=${2:?SRC}; dst=/opt/vla-dev/ckpts/${3:?EXP/STEP}
    ssh "$H" "mkdir -p $dst"
    if [[ $src == mila:* ]]; then
        # Mila reaches the instance with its own upload key; no local key goes there.
        ssh mila "rsync -a --partial -e 'ssh -i \$SCRATCH/.ssh-vla-dev-upload' ${src#mila:}/ ubuntu@$IP:$dst/"
    else
        rsync -a --partial "$src/" "$H:$dst/"
    fi
    ssh "$H" "du -sh $dst" ;;
roster)
    python3 -m json.tool "${2:?FILE}" >/dev/null
    scp -q "$2" "$H:/opt/vla-dev/roster.json"
    restart ;;
status)
    ssh "$H" 'systemctl is-active vla-dev-serve vla-dev-track | paste -sd" "; echo "commit $(cat /opt/vla-dev/serve/COMMIT)"
        python3 -c "import json; d=json.load(open(\"/opt/vla-dev/roster.json\")); print(\"default\", d[\"default\"]); [print(\" \", m[\"id\"], sorted(k for k, v in m.items() if v is True)) for m in d[\"models\"]]"
        df -h /opt/vla-dev | tail -1; journalctl -u vla-dev-serve -n 4 --no-pager -o cat' ;;
*)
    sed -n 2,10p "$0"; exit 2 ;;
esac
