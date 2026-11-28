#!/bin/bash
# Start or resume a training run in the background on Colab, and mirror it to Google Drive.
#   bash /content/svg/tools/colab_train.sh configs/stage_c_100m_colab.toml
#   bash /content/svg/tools/colab_train.sh configs/stage_c_100m_colab.toml --dry-run   # speed and memory only
# The run writes to the runtime's local disk (runs/<name>); every 5 minutes, and once more when
# training stops, last.pt, best.pt and the logs are copied to Drive (svgclean/runs/<name>).
# On a fresh runtime the newest copy is brought back from Drive first, and --resume auto
# continues from it, so a disconnect costs at most the steps since the last mirror.
set -e
CFG=$1; shift
DRIVE=${DRIVE:-/content/drive/MyDrive/svgclean}
cd /content/svg
NAME=$(python -c "import tomllib; print(tomllib.load(open('$CFG', 'rb'))['name'])")
RUN=runs/$NAME
DST=$DRIVE/runs/$NAME
NW=$(( $(nproc) - 1 ))
if [ "$1" == "--dry-run" ]; then
    python -u scripts/train.py --config $CFG --dry-run --set train.num_workers=$NW
    exit
fi
mkdir -p $RUN $DST
if [ ! -f $RUN/last.pt ] && [ -f $DST/last.pt ]; then
    echo "restoring $NAME from Drive"
    cp $DST/* $RUN/ 2>/dev/null || true
fi
nohup python -u scripts/train.py --config $CFG --resume auto --set train.num_workers=$NW "$@" \
    >> $RUN/train.log 2>&1 &
echo $! > $RUN/train.pid
echo "training pid $(cat $RUN/train.pid), log $RUN/train.log"
cat > $RUN/mirror.sh <<EOF
#!/bin/bash
copy() {
    for f in last.pt best.pt; do
        if [ -f $RUN/\$f ] && [ $RUN/\$f -nt $DST/\$f ]; then
            cp $RUN/\$f $DST/\$f.part && mv $DST/\$f.part $DST/\$f
        fi
    done
    cp $RUN/log.jsonl $RUN/train.log $RUN/config.json $DST/ 2>/dev/null || true
    date +%FT%T > $DST/mirrored_at.txt
}
while kill -0 \$(cat $RUN/train.pid) 2>/dev/null; do copy; sleep 300; done
copy
EOF
nohup bash $RUN/mirror.sh > $RUN/mirror.log 2>&1 &
echo "mirroring to $DST every 5 min (pid $!)"
