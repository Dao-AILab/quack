# Sourced where nvidia-smi sees the devices available to this job. The largest
# fp32 RMSNorm case needs ~45 GiB. Wait briefly if another tenant gets there first.
if ! [[ "$GPU_WAIT_SECONDS" =~ ^[0-9]+$ && "$GPU_POLL_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
    echo '::error::gpu_wait_seconds must be non-negative and gpu_poll_seconds must be positive'
    exit 2
fi
deadline=$((SECONDS + 10#$GPU_WAIT_SECONDS))
while :; do
    # Thor shares system RAM and reports [N/A] for free VRAM. Don't let awk
    # compare that string lexically to a number and accept a busy machine.
    shared_mib=0
    if [[ ${QUACK_CI_UNIFIED_MEMORY:-0} == 1 ]]; then
        shared_mib=$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo)
    fi
    FREE_GPUS=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
        awk -F', ' -v shared="$shared_mib" '
            ($2 ~ /^[0-9]+$/ && $2+0 >= 50000) || ($2 == "[N/A]" && shared+0 >= 50000) {print $1}
        ' | paste -sd,) || FREE_GPUS=''
    [[ -z "$FREE_GPUS" ]] || break
    if (( SECONDS >= deadline )); then
        echo "::error::No GPUs with >= 50GB free after ${GPU_WAIT_SECONDS}s"
        nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits || true
        exit 1
    fi
    echo "Waiting for a GPU with >= 50GB free; retrying in ${GPU_POLL_SECONDS}s"
    sleep "$GPU_POLL_SECONDS"
done
NUM_GPUS=$(tr ',' '\n' <<< "$FREE_GPUS" | wc -l)
export FREE_GPUS NUM_GPUS
echo "Running tests on GPUs: $FREE_GPUS"
