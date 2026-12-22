#!/usr/bin/env bash
set -euo pipefail

# One-click Android / QDC benchmark & simpleperf profiling script
# Usage:
#   ./run_bench.sh                 # Run default modes: naive blocked
#   ./run_bench.sh blocked         # Run specific mode(s)
#   ADB_PORT=5038 ./run_bench.sh   # If QDC SSH tunnel uses a non-5037 local port

BIN="build-android/mini_llm"
REMOTE_BIN="/data/local/tmp/mini_llm"
if [ "$#" -gt 0 ]; then
    MODES=("$@")
else
    MODES=("blocked" "neon_4x4" "neon_8x8")
fi

ADB_BIN="${ADB_BIN:-}"
if [ -z "$ADB_BIN" ]; then
    # Also check if user defined `alias adb=...` in ~/.bashrc (common in WSL)
    ALIAS_PATH=$(grep -E "^[[:space:]]*alias[[:space:]]+adb=" "$HOME/.bashrc" 2>/dev/null | tail -n 1 | sed -E "s/^[^=]+=['\"]?([^'\"]+)['\"]?$/\1/" || true)
    for cand in \
        "$(command -v adb 2>/dev/null || true)" \
        "$(command -v adb.exe 2>/dev/null || true)" \
        "$ALIAS_PATH" \
        "$HOME/android-tools/platform-tools/adb" \
        "$HOME/Android/Sdk/platform-tools/adb" \
        "/usr/bin/adb"; do
        if [ -n "$cand" ] && [ -x "$cand" ]; then
            ADB_BIN="$cand"
            break
        fi
    done
fi

if [ -z "$ADB_BIN" ]; then
    echo "[ERROR] Cannot find adb binary in PATH or common SDK folders."
    echo "Run 'type adb' in your terminal and pass it like:"
    echo "  ADB_BIN=/path/to/adb ./run_bench.sh"
    exit 1
fi

echo "Using ADB: $ADB_BIN"
ADB_CMD=("$ADB_BIN")
if [ -n "${ADB_PORT:-}" ]; then
    ADB_CMD=("$ADB_BIN" -P "$ADB_PORT")
fi

if [ ! -f "$BIN" ]; then
    echo "[ERROR] Binary not found: $BIN"
    echo "Please compile first (e.g. ninja -C build-android)."
    exit 1
fi

mkdir -p logs
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="logs/bench_${TIMESTAMP}.log"

echo "=== Checking ADB device ===" | tee "$LOG_FILE"
"${ADB_CMD[@]}" devices | tee -a "$LOG_FILE"

DEVICE_COUNT=$("${ADB_CMD[@]}" devices | tr -d '\r' | awk 'NR>1 && $2=="device" {count++} END {print count+0}')
if [ "$DEVICE_COUNT" -eq 0 ]; then
    echo "[ERROR] No online ADB device found. Check your QDC SSH tunnel (and ADB_PORT if not 5037)." | tee -a "$LOG_FILE"
    exit 1
fi

echo "" | tee -a "$LOG_FILE"
echo "=== Pushing binary ===" | tee -a "$LOG_FILE"
"${ADB_CMD[@]}" push "$BIN" "$REMOTE_BIN" 2>&1 | tee -a "$LOG_FILE"
"${ADB_CMD[@]}" shell "chmod +x $REMOTE_BIN"

echo "" | tee -a "$LOG_FILE"
echo "=== Device & CPU Topology ===" | tee -a "$LOG_FILE"
"${ADB_CMD[@]}" shell '
echo "Model: $(getprop ro.product.model) | Platform: $(getprop ro.board.platform) | Android: $(getprop ro.build.version.release)"
echo "--- CPU Max Freq (kHz) & Governor ---"
for c in /sys/devices/system/cpu/cpu[0-9]*; do
    id=$(basename "$c")
    maxf=$(cat "$c/cpufreq/cpuinfo_max_freq" 2>/dev/null || echo "N/A")
    curf=$(cat "$c/cpufreq/scaling_cur_freq" 2>/dev/null || echo "N/A")
    gov=$(cat "$c/cpufreq/scaling_governor" 2>/dev/null || echo "N/A")
    echo "$id: max=${maxf} cur=${curf} gov=${gov}"
done
echo "--- Shell Allowed CPUs / Online / Isolated ---"
grep -E "Cpus_allowed_list" /proc/self/status 2>/dev/null || true
echo "online: $(cat /sys/devices/system/cpu/online 2>/dev/null || echo N/A)"
echo "isolated: $(cat /sys/devices/system/cpu/isolated 2>/dev/null || echo N/A)"
echo "--- /proc/cpuinfo Features & Part ---"
grep -E "processor|CPU implementer|CPU part|Features" /proc/cpuinfo | head -n 36
' | tee -a "$LOG_FILE"

# Pick highest-frequency CPU that taskset is actually allowed to pin to
# (Override with PIN_CPU=<id>, e.g. PIN_CPU=6 ./run_bench.sh)
if [ -n "${PIN_CPU:-}" ]; then
    PRIME_CPU="$PIN_CPU"
else
    PRIME_CPU=$("${ADB_CMD[@]}" shell '
best_cpu=""
best_freq=-1
for c in /sys/devices/system/cpu/cpu[0-9]*; do
    num=${c##*cpu}
    f=$(cat "$c/cpufreq/cpuinfo_max_freq" 2>/dev/null || echo 0)
    mask=$(printf "%x" $((1 << num)))
    if taskset "$mask" true >/dev/null 2>&1; then
        if [ "$f" -ge "$best_freq" ] 2>/dev/null; then
            best_freq=$f
            best_cpu=$num
        fi
    fi
done
echo "$best_cpu"
' | tr -d '\r\n ')
fi

if [ -n "$PRIME_CPU" ]; then
    TASKSET_MASK=$(printf "%x" $((1 << PRIME_CPU)))
    RUN_PREFIX="taskset $TASKSET_MASK"
    echo "" | tee -a "$LOG_FILE"
    echo "=== Selected Pinnable Core: cpu${PRIME_CPU} (taskset mask: 0x${TASKSET_MASK}) ===" | tee -a "$LOG_FILE"
else
    RUN_PREFIX=""
    echo "" | tee -a "$LOG_FILE"
    echo "=== [WARN] taskset blocked on all cores; running without pinning ===" | tee -a "$LOG_FILE"
fi

if [ -n "$PRIME_CPU" ]; then
echo "--- Cache Info for cpu${PRIME_CPU} ---" | tee -a "$LOG_FILE"
"${ADB_CMD[@]}" shell '
for idx in /sys/devices/system/cpu/cpu'"${PRIME_CPU}"'/cache/index*; do
    [ -d "$idx" ] || continue
    lvl=$(cat "$idx/level" 2>/dev/null || echo "?")
    typ=$(cat "$idx/type" 2>/dev/null || echo "?")
    sz=$(cat "$idx/size" 2>/dev/null || echo "restricted")
    line=$(cat "$idx/coherency_line_size" 2>/dev/null || echo "restricted")
    ways=$(cat "$idx/ways_of_associativity" 2>/dev/null || echo "restricted")
    echo "L${lvl} ${typ}: size=${sz}, line=${line}, ways=${ways}"
done
' | tee -a "$LOG_FILE"
fi

echo "" | tee -a "$LOG_FILE"
echo "=== Running Benchmarks (${RUN_PREFIX:-no taskset}) ===" | tee -a "$LOG_FILE"
for mode in "${MODES[@]}"; do
    echo "--- Mode: $mode ---" | tee -a "$LOG_FILE"
    "${ADB_CMD[@]}" shell "$RUN_PREFIX $REMOTE_BIN $mode" 2>&1 | tee -a "$LOG_FILE"
done

echo "" | tee -a "$LOG_FILE"
echo "=== Running simpleperf stat (${RUN_PREFIX:-no taskset}) ===" | tee -a "$LOG_FILE"
EVENTS="cpu-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses,dTLB-load-misses"
FALLBACK_EVENTS="cpu-cycles,instructions,raw-l1d-cache,raw-l1d-cache-refill"

for mode in "${MODES[@]}"; do
    echo "--- simpleperf: $mode ---" | tee -a "$LOG_FILE"
    if ! "${ADB_CMD[@]}" shell "$RUN_PREFIX simpleperf stat -e $EVENTS $REMOTE_BIN $mode" 2>&1 | tee -a "$LOG_FILE"; then
        echo "[INFO] Retrying with fallback events: $FALLBACK_EVENTS" | tee -a "$LOG_FILE"
        "${ADB_CMD[@]}" shell "$RUN_PREFIX simpleperf stat -e $FALLBACK_EVENTS $REMOTE_BIN $mode" 2>&1 | tee -a "$LOG_FILE" || true
    fi
done

echo "" | tee -a "$LOG_FILE"
echo "=== Done! Log saved to: $LOG_FILE ==="
echo "Remember to click 'End Session' on QDC to save your minutes!"
