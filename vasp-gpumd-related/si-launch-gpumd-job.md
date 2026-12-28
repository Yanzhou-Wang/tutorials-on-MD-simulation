# I. `run.in` generation

## II. single-point calc

```
cat > run.in << !
potential  ${nep_dest}

ensemble 	nve
time_step 	0
dump_thermo	1
dump_exyz   1
dump_restart 1
run  1
!
```
> `GPUMD`允许`time_step=0`这一极端情况。该情况的`run=1`后，粒子位置依然没有变。所以`dump_thermo`, `dump_exyz`等输出就是`model.xyz`的结果



# I. `sbatch` script

## II. DONG-FANG-HPC: GPU-based gpumd job

```
#!/bin/bash
code="/data/home/wangyanzhou/code_inst/GPUMD-4.8_260214/src/gpumd"

cat > submit-gpumd-job.sbatch <<!
#!/bin/sh
#SBATCH -N 1                    #1个节点
#SBATCH -n 1            #1个task. 在调用v100卡时，一个task默认分配3个cores
#SBATCH --ntasks-per-node=1     
#SBATCH --partition=v100      #v100/v100g32
#SBATCH --gres=gpu:1
#SBATCH --output=%j.out
#SBATCH --error=%j.err

ulimit -s unlimited
ulimit -l unlimited

module load cuda/12.5
$code
!
```

# I. `yasrun_with_gpu`： yassevers的8卡服务器提交作业需要调用在$HOME/.yasconf/yasfunclib.sh里的函数

写入到`$HOME/.yasconf/yasfunclib.sh`里的`yasrun_with_gpu`函数
```
#=========== GPU card evocation smartly ================
# === 简洁 GPU 分配：带锁避免并发撞卡 ===
# 判空闲阈值（可按需改）
IDLE_UTIL=51        # 利用率 < 51% 这里酌情修改
IDLE_MEM_MB=4500    # 显存 < 4500 MB， 这里酌情修改
SLEEP_SEC=10       # 没卡时等待间隔（秒）

# 列出所有 GPU 索引（0 1 2 ...）
function list_gpus() {
  nvidia-smi --query-gpu=index --format=csv,noheader,nounits 2>/dev/null
}

# 判断某张卡是否空闲：无计算进程 + 低利用率 + 低显存
function gpu_is_free() {
  local idx="$1"

  # 是否有计算进程
  local procs
  procs=$(nvidia-smi -i "$idx" --query-compute-apps=pid --format=csv,noheader 2>/dev/null \
          | sed '/^$/d' | wc -l)

  # 利用率 + 显存
  local line util used
  line=$(nvidia-smi -i "$idx" --query-gpu=utilization.gpu,memory.used \
         --format=csv,noheader,nounits 2>/dev/null) || return 1
  util=$(awk -F',' '{gsub(/ /,""); print $1}' <<<"$line")
  used=$(awk -F',' '{gsub(/ /,""); print $2}' <<<"$line")

  [[ "$procs" -eq 0 && "${util:-100}" -lt "$IDLE_UTIL" && "${used:-99999}" -lt "$IDLE_MEM_MB" ]]
}

# 对外：为某命令分配一张独占 GPU（用 flock 锁住对应 GPU 直到命令结束）
# 用法：
#   yasrun_with_gpu gpumd > gpumd.out &
# 或：
#   yasrun_with_gpu "gpumd -i in > out" &

function yasrun_with_gpu() {
  local cmd="$*"
  while :; do
    local gpus
    gpus=$(list_gpus)
    if [[ -z "$gpus" ]]; then
      echo "[GPU] 未检测到 GPU（nvidia-smi 不可用或无权限）；${SLEEP_SEC}s 后重试…" >&2
      sleep "$SLEEP_SEC"
      continue
    fi

    for g in $gpus; do
      local lock="/tmp/gpu.$g.lock"
      # 在当前 bash 进程用文件描述符持锁（不启子壳，函数可见）
      exec {lfd}> "$lock" || continue
      if flock -n "$lfd"; then
        if gpu_is_free "$g"; then
          export CUDA_VISIBLE_DEVICES="$g"
          echo "[GPU] Using GPU $g (util<${IDLE_UTIL}%, mem<${IDLE_MEM_MB}MB)"
          bash -lc "$cmd"
          local rc=$?
          flock -u "$lfd"
          exec {lfd}>&-
          return $rc
        fi
        flock -u "$lfd"
      fi
      exec {lfd}>&-
      # 拿不到该卡锁或该卡不空闲 → 试下一张
    done

    sleep "$SLEEP_SEC"
  done
}
#====================================================================================
```
