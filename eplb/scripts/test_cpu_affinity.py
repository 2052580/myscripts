import psutil
import os

# 进程 ID（可替换为目标进程 ID）
pid = os.getpid()
proc = psutil.Process(pid)
# 获取进程的 CPU 亲和性
affinity = proc.cpu_affinity()
print(f"进程 {pid} 的 CPU 亲和性: {type(affinity)}")

import multiprocessing
num_cores = multiprocessing.cpu_count()
cpu_core = max(0, min(num_cores - 1, 4 + (0 % 4)))
print(f"进程 {num_cores} 的 CPU 亲和性: {cpu_core}")
