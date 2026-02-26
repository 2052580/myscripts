      
import torch
import numpy as np
import json
import os
import matplotlib.pyplot as plt

path = "/data01/zouwentao/test_temp/xpu_gpt/log_eplb/usage_nopad/"

# ==== 配置 ====
# USAGE_DIR = path + "usage"       # 存放 eplb_usage_rank_{rankid}.pt
USAGE_DIR = path       # 存放 eplb_usage_rank_{rankid}.pt
OUTPUT_JSON_A = path + "expert_map_unlimited.json"
OUTPUT_JSON_B = path + "expert_map_fixed.json"
NUM_RANKS = 16              # 采集的统计 rank 数
NUM_GPUS_TARGET = 16        # 均衡到几张卡
NUM_EXPERT_REPLICAS_PER_RANK = 1

# === Step 1: 读取全局专家负载 ===
usage_per_rank = []
for rank in range(NUM_RANKS):
    file_path = os.path.join(USAGE_DIR, f"eplb_usage_rank_{rank}.pt")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到文件: {file_path}")
    data = torch.load(file_path, map_location="cpu")  # (num_layers, num_experts_total)
    usage_per_rank.append(data.numpy())

usage_per_rank = np.stack(usage_per_rank)   # shape: (NUM_RANKS, num_layers, num_experts_total)
num_layers = usage_per_rank.shape[1]
num_experts_total = usage_per_rank.shape[2]
experts_per_gpu = num_experts_total // NUM_GPUS_TARGET
assert num_experts_total % NUM_GPUS_TARGET == 0

print(f"共 {num_layers} 层, 每层 {num_experts_total} 专家, 均衡到 {NUM_GPUS_TARGET} 张卡, 每卡 {experts_per_gpu} 专家")

# 所有 rank 累加 = 全局负载
usage_total = usage_per_rank.sum(axis=0)  # shape: (num_layers, num_experts_total)

# === Step 2: 两种负载均衡算法 ===
def balance_layer_unlimited(usage_vec, num_gpus):
    """
    贪心负载均衡，不限制每卡专家数
    """
    expert_ids = np.arange(len(usage_vec))
    sorted_ids = expert_ids[np.argsort(-usage_vec)]
    gpu_loads = [0] * num_gpus
    gpu_experts = [[] for _ in range(num_gpus)]
    for eid in sorted_ids:
        target_gpu = min(range(num_gpus), key=lambda g: gpu_loads[g])
        gpu_experts[target_gpu].append(int(eid))
        gpu_loads[target_gpu] += usage_vec[eid]
    return {str(g): gpu_experts[g] for g in range(num_gpus)}

import numpy as np

def balance_layer_with_replicas_rr(
    usage_vec, 
    num_gpus, 
    experts_per_gpu, 
    allow_replicas=False
):
    total_slots = num_gpus * experts_per_gpu
    num_experts = len(usage_vec)
    expert_ids = np.arange(num_experts)
    expert_replica_count = {eid: 0 for eid in expert_ids}
    gpu_experts = [[] for _ in range(num_gpus)]
    gpu_loads = [0.0] * num_gpus

    # Step 1: 初次分配 (Round-Robin 按 load)
    sorted_ids = expert_ids[np.argsort(-usage_vec)]
    gpu_idx = 0
    for eid in sorted_ids:
        gpu_experts[gpu_idx].append(int(eid))
        expert_replica_count[eid] += 1
        gpu_loads[gpu_idx] += usage_vec[eid]
        gpu_idx = (gpu_idx + 1) % num_gpus

    # Step 2: 副本分配
    used_slots = sum(len(l) for l in gpu_experts)
    free_slots = total_slots - used_slots

    if allow_replicas and free_slots > 0:
        sorted_by_load = sorted(expert_ids, key=lambda e: usage_vec[e], reverse=True)
        while free_slots > 0:
            placed = False
            for eid in sorted_by_load:
                possible_gpus = [g for g in range(num_gpus) 
                                 if eid not in gpu_experts[g] and len(gpu_experts[g]) < experts_per_gpu]
                if not possible_gpus:
                    continue
                target_gpu = min(possible_gpus, key=lambda g: gpu_loads[g])
                gpu_experts[target_gpu].append(int(eid))
                expert_replica_count[eid] += 1
                gpu_loads[target_gpu] += usage_vec[eid] / expert_replica_count[eid]
                free_slots -= 1
                placed = True
                if free_slots == 0:
                    break
            if not placed:
                break

    # Print layout
    print("\n--- Load Distribution per GPU ---")
    for i in range(num_gpus):
        experts_on_gpu = gpu_experts[i]
        expert_loads_on_gpu = [usage_vec[e] / expert_replica_count[e] for e in experts_on_gpu]
        print(f"GPU {i}:")
        print(f"  - Experts IDs: {experts_on_gpu}")
        print(f"  - Loads per Expert: {['%.2f' % l for l in expert_loads_on_gpu]}")
        print(f"  - Total Load: {sum(expert_loads_on_gpu):.2f}")
    print("---------------------------------\n")

    return {str(g): gpu_experts[g] for g in range(num_gpus)}


# === Step 3: log2phy 映射 ===
def make_log2phy_from_placements(placements):
    log2phy = [[0, 0] for _ in range(num_experts_total)]
    for gpu_id_str in placements:
        gpu_id = int(gpu_id_str)
        for idx, logic_eid in enumerate(placements[gpu_id_str]):
            phy_id = gpu_id * experts_per_gpu + idx
            log2phy[logic_eid] = [1, phy_id]
    return log2phy

# === Step 4: 统计方法 ===
def analyze(load_mat, label):
    max_load = load_mat.max(axis=1)
    min_load = load_mat.min(axis=1)
    gap = max_load - min_load
    std = load_mat.std(axis=1)
    print(f"\n=== {label} ===")
    print(f"平均最大负载: {max_load.mean():.2f}")
    print(f"平均最小负载: {min_load.mean():.2f}")
    print(f"平均极差: {gap.mean():.2f}")
    print(f"平均标准差: {std.mean():.2f}")
    return gap, std

def calc_loads(usage_vec_per_layer, placements_all):
    loads = []
    for layer in range(num_layers):
        usage_vec = usage_vec_per_layer[layer]
        gpu_loads = []
        for gpu_id_str in placements_all[str(layer)]:
            ids = placements_all[str(layer)][gpu_id_str]
            gpu_loads.append(usage_vec[ids].sum())
        loads.append(gpu_loads)
    return np.array(loads)  # shape: (num_layers, num_gpus)


import numpy as np


def balance_layer_top1_with_m_replicas_new(
    usage_vec, 
    num_gpus, 
    experts_per_gpu, 
    m               # top 1 专家的额外副本数
):
    """
    n = 1，只选 top1 专家，额外 m 个副本。
    全局排布：将 top1 专家拆成 (m+1) 个平分负载的虚拟专家，一起均衡分配。
    多打印一个顺序分配的最大负载，用于对比提升效果。
    """
    num_experts = len(usage_vec)
    expert_ids = np.arange(num_experts)
    
    # 找 top1
    top1_expert = int(np.argmax(usage_vec))
    top1_load = usage_vec[top1_expert]

    # 构造需要分配的专家列表
    experts_to_assign = []
    loads_to_assign = []
    expert_map = []  # 虚拟专家 -> 原专家 ID

    for eid in expert_ids:
        if eid == top1_expert:
            for _ in range(m+1):  # 主本+副本平分负载
                experts_to_assign.append(eid)
                loads_to_assign.append(top1_load / (m+1))
                expert_map.append(eid)
        else:
            experts_to_assign.append(eid)
            loads_to_assign.append(usage_vec[eid])
            expert_map.append(eid)

    # -------- ① 顺序分配（baseline） --------
    gpu_experts_seq = [[] for _ in range(num_gpus)]
    gpu_loads_seq = [0.0] * num_gpus
    for eid, load, orig_id in zip(experts_to_assign, loads_to_assign, expert_map):
        possible_gpus = [g for g in range(num_gpus) if orig_id not in gpu_experts_seq[g] and len(gpu_experts_seq[g]) < experts_per_gpu]
        if not possible_gpus:
            continue
        target_gpu = min(possible_gpus, key=lambda g: len(gpu_experts_seq[g]))  # 顺序轮转填
        gpu_experts_seq[target_gpu].append(orig_id)
        gpu_loads_seq[target_gpu] += load
    max_load_seq = max(gpu_loads_seq)

    # -------- ② 全局均衡分配 --------
    sorted_idx = np.argsort(-np.array(loads_to_assign))
    gpu_experts = [[] for _ in range(num_gpus)]
    gpu_loads = [0.0] * num_gpus
    for idx in sorted_idx:
        eid = experts_to_assign[idx]
        load = loads_to_assign[idx]
        possible_gpus = [g for g in range(num_gpus) if eid not in gpu_experts[g] and len(gpu_experts[g]) < experts_per_gpu]
        if not possible_gpus:
            continue
        target_gpu = min(possible_gpus, key=lambda g: gpu_loads[g])
        gpu_experts[target_gpu].append(eid)
        gpu_loads[target_gpu] += load

    # 统计副本数（原专家ID级别）
    replica_counts = {}
    for g in range(num_gpus):
        for e in gpu_experts[g]:
            replica_counts[e] = replica_counts.get(e, 0) + 1

    # -------- 打印信息 --------
    print(f"Top1 Expert ID: {top1_expert}, 原始负载: {top1_load:.2f}, 副本数 m = {m} (总出现次数: {m+1})")
    print(f"顺序分配最大负载: {max_load_seq:.2f}")
    reduction_value = max_load_seq - max(gpu_loads)
    reduction_percentage = (reduction_value / max_load_seq * 100) if max_load_seq > 0 else 0
    print(f"分配后最大负载: {max(gpu_loads):.2f}  (降低 {reduction_value:.2f}, 降幅 {reduction_percentage:.2f}%)\n")

    print("--- Load Distribution per GPU ---")
    for i in range(num_gpus):
        experts_on_gpu = gpu_experts[i]
        expert_actual_loads = [usage_vec[e] / replica_counts[e] for e in experts_on_gpu]
        expert_load_pairs = [f"{eid}({load:.2f})" for eid, load in zip(experts_on_gpu, expert_actual_loads)]
        print(f"GPU {i}:")
        print(f"  - Experts IDs (load): {expert_load_pairs}")
        print(f"  - Total Load: {sum(expert_actual_loads):.2f}")
    print("---------------------------------\n")
    
    return {str(g): gpu_experts[g] for g in range(num_gpus)}, reduction_percentage


import numpy as np

import numpy as np

import numpy as np

def balance_layer_topN_with_replicas(
    usage_vec, 
    num_gpus, 
    experts_per_gpu, 
    top_n,         # TopN个专家
    m_each         # 每个Top专家的额外副本数
):
    """
    Top-N Experts 副本全局均衡分配
    usage_vec: ndarray，每个expert的原始负载
    num_gpus: GPU数量
    experts_per_gpu: 每卡容量
    top_n: 取负载最大的前N个专家来分副本
    m_each: 每个Top专家的额外副本数
    """
    num_experts = len(usage_vec)
    expert_ids = np.arange(num_experts)

    # ---------- 原始 baseline（无副本，顺序分配） ----------
    gpu_experts_seq_orig = [[] for _ in range(num_gpus)]
    gpu_loads_seq_orig = [0.0] * num_gpus
    for eid in expert_ids:  # 按编号顺序分配
        possible_gpus = [g for g in range(num_gpus) if len(gpu_experts_seq_orig[g]) < experts_per_gpu]
        target_gpu = min(possible_gpus, key=lambda g: len(gpu_experts_seq_orig[g]))
        gpu_experts_seq_orig[target_gpu].append(eid)
        gpu_loads_seq_orig[target_gpu] += usage_vec[eid]
    max_load_seq_orig = max(gpu_loads_seq_orig)

    # ---------- 构造“副本化任务” ----------
    sorted_ids = expert_ids[np.argsort(-usage_vec)]
    top_experts = sorted_ids[:top_n]  # 保持顺序的 array

    experts_to_assign = []
    loads_to_assign = []
    expert_map = []
    for eid in expert_ids:
        if eid in top_experts:
            total_copies = m_each + 1
            for _ in range(total_copies):
                experts_to_assign.append(eid)
                loads_to_assign.append(usage_vec[eid] / total_copies)
                expert_map.append(eid)
        else:
            experts_to_assign.append(eid)
            loads_to_assign.append(usage_vec[eid])
            expert_map.append(eid)

    # ---------- 全局均衡分配（优化策略） ----------
    sorted_idx = np.argsort(-np.array(loads_to_assign))
    gpu_experts = [[] for _ in range(num_gpus)]
    gpu_loads = [0.0] * num_gpus

    for idx in sorted_idx:
        orig_id = expert_map[idx]
        load = loads_to_assign[idx]
        possible_gpus = [
            g for g in range(num_gpus)
            if orig_id not in gpu_experts[g] and len(gpu_experts[g]) < experts_per_gpu
        ]
        if not possible_gpus:
            continue
        target_gpu = min(possible_gpus, key=lambda g: (gpu_loads[g], len(gpu_experts[g])))
        gpu_experts[target_gpu].append(orig_id)
        gpu_loads[target_gpu] += load

    # ---------- 统计副本数 & 计算最终负载 ----------
    replica_counts = {}
    for experts in gpu_experts:
        for e in experts:
            replica_counts[e] = replica_counts.get(e, 0) + 1

    final_loads = [
        sum(usage_vec[e] / replica_counts[e] for e in experts)
        for experts in gpu_experts
    ]

    # ---------- 打印 ----------
    reduction_value = max_load_seq_orig - max(final_loads)
    reduction_percentage = (reduction_value / max_load_seq_orig * 100) if max_load_seq_orig > 0 else 0

    # 构造带原始负载的 Top-N 列表
    top_expert_pairs = [f"{eid}({usage_vec[eid]:.2f})" for eid in top_experts]

    print(f"Top-N Experts: {top_expert_pairs}, 每人副本数 m = {m_each} (总出现次数 = m+1)")
    print(f"原始顺序分配最大负载: {max_load_seq_orig:.2f}")
    print(f"分配后最大负载: {max(final_loads):.2f}  (降低 {reduction_value:.2f}, 降幅 {reduction_percentage:.2f}%)\n")

    print("--- Load Distribution per GPU ---")
    for i in range(num_gpus):
        experts_on_gpu = gpu_experts[i]
        expert_actual_loads = [usage_vec[e] / replica_counts[e] for e in experts_on_gpu]
        expert_load_pairs = [f"{eid}({load:.2f})" for eid, load in zip(experts_on_gpu, expert_actual_loads)]
        print(f"GPU {i}:")
        print(f"  - Experts IDs (load): {expert_load_pairs}")
        print(f"  - Total Load: {sum(expert_actual_loads):.2f} (Count: {len(experts_on_gpu)})")
    print("---------------------------------\n")

    return {str(g): gpu_experts[g] for g in range(num_gpus)}, reduction_percentage


def balance_layer_top1_with_m_replicas_baseline(
    usage_vec, 
    num_gpus, 
    experts_per_gpu, 
    m               # top 1 专家的额外副本数
):
    """
    n = 1，只选 top1 专家，额外 m 个副本。
    全局排布：将 top1 专家拆成 (m+1) 个平分负载的虚拟专家，一起均衡分配。
    """
    num_experts = len(usage_vec)
    expert_ids = np.arange(num_experts)
    
    # 找 top1
    top1_expert = int(np.argmax(usage_vec))
    top1_load = usage_vec[top1_expert]

    # 构造需要分配的专家列表
    experts_to_assign = []
    loads_to_assign = []
    expert_map = []  # 每个虚拟专家对应的原专家 ID

    for eid in expert_ids:
        if eid == top1_expert:
            for _ in range(m+1):  # 主本+副本平分负载
                experts_to_assign.append(eid)
                loads_to_assign.append(top1_load / (m+1))
                expert_map.append(eid)
        else:
            experts_to_assign.append(eid)
            loads_to_assign.append(usage_vec[eid])
            expert_map.append(eid)

    # 按负载排序分配
    sorted_idx = np.argsort(-np.array(loads_to_assign))
    
    gpu_experts = [[] for _ in range(num_gpus)]
    gpu_loads = [0.0] * num_gpus

    for idx in sorted_idx:
        eid = experts_to_assign[idx]         # 原专家 ID
        load = loads_to_assign[idx]          # 该虚拟专家负载
        # 限制：同一GPU不能放重复 expert
        possible_gpus = [g for g in range(num_gpus) if eid not in gpu_experts[g] and len(gpu_experts[g]) < experts_per_gpu]
        if not possible_gpus:
            continue
        # 找当前总负载最小的卡
        target_gpu = min(possible_gpus, key=lambda g: gpu_loads[g])
        gpu_experts[target_gpu].append(eid)
        gpu_loads[target_gpu] += load

    # 统计每个专家的副本数（原ID级别）
    replica_counts = {}
    for g in range(num_gpus):
        for e in gpu_experts[g]:
            replica_counts[e] = replica_counts.get(e, 0) + 1

    # --- 打印信息 ---
    print(f"Top1 Expert ID: {top1_expert}, 原始负载: {top1_load:.2f}")
    print(f"副本数 m = {m} (总出现次数: {m+1})")
    print(f"分配后最大负载: {max(gpu_loads):.2f}\n")

    print("--- Load Distribution per GPU ---")
    for i in range(num_gpus):
        experts_on_gpu = gpu_experts[i]
        # 每个专家的实际分摊负载（原负载 / 总副本数）
        expert_actual_loads = [usage_vec[e] / replica_counts[e] for e in experts_on_gpu]
        expert_load_pairs = [f"{eid}({load:.2f})" for eid, load in zip(experts_on_gpu, expert_actual_loads)]
        
        print(f"GPU {i}:")
        print(f"  - Experts IDs (load): {expert_load_pairs}")
        print(f"  - Total Load: {sum(expert_actual_loads):.2f}")
    print("---------------------------------\n")

    return {str(g): gpu_experts[g] for g in range(num_gpus)}

# === Step 5: 执行两种均衡 ===
placements_A = {}
log2phy_A = {}
placements_B = {}
log2phy_B = {}
placements_C = {}
log2phy_C = {}

reduction_percentages_B = []
reduction_percentages_C = []

for layer in range(num_layers):
    usage_vec = usage_total[layer]
    # # A
    # pl_A = balance_layer_unlimited(usage_vec, NUM_GPUS_TARGET)
    # placements_A[str(layer)] = pl_A
    # log2phy_A[str(layer)] = make_log2phy_from_placements(pl_A)
    # # B
    # pl_B = balance_layer_with_replicas_rr(usage_vec, NUM_GPUS_TARGET, experts_per_gpu + NUM_EXPERT_REPLICAS_PER_RANK, allow_replicas=True)

    # pl_B, reduction_percentage_B = balance_layer_top1_with_m_replicas_new(usage_vec, NUM_GPUS_TARGET, 
    #                                         experts_per_gpu + NUM_EXPERT_REPLICAS_PER_RANK,
    #                                         NUM_EXPERT_REPLICAS_PER_RANK*NUM_GPUS_TARGET)
    # reduction_percentages_B.append(reduction_percentage_B)

    top_n=2
    pl_C, reduction_percentage_C = balance_layer_topN_with_replicas(usage_vec, NUM_GPUS_TARGET, 
                                            experts_per_gpu + NUM_EXPERT_REPLICAS_PER_RANK,
                                            top_n,
                                            NUM_EXPERT_REPLICAS_PER_RANK*NUM_GPUS_TARGET//top_n)
    reduction_percentages_C.append(reduction_percentage_C)


# # === Step 6: 保存两个JSON ===
# map_A = {
#     "num_layers": num_layers,
#     "num_experts": num_experts_total,
#     "placements": placements_A,
#     "log2phy": log2phy_A
# }
# map_B = {
#     "num_layers": num_layers,
#     "num_experts": num_experts_total,
#     "placements": placements_B,
#     "log2phy": log2phy_B
# }

# with open(OUTPUT_JSON_A, "w") as f:
#     json.dump(map_A, f, indent=2)
# with open(OUTPUT_JSON_B, "w") as f:
#     json.dump(map_B, f, indent=2)
# print(f"✅ JSON已生成: {OUTPUT_JSON_A}, {OUTPUT_JSON_B}")

# === Step 7: 均衡效果分析 ===
# 原始情况（假设专家按ID连续分配）
# before_loads = []
# for layer in range(num_layers):
#     gpu_loads = []
#     for g in range(NUM_GPUS_TARGET):
#         ids = list(range(g*experts_per_gpu, (g+1)*experts_per_gpu))
#         gpu_loads.append(usage_total[layer, ids].sum())
#     before_loads.append(gpu_loads)
# before_loads = np.array(before_loads)

# after_loads_A = calc_loads(usage_total, placements_A)
# after_loads_B = calc_loads(usage_total, placements_B)

# gap_before, std_before = analyze(before_loads, "均衡前(原分配)")
# gap_A, std_A = analyze(after_loads_A, "A: 负载优先(数量不限)")
# gap_B, std_B = analyze(after_loads_B, "B: 固定专家数")

if reduction_percentages_B:
    average_reduction_B = np.mean(reduction_percentages_B)
    print(f"\n=== B策略平均负载降幅 ===")
    print(f"平均降幅: {average_reduction_B:.2f}%")
if reduction_percentages_C:
    average_reduction_C = np.mean(reduction_percentages_C)
    print(f"\n=== C策略平均负载降幅 ===")
    print(f"平均降幅: {average_reduction_C:.2f}%")
else:
    print("\n=== C策略平均负载降幅 ===")
    print("未能计算平均降幅，因为没有收集到数据。")

# improve_gap_A = (gap_before.mean() - gap_A.mean()) / gap_before.mean() * 100
# improve_std_A = (std_before.mean() - std_A.mean()) / std_before.mean() * 100
# improve_gap_B = (gap_before.mean() - gap_B.mean()) / gap_before.mean() * 100
# improve_std_B = (std_before.mean() - std_B.mean()) / std_before.mean() * 100

# print(f"\n改善率: A 极差 {improve_gap_A:.2f}%, 标准差 {improve_std_A:.2f}%")
# print(f"改善率: B 极差 {improve_gap_B:.2f}%, 标准差 {improve_std_B:.2f}%")

# # === Step 8: 画图对比 ===
# plt.figure(figsize=(14,6))
# plt.subplot(1,2,1)
# plt.plot(gap_before, label="均衡前")
# plt.plot(gap_A, label="A: 负载优先")
# plt.plot(gap_B, label="B: 固定数")
# plt.xlabel("层号")
# plt.ylabel("负载极差")
# plt.title("每层负载极差对比")
# plt.legend()

# plt.subplot(1,2,2)
# plt.plot(std_before, label="均衡前")
# plt.plot(std_A, label="A: 负载优先")
# plt.plot(std_B, label="B: 固定数")
# plt.xlabel("层号")
# plt.ylabel("标准差")
# plt.title("每层负载标准差对比")
# plt.legend()

# plt.tight_layout()
# plt.savefig("./log_eplb/balance_comparison_AB.png", dpi=150)
# plt.show()
# print("📊 可视化已保存: balance_comparison_AB.png")

    