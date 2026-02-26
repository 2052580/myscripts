import random

def find_expert_placement(E, N, T, SLOT=5):
    total_slots = N * SLOT
    if E > total_slots:
        raise ValueError(f"专家数量{E}超过总槽位数{total_slots}")

    replication_factors = [1] * E
    remaining_slots = total_slots - E

    if remaining_slots > 0:
        total_tokens = sum(T)
        if total_tokens == 0:
            base_add, extra = divmod(remaining_slots, E)
            add_slots = [base_add] * E
            for i in range(extra):
                add_slots[i] += 1
        else:
            quotas = [(t / total_tokens) * remaining_slots for t in T]
            
            add_slots = [int(q) for q in quotas]
            
            num_to_distribute_by_remainder = remaining_slots - sum(add_slots)
            
            remainders = [(quotas[i] - add_slots[i], i) for i in range(E)]
            
            remainders.sort(key=lambda x: x[0], reverse=True)

            for i in range(num_to_distribute_by_remainder):
                expert_index_to_increment = remainders[i][1]
                add_slots[expert_index_to_increment] += 1
        
        for i in range(E):
            replication_factors[i] += add_slots[i]

# ''' ========== 仅按weight从大到小排序 ========== '''

    # expert_instances = []
    # for i in range(E):
    #     weight = T[i] / replication_factors[i] if replication_factors[i] > 0 else 0
    #     for _ in range(replication_factors[i]):
    #         expert_instances.append({'id': i, 'weight': weight})
    
    # expert_instances.sort(key=lambda x: x['weight'], reverse=True)

# ''' ========== 仅按weight从大到小排序 ========== '''

# '''分两步排序，第一步：拆分第一份实例和冗余实例，第二步：分别排序后合并'''

    # ========== 第一步：拆分第一份实例和冗余实例 ==========
    primary_instances = []   # 存储所有专家的第一份实例
    redundant_instances = [] # 存储所有专家的冗余实例
    for i in range(E):
        weight = T[i] / replication_factors[i] if replication_factors[i] > 0 else 0
        for copy_idx in range(replication_factors[i]):
            instance = {'id': i, 'weight': weight}
            if copy_idx == 0:
                # 第一份实例加入primary列表
                primary_instances.append(instance)
            else:
                # 冗余实例加入redundant列表
                redundant_instances.append(instance)
    
    # ========== 第二步：分别排序后合并 ==========
    # 1. 第一份实例按weight降序排序
    primary_instances.sort(key=lambda x: x['weight'], reverse=True)
    # 2. 冗余实例按weight降序排序
    redundant_instances.sort(key=lambda x: x['weight'], reverse=True)
    # 3. 合并：先排好的第一份实例 + 后排好的冗余实例
    expert_instances = primary_instances + redundant_instances

# '''分两步排序，第一步：拆分第一份实例和冗余实例，第二步：分别排序后合并'''


    gpu_placements = [[] for _ in range(N)]
    gpu_loads = [0.0] * N

    for instance in expert_instances:
        best_gpu_index = -1
        min_load = float('inf')
        
        for j in range(N):
            if len(gpu_placements[j]) < SLOT:
                has_same = False
                for expert_id in gpu_placements[j]:
                    if expert_id == instance['id']:
                        has_same = True
                        break
                
                if gpu_loads[j] < min_load and not has_same:
                    min_load = gpu_loads[j]
                    best_gpu_index = j
        
        if best_gpu_index == -1:
            raise RuntimeError("没有找到可用的GPU槽位")
        
        gpu_placements[best_gpu_index].append(instance['id'])
        gpu_loads[best_gpu_index] += instance['weight']

    return gpu_placements, gpu_loads, replication_factors

# ===================== 测试用例 =====================
if __name__ == "__main__":
    # 1. 设置测试参数
    E = 128  # 专家数量
    N = 64   # GPU卡数
    SLOT = 3 # 每张卡的槽位数
    random.seed(12)  # 设置随机种子，保证结果可复现
    # 生成128个100到1000之间的随机整数作为负载数据
    T = [random.randint(100, 10000) for _ in range(E)]
    
    # 2. 调用函数并捕获可能的异常
    try:
        placements, loads, replication = find_expert_placement(E, N, T, SLOT)
        
        # 3. 验证结果的正确性
        print("=" * 70)
        print("测试参数验证:")
        print(f"- 专家数量 E: {E}")
        print(f"- GPU卡数 N: {N}")
        print(f"- 单卡槽位数 SLOT: {SLOT}")
        print(f"- 总槽位数: {N * SLOT}")
        print(f"- 负载数据T的范围: {min(T)} ~ {max(T)}")
        print(f"- 负载数据T的总和: {sum(T)}")
        print("=" * 70)
        
        # 4. 输出关键结果
        print("核心结果验证:")
        # 验证每张卡的专家数量不超过槽位数
        max_experts_per_gpu = max(len(gpu) for gpu in placements)
        print(f"- 单卡最多专家数: {max_experts_per_gpu} (应等于{SLOT})")
        
        # 验证总专家实例数等于总槽位数
        total_expert_instances = sum(len(gpu) for gpu in placements)
        print(f"- 总专家实例数: {total_expert_instances} (应等于{N*SLOT})")
        
        # 验证复制因子的总和等于总槽位数
        sum_replication = sum(replication)
        print(f"- 复制因子总和: {sum_replication} (应等于{N*SLOT})")
        
        # 计算负载相关指标（新增峰均比）
        min_load = min(loads)
        max_load = max(loads)
        avg_load = sum(loads) / len(loads)
        # 负载峰均比 = 最高负载 / 平均负载
        peak_to_average_ratio = max_load / avg_load
        
        print(f"- GPU负载范围: {min_load:.2f} ~ {max_load:.2f} (平均值: {avg_load:.2f})")
        print(f"- 负载波动幅度: {((max_load - min_load) / avg_load * 100):.2f}%")
        print(f"- 负载峰均比 (最高/平均): {peak_to_average_ratio:.4f}")  # 新增峰均比输出
        print("=" * 70)
        
        # 5. 输出前5张卡的放置详情（示例）
        print("前5张卡的专家放置详情:")
        for i in range(N):
            print(f"GPU {i}: 专家ID={placements[i]}, 负载={loads[i]:.2f}")
            
        # 6. 输出负载最高的卡的信息（辅助分析峰均比）
        max_load_index = loads.index(max_load)
        print("=" * 70)
        print(f"负载最高的GPU信息:")
        print(f"- GPU编号: {max_load_index}")
        print(f"- 负载值: {max_load:.2f}")
        print(f"- 放置的专家ID: {placements[max_load_index]}")
        print("=" * 70)
            
    except ValueError as e:
        print(f"值错误: {e}")
    except RuntimeError as e:
        print(f"运行时错误: {e}")
    except Exception as e:
        print(f"未知错误: {e}")