import torch
import torch_npu
import time  # 用于测量各步骤耗时


ckpt_path = "/data01/zouwentao/model/Doubao-1-6-M9-23B/saved_model/W8A8/model.pt"
start_time = time.time()
all_cpu_weights = torch.load(ckpt_path, map_location='cpu')
elapsed_0 = time.time() - start_time
print(f"Step 0: torch.load 耗时 {elapsed_0:.4f} 秒")
eid_current_rank = [22, 1, 8, 63, 4, 19, 6, 108]
real_weight_names = [
    "gpt.transformer.h.1.mlp.moe.experts.fc1",
    "gpt.transformer.h.1.mlp.moe.experts.fc1.input_smooth_qscale",
    "gpt.transformer.h.1.mlp.moe.experts.fc1.weight_qscale",
    "gpt.transformer.h.1.mlp.moe.experts.fc2",
    "gpt.transformer.h.1.mlp.moe.experts.fc2.input_smooth_qscale",
    "gpt.transformer.h.1.mlp.moe.experts.fc2.weight_qscale",
]

def get_tensor(name):
    if name not in all_cpu_weights.keys():
        raise ValueError

    return all_cpu_weights[name]

def get_expert_weight_old(real_weight_names, eid_current_rank):
    # FC 1
    fc1_weight_list = []
    fc1_weight_scale_list = []
    # FC 2
    fc2_weight_list = []
    fc2_weight_scale_list = []
    fc2_smooth_scale_list = []

    for eid in eid_current_rank:
        fc1_weight_list.append(get_tensor(real_weight_names[0])[eid])
        fc1_weight_scale_list.append(get_tensor(real_weight_names[1])[eid])

        fc2_weight_list.append(get_tensor(real_weight_names[3])[eid])
        fc2_weight_scale_list.append(get_tensor(real_weight_names[4])[eid])
        fc2_smooth_scale_list.append(get_tensor(real_weight_names[5])[eid])

    # fc1 weight
    fc1_weight_list_cat = torch.stack(fc1_weight_list, dim=0).contiguous()
    fc1_weight, fc1_extra_weight = torch.chunk(fc1_weight_list_cat, 2, dim=1)
    fc1_cat_weight = torch.cat([fc1_extra_weight, fc1_weight], dim=1).transpose(-2, -1).contiguous()

    # fc1 weight scale
    fc1_weight_scale_list_cat = torch.stack(fc1_weight_scale_list, dim=0).contiguous()
    fc1_weight_scale, fc1_extra_weight_scale = torch.chunk(fc1_weight_scale_list_cat, 2, dim=1)
    fc1_cat_weight_scale = torch.cat([fc1_extra_weight_scale, fc1_weight_scale], dim=1)

    # fc1 smooth scale
    fc1_smooth_scale = get_tensor(real_weight_names[2])
    if True:
        fc1_smooth_scale = 1 / (fc1_smooth_scale.to(torch.float32))
    else:
        fc1_smooth_scale = fc1_smooth_scale

    # fc2 weight
    fc2_weight_list_cat = torch.stack(fc2_weight_list, dim=0).contiguous()
    fc2_weight_list_cat = fc2_weight_list_cat.permute(0, 2, 1).contiguous()

    # fc2 weight scale
    fc2_weight_scale_list_cat = torch.stack(fc2_weight_scale_list, dim=0).contiguous().squeeze(0)

    # fc2 smooth scale
    fc2_smooth_scale_list_cat = torch.stack(fc2_smooth_scale_list, dim=0).contiguous()
    if True:
        fc2_smooth_scale_list_cat = 1.0 / (fc2_smooth_scale_list_cat.to(torch.float32))
    else:
        fc2_smooth_scale_list_cat = fc2_smooth_scale_list_cat

    return (
        fc1_cat_weight,
        fc1_cat_weight_scale,
        fc1_smooth_scale,
        fc2_weight_list_cat,
        fc2_weight_scale_list_cat,
        fc2_smooth_scale_list_cat,
    )

def get_expert_weight(real_weight_names, eid_current_rank):
    # -------------------------- FC1 权重处理（先处理所有专家，再选 eid）--------------------------
    # 获取所有专家的 FC1 权重并处理
    all_fc1_weight = get_tensor(real_weight_names[0])  # shape: [总专家数, ...]
    fc1_weight_all, fc1_extra_weight_all = torch.chunk(all_fc1_weight, 2, dim=1)  # 分割所有专家
    fc1_cat_weight_all = torch.cat([fc1_extra_weight_all, fc1_weight_all], dim=1).transpose(-2, -1).contiguous()  # 拼接并转置所有专家
    fc1_cat_weight = fc1_cat_weight_all[eid_current_rank]  # 选择目标 eid 专家

    # 获取所有专家的 FC1 权重缩放并处理
    all_fc1_scale = get_tensor(real_weight_names[1])  # [总专家数, ...]
    fc1_scale_all, fc1_extra_scale_all = torch.chunk(all_fc1_scale, 2, dim=1)  # 分割所有专家
    fc1_cat_scale_all = torch.cat([fc1_extra_scale_all, fc1_scale_all], dim=1)  # 拼接所有专家
    fc1_cat_weight_scale = fc1_cat_scale_all[eid_current_rank]  # 选择目标 eid 专家

    # FC1 平滑缩放（若为全局参数则直接处理，若为 per-expert 需选择 eid）
    fc1_smooth_scale = get_tensor(real_weight_names[2])
    if True:
        fc1_smooth_scale = 1 / (fc1_smooth_scale.to(torch.float32))
    # 若 fc1_smooth_scale 是 per-expert 权重，需添加选择逻辑：fc1_smooth_scale = fc1_smooth_scale[eid_current_rank]

    # -------------------------- FC2 权重处理（先处理所有专家，再选 eid）--------------------------
    # 获取所有专家的 FC2 权重并处理
    all_fc2_weight = get_tensor(real_weight_names[3])  # [总专家数, ...]
    fc2_weight_all_processed = all_fc2_weight.permute(0, 2, 1).contiguous()  # 转置所有专家
    fc2_weight_list_cat = fc2_weight_all_processed[eid_current_rank]  # 选择目标 eid 专家

    # 获取所有专家的 FC2 权重缩放并处理
    all_fc2_scale = get_tensor(real_weight_names[4])  # [总专家数, ...]
    fc2_weight_scale_list_cat = all_fc2_scale[eid_current_rank].contiguous().squeeze(0)  # 选择目标 eid 并保持原 squeeze 逻辑

    # 获取所有专家的 FC2 平滑缩放并处理
    all_fc2_smooth_scale = get_tensor(real_weight_names[5])  # [总专家数, ...]
    if True:
        all_fc2_smooth_scale = 1.0 / (all_fc2_smooth_scale.to(torch.float32))  # 处理所有专家
    fc2_smooth_scale_list_cat = all_fc2_smooth_scale[eid_current_rank]  # 选择目标 eid 专家

    return (
        fc1_cat_weight,
        fc1_cat_weight_scale,
        fc1_smooth_scale,
        fc2_weight_list_cat,
        fc2_weight_scale_list_cat,
        fc2_smooth_scale_list_cat,
    )

def rewrite_cpu_weight(all_cpu_weights):
    new_cpu_weights = {}
    real_weight_template = [
        "gpt.transformer.h.{layer_idx}.mlp.moe.experts.fc1",
        "gpt.transformer.h.{layer_idx}.mlp.moe.experts.fc1.input_smooth_qscale",
        "gpt.transformer.h.{layer_idx}.mlp.moe.experts.fc1.weight_qscale",
        "gpt.transformer.h.{layer_idx}.mlp.moe.experts.fc2",
        "gpt.transformer.h.{layer_idx}.mlp.moe.experts.fc2.input_smooth_qscale",
        "gpt.transformer.h.{layer_idx}.mlp.moe.experts.fc2.weight_qscale",
    ]

    # 遍历所有82层（假设层索引为0~81）
    for layer_idx in range(82):
        # 生成当前层的6个权重名称
        current_layer_weights = [name.format(layer_idx=layer_idx) for name in real_weight_template]
        
        # 处理当前层的每个权重并更新回all_cpu_weights
        for weight_idx, weight_name in enumerate(current_layer_weights):
            if weight_name not in all_cpu_weights:
                raise ValueError(f"层 {layer_idx} 的权重 {weight_name} 不存在于checkpoint中")
            
            original_weight = all_cpu_weights[weight_name]
            
            # 根据权重类型应用预处理（与get_expert_weight逻辑一致）
            if weight_idx == 0:  # fc1权重：分块拼接+转置
                w1, w2 = torch.chunk(original_weight, 2, dim=1)
                processed = torch.cat([w2, w1], dim=1).transpose(-2, -1).contiguous()
            elif weight_idx == 1:  # fc1输入平滑缩放：分块拼接
                s1, s2 = torch.chunk(original_weight, 2, dim=1)
                processed = torch.cat([s2, s1], dim=1).contiguous()
            elif weight_idx == 2:  # fc1权重缩放：取倒数
                processed = 1.0 / (original_weight.to(torch.float32))
            elif weight_idx == 3:  # fc2权重：维度转置
                processed = original_weight.permute(0, 2, 1).contiguous()
            elif weight_idx == 4:  # fc2输入平滑缩放：无需额外处理（直接使用原权重）
                processed = original_weight
            elif weight_idx == 5:  # fc2权重缩放：取倒数
                processed = 1.0 / (original_weight.to(torch.float32))
            
            # 更新预处理后的权重回all_cpu_weights
            # all_cpu_weights[weight_name] = processed
            new_cpu_weights[weight_name] = processed
    return new_cpu_weights

def get_new_expert_weight(real_weight_names, eid_current_rank, new_cpu_weights):
    fc1_cat_weight = new_cpu_weights[real_weight_names[0]][eid_current_rank]  # 选择目标 eid 专家
    fc1_cat_weight_scale = new_cpu_weights[real_weight_names[1]][eid_current_rank]  # 选择目标 eid 专家
    fc1_smooth_scale = new_cpu_weights[real_weight_names[2]]  # 选择目标 eid 专家
    fc2_weight_list_cat = new_cpu_weights[real_weight_names[3]][eid_current_rank]  # 选择目标 eid 专家
    fc2_weight_scale_list_cat = new_cpu_weights[real_weight_names[4]][eid_current_rank]  # 选择目标 eid 专家
    fc2_smooth_scale_list_cat = new_cpu_weights[real_weight_names[5]][eid_current_rank]  # 选择目标 eid 专家
    
    return (
        fc1_cat_weight,
        fc1_cat_weight_scale,
        fc1_smooth_scale,
        fc2_weight_list_cat,
        fc2_weight_scale_list_cat,
        fc2_smooth_scale_list_cat,
    )

# 测试等价性并添加耗时打点
# Step 1: 原始旧函数执行耗时
start_time = time.time()
original_output = get_expert_weight_old(real_weight_names, eid_current_rank)
elapsed_1 = time.time() - start_time
print(f"Step 1: get_expert_weight_old 耗时 {elapsed_1:.4f} 秒")

# Step 2: 重构后函数执行耗时
start_time = time.time()
output = get_expert_weight(real_weight_names, eid_current_rank)
elapsed_2 = time.time() - start_time
print(f"Step 2: get_expert_weight 耗时 {elapsed_2:.4f} 秒")

# Step 3: 重写所有层权重耗时
start_time = time.time()
new_cpu_weights = rewrite_cpu_weight(all_cpu_weights)
elapsed_3 = time.time() - start_time
print(f"Step 3: rewrite_cpu_weight 耗时 {elapsed_3:.4f} 秒")

# Step 4: 新函数（基于预处理权重）执行耗时
start_time = time.time()
new_output = get_new_expert_weight(real_weight_names, eid_current_rank, new_cpu_weights)
elapsed_4 = time.time() - start_time
print(f"Step 4: get_new_expert_weight 耗时 {elapsed_4:.4f} 秒")


for o, n in zip(original_output, new_output):
    assert torch.allclose(o, n), "结果不等价！"

assert all(torch.allclose(o, n) for o, n in zip(original_output, new_output)), "结果不等价！"

print("测试通过！")

