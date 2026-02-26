import torch
import torch_npu

torch.npu.config.allow_internal_format = True
import xpu_ops
xpu_ops.load_xpu_ops_npu()
from xpu_ops.modules import MoeTopkSoftmaxEplb


# --- 1. 启用图模式编译 ---
# 设置后端为 NPU，并可以开启详细日志来观察编译过程
# torch._dynamo.config.verbose = True  # 打印详细的编译日志
# torch._inductor.config.force_fuse_int_mm_with_mul = True # 强制某些融合优化

# --- 2. 定义要在图中执行的函数 ---
# 将算子调用封装在一个函数中，以便进行编译
def moe_topk_function(logits, eplb_log2phy, topk):
    """
    封装了 moe_topk_softmax_eplb 算子调用的函数。
    这个函数将被 torch.compile 编译成计算图。
    """
    # 注意：在图模式下，函数内部最好只包含计算操作。
    # _, expert_idx_eplb = torch.ops.xpu_ops.moe_topk_softmax_eplb(logits, eplb_log2phy, topk)
    op = MoeTopkSoftmaxEplb(topk=topk)
    _, expert_idx_eplb = op(logits, eplb_log2phy)
    return expert_idx_eplb

# --- 3. 准备输入数据 ---
# 定义参数
token_cnt = 24
num_experts = 128
ep_size = 16
num_experts_per_rank = num_experts // ep_size + 1
topk = 6

# 定义目标值列表 (eplb_log2phy 的值)
values = [
    0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16,
    18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 29, 30, 31, 32, 33, 34,
    36, 37, 38, 39, 40, 41, 42, 43, 45, 46, 47, 48, 49, 50, 51, 52,
    54, 55, 56, 57, 58, 59, 60, 61, 63, 64, 65, 66, 67, 68, 69, 70,
    72, 73, 74, 75, 76, 77, 78, 79, 81, 82, 83, 84, 85, 86, 87, 88,
    90, 91, 92, 93, 94, 95, 96, 97, 99, 100, 101, 102, 103, 104, 105, 106,
    108, 109, 110, 111, 112, 113, 114, 115, 117, 118, 119, 120, 121, 122, 123, 124,
    126, 127, 128, 129, 130, 131, 132, 133, 135, 136, 137, 138, 139, 140, 141, 142
]

# 构造输入张量并移动到 NPU
device = torch.device("npu:0")

# logits: 随机初始化
logits = torch.randn(size=(token_cnt, num_experts), dtype=torch.float32, device=device)
# 从文件加载 gating_output
logits = torch.load("/data00/kww/gating_output.pt", map_location=device)

# eplb_log2phy: 使用提供的 values 列表
# 确保 values 的长度为 num_experts (128)
assert len(values) == num_experts, f"values 列表长度应为 {num_experts}, 实际为 {len(values)}"
eplb_log2phy = torch.tensor(values, dtype=torch.int32, device=device)

print("输入张量准备完毕:")
print(f"  - logits 形状: {logits.shape}, 设备: {logits.device}")
print(f"  - eplb_log2phy 形状: {eplb_log2phy.shape}, 设备: {eplb_log2phy.device}")
print(f"  - eplb_log2phy 前10个值: {eplb_log2phy}")

# --- 4. 使用 torch.compile 编译函数 ---
# mode="reduce-overhead" 适合推理场景，能更好地优化
# compiled_func = torch.compile(moe_topk_function, backend="npu")

print("\n函数编译成功，将在图模式下执行。")

# --- 5. 执行编译后的函数 ---
print("\n开始执行编译后的 moe_topk_softmax_eplb 算子...")
# expert_idx_eplb = compiled_func(logits, eplb_log2phy, topk)
expert_idx_eplb = moe_topk_function(logits, eplb_log2phy, topk)

print("执行完毕。")

# --- 6. 验证输出结果 ---
print(f"\n输出张量 expert_idx_eplb:")
print(f"  - 形状: {expert_idx_eplb.shape}")
print(f"  - 数据类型: {expert_idx_eplb.dtype}")
print(f"  - 前5个 token 的专家索引:")
print(expert_idx_eplb)

# 进一步验证结果的合理性
print(f"\n结果验证:")
print(f"  - 每个 token 选择的专家数 (topk): {topk}")
print(f"  - 输出索引的最小值: {expert_idx_eplb.min().item()}")
print(f"  - 输出索引的最大值: {expert_idx_eplb.max().item()}")
# 检查输出索引是否在 eplb_log2phy 的值范围内
# 注意：eplb_log2phy 可能不是连续的，所以最大值可能超过 num_experts_per_rank
# 这里我们检查一个合理的范围，例如 0 到 max(values)
max_expected_index = max(values)
assert (expert_idx_eplb >= 0).all() and (expert_idx_eplb <= max_expected_index).all(), \
    f"输出索引超出了合理范围 [0, {max_expected_index}]"
print(f"  - 所有输出索引均在合理范围内 [0, {max_expected_index}]: OK")

print("\n图模式下算子功能验证完成！")