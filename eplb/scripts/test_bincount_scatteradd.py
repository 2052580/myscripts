import torch
import torch_npu
import time


def benchmark_bincount(index, value, num_experts, device, repeat=20):
    torch.npu.synchronize() if device.type == "npu" else None
    torch.cuda.synchronize() if device.type == "cuda" else None
    start = time.time()
    for _ in range(repeat):
        out = torch.bincount(index, weights=value, minlength=num_experts)
    torch.npu.synchronize() if device.type == "npu" else None
    torch.cuda.synchronize() if device.type == "cuda" else None
    return (time.time() - start) / repeat * 1000  # 毫秒


def benchmark_scatter_add(index, value, num_experts, device, repeat=20):
    usage = torch.zeros(num_experts, dtype=value.dtype, device=device)
    torch.npu.synchronize() if device.type == "npu" else None
    torch.cuda.synchronize() if device.type == "cuda" else None
    start = time.time()
    for _ in range(repeat):
        usage.zero_()
        usage.scatter_add_(0, index, value)
    torch.npu.synchronize() if device.type == "npu" else None
    torch.cuda.synchronize() if device.type == "cuda" else None
    return (time.time() - start) / repeat * 1000


def benchmark_index_add(index, value, num_experts, device, repeat=20):
    torch.npu.synchronize() if device.type == "npu" else None
    torch.cuda.synchronize() if device.type == "cuda" else None
    start = time.time()
    for _ in range(repeat):
        tmp = torch.zeros(num_experts, dtype=value.dtype, device=device)
        tmp.index_add_(0, index, value)
    torch.npu.synchronize() if device.type == "npu" else None
    torch.cuda.synchronize() if device.type == "cuda" else None
    return (time.time() - start) / repeat * 1000


def run_all(device_str="cpu", bs=72, topk=6, num_experts=128, dtype=torch.float32):
    device = torch.device(device_str)
    # 模拟 Expert IDs
    expert_ids = torch.randint(0, num_experts, (bs * topk,), device=device)
    mask = torch.rand(bs * topk, device=device, dtype=dtype)

    print(f"\n[Device: {device_str}] BS={bs}, topK={topk}, num_experts={num_experts}")

    t_bincount = benchmark_bincount(expert_ids, mask, num_experts, device)
    print(f"bincount     : {t_bincount:.4f} ms")

    t_scatter = benchmark_scatter_add(expert_ids, mask, num_experts, device)
    print(f"scatter_add_ : {t_scatter:.4f} ms")

    t_indexadd = benchmark_index_add(expert_ids, mask, num_experts, device)
    print(f"index_add_   : {t_indexadd:.4f} ms")


if __name__ == "__main__":
    # CPU 测试
    run_all("cpu", bs=72, topk=6, num_experts=128)
    run_all("cpu", bs=2048, topk=6, num_experts=128)

    # 如果有 NPU，进行测试
    if hasattr(torch, "npu") and torch.npu.is_available():
        run_all("npu", bs=72, topk=6, num_experts=128)
        run_all("npu", bs=2048, topk=6, num_experts=128)

    # 如果有 GPU 也可以加上
    if torch.cuda.is_available():
        run_all("cuda", bs=72, topk=6, num_experts=128)
        run_all("cuda", bs=2048, topk=6, num_experts=128)