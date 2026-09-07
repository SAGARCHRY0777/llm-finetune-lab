"""Gate 0 -- run this before anything else.

Two independent things must work, and the first passing does NOT imply
the second:

  1. torch has compiled kernels for this GPU's compute capability
  2. bitsandbytes has compiled kernels for it too

bitsandbytes ships its own CUDA kernels, so a working torch tells you
nothing about whether 4-bit will run. On new architectures (Blackwell /
sm_120 at time of writing) this is exactly where setups fail, and the
error surfaces deep inside a training run rather than here.

    python src/check_env.py
"""
import sys
import time


def fail(msg: str) -> None:
    print("\nFAILED:", msg)
    sys.exit(1)


def gate_1_torch():
    import torch

    print("torch      :", torch.__version__)
    print("cuda build :", torch.version.cuda)
    print("available  :", torch.cuda.is_available())

    if not torch.cuda.is_available():
        fail("CUDA unavailable. Install the cu128 build:\n"
             "  pip install torch --index-url https://download.pytorch.org/whl/cu128")

    p = torch.cuda.get_device_properties(0)
    sm = f"sm_{p.major}{p.minor}"
    print("device     :", p.name)
    print("capability :", sm)
    print("vram       : %.1f GB" % (p.total_memory / 1024**3))
    print("arch list  :", torch.cuda.get_arch_list())

    if sm not in torch.cuda.get_arch_list():
        fail(f"{sm} is not in torch's compiled arch list. This build has no "
             f"kernels for your GPU; you need a newer CUDA build.")

    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(20):
        a @ b
    torch.cuda.synchronize()
    dt = (time.time() - t) / 20
    print("matmul     : %.2f ms  ~%.1f TFLOP/s bf16"
          % (dt * 1000, (2 * 4096**3) / dt / 1e12))
    return p.total_memory / 1024**3


def gate_2_bitsandbytes():
    import torch
    import bitsandbytes as bnb
    from bitsandbytes.nn import Linear4bit

    print("\nbitsandbytes:", bnb.__version__)

    layer = Linear4bit(2048, 2048, bias=False,
                       compute_dtype=torch.bfloat16,
                       quant_type="nf4",
                       compress_statistics=True).cuda()

    x = torch.randn(8, 2048, device="cuda", dtype=torch.bfloat16,
                    requires_grad=True)
    y = layer(x)
    y.sum().backward()

    if x.grad is None or not torch.isfinite(x.grad).all():
        fail("4-bit backward produced no/!finite gradients -- QLoRA will not train")

    dense_mb = 2048 * 2048 * 2 / 1024**2
    quant_mb = layer.weight.data.numel() * layer.weight.data.element_size() / 1024**2
    print("nf4 forward: OK  %s" % (tuple(y.shape),))
    print("nf4 backward: OK (finite grads)")
    print("compression: %.1f MB fp16 -> %.1f MB nf4  (%.1fx)"
          % (dense_mb, quant_mb, dense_mb / quant_mb))


def budget(vram_gb: float):
    """What actually fits, from the memory arithmetic."""
    print("\n--- what fits in %.0f GB ---" % vram_gb)
    usable = vram_gb - 1.5          # leave headroom for activations/fragmentation
    rows = [
        ("full fine-tune (bf16 + Adam, 12 B/param)", usable / 12),
        ("LoRA        (bf16 frozen base, 2 B/param)", usable / 2),
        ("QLoRA       (nf4 frozen base, 0.6 B/param)", usable / 0.6),
        ("inference   (nf4, 0.55 B/param)", usable / 0.55),
    ]
    for label, b in rows:
        print("  %-42s ~%.1fB params" % (label, b))
    print("\n  These are ceilings for the WEIGHTS. Sequence length and batch")
    print("  size consume the rest, so treat them as optimistic.")


if __name__ == "__main__":
    vram = gate_1_torch()
    gate_2_bitsandbytes()
    budget(vram)
    print("\nALL GATES PASSED -- QLoRA is viable on this machine")
