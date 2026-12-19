"""Small PyTorch helpers that keep torch imports lazy."""


def resolve_device(torch, value):
    text = str(value or "auto").strip()
    if text == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(text)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"无法识别推理设备 {value!r}，请使用 auto、cpu 或 cuda:0。") from exc
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前 PyTorch 检测不到可用的 CUDA 设备，请改用 --device cpu 或安装带 CUDA 的 PyTorch。")
    return device
