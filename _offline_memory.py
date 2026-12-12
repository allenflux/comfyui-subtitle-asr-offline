"""离线自定义节点运行前 RAM/VRAM 预检与安全离线调用封装。

核心保护：
1. 对 >= 64 MiB 的大张量分配/拼接/缩放/重复操作，在真正向 OS/CUDA 申请内存前通过
   ComfyUI `comfy.memory_management.check_cpu_allocation`（及容器 cgroup v2/v1 回退）或
   GPU 空闲显存预检，超限时主动抛出 `RAMPressureInterrupt` / `MemoryBudgetExceeded`，避免 OOM Kill。
2. 对 HuggingFace `from_pretrained` / `snapshot_download` / `hf_hub_download` 默认注入
   `local_files_only=True`（可通过环境变量 `COMFYUI_OFFLINE_ALLOW_DOWNLOAD=1` 放开），防止断网挂起。
3. 自动拦截运行期 `pip install` 与无 CUDA 环境下的 `torch.cuda.empty_cache()` 报错。
"""

import inspect
import logging
import os
import torch
import torch.nn.functional as F

# 64 MiB 快速通道阈值：小于该值的常规小张量不做系统调用预检，保持零性能损耗
_PREFLIGHT_THRESHOLD_BYTES = 64 * 1024 * 1024


def tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def checked_mul(*dims):
    total = 1
    for d in dims:
        d = int(d)
        if d < 0:
            raise ValueError(f"Negative dimension or count: {d}")
        total *= d
    return total


class MemoryBudgetExceeded(RuntimeError):
    """目标工作集超出当前设备（RAM/VRAM）可用预算时抛出的异常。"""


def _dtype_elem_size(dtype):
    if dtype is None:
        dtype = torch.get_default_dtype()
    try:
        return torch.tensor([], dtype=dtype).element_size()
    except Exception:
        return 4


def _check_cpu_fallback(required_bytes, operation):
    avail = estimate_cgroup_cpu_available_bytes()
    if avail is None:
        return
    if required_bytes > avail:
        raise MemoryBudgetExceeded(
            f"{operation} needs {required_bytes / 2**20:.1f} MiB of additional CPU RAM, "
            f"but the available container budget is {avail / 2**20:.1f} MiB. "
            "Reduce the dimensions, batch size, or frame count and try again."
        )


def check_allocation(required_bytes, device, operation):
    required_bytes = int(required_bytes)
    if required_bytes <= 0:
        return
    try:
        target = torch.get_default_device() if device is None else torch.device(device)
    except Exception:
        target = torch.device("cpu")
    if target.type == "cpu":
        try:
            from comfy import memory_management
            check_cpu = getattr(memory_management, "check_cpu_allocation", None)
        except Exception:
            check_cpu = None
        if check_cpu is not None:
            check_cpu(required_bytes, target, operation)
        else:
            _check_cpu_fallback(required_bytes, operation)
        return
    if target.type == "meta":
        return
    if target.type == "mps":
        try:
            from comfy import memory_management
            check_cpu = getattr(memory_management, "check_cpu_allocation", None)
        except Exception:
            check_cpu = None
        if check_cpu is not None:
            check_cpu(required_bytes, torch.device("cpu"), operation)
        else:
            _check_cpu_fallback(required_bytes, operation)
        if not hasattr(torch.mps, "recommended_max_memory"):
            return
        available = torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
    else:
        try:
            from comfy import model_management
            available = model_management.get_free_memory(target)
        except Exception:
            return
    available = max(0, int(available))
    budget = available - available // 10
    if required_bytes > budget:
        raise MemoryBudgetExceeded(
            f"{operation} needs {required_bytes / 2**20:.1f} MiB of additional memory on "
            f"{target}, but the available budget is {budget / 2**20:.1f} MiB. "
            "Reduce the dimensions, batch size, or frame count and try again."
        )


def estimate_cgroup_cpu_available_bytes():
    try:
        from comfy import system_memory
        avail = int(system_memory.virtual_memory_available())
        return max(0, avail - avail // 10)
    except Exception:
        pass

    candidates = []
    try:
        with open("/sys/fs/cgroup/memory.max", "r", encoding="utf-8") as f:
            raw_max = f.read().strip()
        if raw_max != "max":
            cg_max = int(raw_max)
            with open("/sys/fs/cgroup/memory.current", "r", encoding="utf-8") as f:
                cg_cur = int(f.read().strip())
            reclaimable = 0
            try:
                with open("/sys/fs/cgroup/memory.stat", "r", encoding="utf-8") as f:
                    for line in f:
                        if line.startswith("inactive_file "):
                            reclaimable = int(line.split()[1])
                            break
            except OSError:
                pass
            candidates.append(max(0, cg_max - max(0, cg_cur - reclaimable)))
    except (OSError, ValueError):
        pass

    if not candidates:
        try:
            with open("/sys/fs/cgroup/memory/memory.limit_in_bytes", "r", encoding="utf-8") as f:
                cg_max = int(f.read().strip())
            if cg_max < (1 << 60):
                with open("/sys/fs/cgroup/memory/memory.usage_in_bytes", "r", encoding="utf-8") as f:
                    cg_cur = int(f.read().strip())
                candidates.append(max(0, cg_max - cg_cur))
        except (OSError, ValueError):
            pass

    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    candidates.append(int(line.split()[1]) * 1024)
                    break
    except (OSError, ValueError):
        pass

    if not candidates:
        try:
            import psutil
            candidates.append(int(psutil.virtual_memory().available))
        except Exception:
            pass

    if not candidates:
        return None
    avail = min(candidates)
    return max(0, avail - avail // 10 - (128 * 1024 * 1024))


def _extract_shape(args, kwargs):
    if "size" in kwargs:
        s = kwargs["size"]
        return s if isinstance(s, (tuple, list, torch.Size)) else (s,)
    if not args:
        return ()
    if len(args) == 1 and isinstance(args[0], (tuple, list, torch.Size)):
        return args[0]
    if all(isinstance(a, int) for a in args):
        return args
    if isinstance(args[0], (tuple, list, torch.Size)):
        return args[0]
    return ()


def _preflight_shape(shape, dtype, device, op_name):
    if not shape:
        return
    try:
        numel = checked_mul(*shape)
    except Exception:
        return
    est = numel * _dtype_elem_size(dtype)
    if est >= _PREFLIGHT_THRESHOLD_BYTES:
        check_allocation(est, device, op_name)


def guarded_zeros(*args, **kwargs):
    _preflight_shape(_extract_shape(args, kwargs), kwargs.get("dtype"), kwargs.get("device"), "torch.zeros")
    return torch.zeros(*args, **kwargs)


def guarded_ones(*args, **kwargs):
    _preflight_shape(_extract_shape(args, kwargs), kwargs.get("dtype"), kwargs.get("device"), "torch.ones")
    return torch.ones(*args, **kwargs)


def guarded_empty(*args, **kwargs):
    _preflight_shape(_extract_shape(args, kwargs), kwargs.get("dtype"), kwargs.get("device"), "torch.empty")
    return torch.empty(*args, **kwargs)


def guarded_randn(*args, **kwargs):
    _preflight_shape(_extract_shape(args, kwargs), kwargs.get("dtype"), kwargs.get("device"), "torch.randn")
    return torch.randn(*args, **kwargs)


def guarded_full(*args, **kwargs):
    shape = kwargs.get("size") if "size" in kwargs else (args[0] if args else ())
    if isinstance(shape, (tuple, list, torch.Size)):
        _preflight_shape(shape, kwargs.get("dtype"), kwargs.get("device"), "torch.full")
    return torch.full(*args, **kwargs)


def guarded_cat(*args, **kwargs):
    try:
        tensors = kwargs.get("tensors") if "tensors" in kwargs else (args[0] if args else None)
        if tensors is not None:
            seq = tensors if isinstance(tensors, (list, tuple)) else list(tensors)
            if "tensors" in kwargs:
                kwargs["tensors"] = seq
            elif args:
                args = (seq,) + args[1:]
            if seq and isinstance(seq[0], torch.Tensor):
                total = sum(tensor_bytes(t) for t in seq if isinstance(t, torch.Tensor))
                if total >= _PREFLIGHT_THRESHOLD_BYTES:
                    check_allocation(total, seq[0].device, "torch.cat")
    except MemoryBudgetExceeded:
        raise
    except BaseException as exc:
        if type(exc).__name__ == "RAMPressureInterrupt":
            raise
    return torch.cat(*args, **kwargs)


def guarded_stack(*args, **kwargs):
    try:
        tensors = kwargs.get("tensors") if "tensors" in kwargs else (args[0] if args else None)
        if tensors is not None:
            seq = tensors if isinstance(tensors, (list, tuple)) else list(tensors)
            if "tensors" in kwargs:
                kwargs["tensors"] = seq
            elif args:
                args = (seq,) + args[1:]
            if seq and isinstance(seq[0], torch.Tensor):
                total = sum(tensor_bytes(t) for t in seq if isinstance(t, torch.Tensor))
                if total >= _PREFLIGHT_THRESHOLD_BYTES:
                    check_allocation(total, seq[0].device, "torch.stack")
    except MemoryBudgetExceeded:
        raise
    except BaseException as exc:
        if type(exc).__name__ == "RAMPressureInterrupt":
            raise
    return torch.stack(*args, **kwargs)


def guarded_repeat_interleave(*args, **kwargs):
    try:
        input_t = kwargs.get("input") if "input" in kwargs else (args[0] if len(args) >= 1 else None)
        repeats = kwargs.get("repeats") if "repeats" in kwargs else (args[1] if len(args) >= 2 else None)
        if isinstance(input_t, torch.Tensor) and repeats is not None:
            if isinstance(repeats, int):
                est = tensor_bytes(input_t) * max(1, repeats)
            elif isinstance(repeats, torch.Tensor):
                est = tensor_bytes(input_t) * max(1, int(repeats.sum().item()) // max(1, repeats.numel()))
            else:
                est = 0
            if est >= _PREFLIGHT_THRESHOLD_BYTES:
                check_allocation(est, input_t.device, "torch.repeat_interleave")
    except MemoryBudgetExceeded:
        raise
    except BaseException as exc:
        if type(exc).__name__ == "RAMPressureInterrupt":
            raise
    return torch.repeat_interleave(*args, **kwargs)


def guarded_interpolate(*args, **kwargs):
    try:
        input_t = kwargs.get("input") if "input" in kwargs else (args[0] if len(args) >= 1 else None)
        size = kwargs.get("size") if "size" in kwargs else (args[1] if len(args) >= 2 else None)
        scale_factor = kwargs.get("scale_factor") if "scale_factor" in kwargs else (args[2] if len(args) >= 3 else None)
        if isinstance(input_t, torch.Tensor) and input_t.ndim >= 3:
            b_c = checked_mul(*input_t.shape[:2])
            if size is not None:
                if isinstance(size, int):
                    spatial = size ** (input_t.ndim - 2)
                else:
                    spatial = checked_mul(*size)
            elif scale_factor is not None:
                if isinstance(scale_factor, (int, float)):
                    spatial = 1
                    for d in input_t.shape[2:]:
                        spatial *= max(1, int(d * scale_factor))
                else:
                    spatial = 1
                    for d, sf in zip(input_t.shape[2:], scale_factor):
                        spatial *= max(1, int(d * sf))
            else:
                spatial = checked_mul(*input_t.shape[2:])
            est = b_c * spatial * input_t.element_size() * 2
            if est >= _PREFLIGHT_THRESHOLD_BYTES:
                check_allocation(est, input_t.device, "F.interpolate")
    except MemoryBudgetExceeded:
        raise
    except BaseException as exc:
        if type(exc).__name__ == "RAMPressureInterrupt":
            raise
    return F.interpolate(*args, **kwargs)


def guarded_common_upscale(*args, **kwargs):
    import comfy.utils
    try:
        samples = kwargs.get("samples") if "samples" in kwargs else (args[0] if len(args) >= 1 else None)
        width = kwargs.get("width") if "width" in kwargs else (args[1] if len(args) >= 2 else None)
        height = kwargs.get("height") if "height" in kwargs else (args[2] if len(args) >= 3 else None)
        if isinstance(samples, torch.Tensor) and samples.ndim >= 4 and width is not None and height is not None:
            est = checked_mul(samples.shape[0], samples.shape[1], int(height), int(width), samples.element_size(), 2)
            if est >= _PREFLIGHT_THRESHOLD_BYTES:
                check_allocation(est, samples.device, "common_upscale")
    except MemoryBudgetExceeded:
        raise
    except BaseException as exc:
        if type(exc).__name__ == "RAMPressureInterrupt":
            raise
    return comfy.utils.common_upscale(*args, **kwargs)


def guarded_hf_call(_fn, /, *args, **kwargs):
    """Keep model loads offline by default and explain missing local resources."""
    allow_online = os.environ.get("COMFYUI_OFFLINE_ALLOW_DOWNLOAD", "0") == "1"
    injected_lfo = False
    if not allow_online and "local_files_only" not in kwargs:
        try:
            params = inspect.signature(_fn).parameters
            accepts_lfo = "local_files_only" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            if accepts_lfo:
                kwargs["local_files_only"] = True
                injected_lfo = True
        except (ValueError, TypeError):
            pass
    try:
        return _fn(*args, **kwargs)
    except (OSError, ValueError) as exc:
        if kwargs.get("local_files_only") is True and _is_hf_model_missing(exc):
            message = str(exc)
            if "[ComfyUI 离线模型]" not in message:
                hint = _hf_missing_model_hint(_fn, args, kwargs, injected_lfo)
                if len(exc.args) == 1 and isinstance(exc.args[0], str):
                    exc.args = (f"{exc.args[0]}\n{hint}",)
                else:
                    exc.add_note(hint)
        raise


def _is_hf_model_missing(exc):
    for error in (exc, exc.__cause__):
        error_type = type(error)
        if (
            error_type.__name__ == "LocalEntryNotFoundError"
            and error_type.__module__.startswith("huggingface_hub.")
        ):
            return True
    if type(exc) is not OSError:
        return False
    message = str(exc).lower()
    return (
        "does not appear to have a file named " in message
        or "does not appear to have files named " in message
        or (message.startswith("can't load tokenizer for ") and "path to a directory" in message)
        or (message.startswith("can't load the configuration of ") and "config.json" in message)
        or (message.startswith("cannot load model ") and "model is not cached locally" in message)
    )


def _hf_missing_model_hint(_fn, args, kwargs, injected_lfo):
    target = (
        kwargs.get("repo_id")
        or kwargs.get("pretrained_model_name_or_path")
        or (args[0] if args else None)
    )
    filename = kwargs.get("filename")
    if filename is None and getattr(_fn, "__name__", "") == "hf_hub_download" and len(args) > 1:
        filename = args[1]
    details = []
    for name, value in (
        ("模型 ID 或路径", target),
        ("filename", filename),
        ("revision", kwargs.get("revision")),
        ("subfolder", kwargs.get("subfolder")),
        ("local_dir", kwargs.get("local_dir")),
        ("cache_dir", kwargs.get("cache_dir")),
    ):
        if isinstance(value, (str, os.PathLike)) and value and "://" not in str(value):
            details.append(f"{name}={str(value)!r}")
    requested = f"（{', '.join(details)}）" if details else ""
    hint = (
        f"[ComfyUI 离线模型] 缺少本地模型文件{requested}。"
        "请将所选版本的权重、配置及词表提前复制到上述本地目录，"
        "或将完整 Hugging Face 缓存复制到 `HF_HUB_CACHE` 指定的目录"
        "（例如 `HF_HUB_CACHE=/models/huggingface/hub`）。"
        "节点支持本地模型路径时，可在模型选项中填写完整路径。"
    )
    if injected_lfo:
        hint += "如需在联网环境预下载，可以设置 `COMFYUI_OFFLINE_ALLOW_DOWNLOAD=1` 后再加载。"
    return hint


def guarded_cuda_empty_cache():
    """CPU-only 容器安全封装：仅当 CUDA 可用时执行 empty_cache()。"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def skip_runtime_pip(*args, **kwargs):
    """离线模式拦截运行期 pip install 子进程调用，避免启动阻塞或破坏镜像依赖。"""
    logging.info("[offline-node] Skipped runtime pip install call in offline mode.")
    return 0
