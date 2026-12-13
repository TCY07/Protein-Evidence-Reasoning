"""训练资源监控回调。

HF Trainer 只记录 loss / learning_rate / grad_norm 等训练量，不记录显存与吞吐，本模块补上这部分，
供 :mod:`plm.train.train` 与 :mod:`plm.train.train_grpo` 共用。

指标写入 ``args.logging_dir``（默认 ``<output_dir>/runs``），与 ``TensorBoardCallback`` 在同一目录，
汇成同一个 run。writer 由本回调自己持有并直接落盘，不经过 ``logs`` 字典。
"""
import os
import time

import torch
from transformers import TrainerCallback
from transformers.utils import logging

logger = logging.get_logger(__name__)

_GB = 1024 ** 3


class ResourceMonitorCallback(TrainerCallback):
    """把显存、吞吐与训练进度写进 TensorBoard。

    只在 rank0 生效——tensorboard 的 event 文件由主进程独占，其他 rank 写会互相覆盖。

    显存分两组：``system/mem/torch_*`` 是 rank0 本进程的分配量；``system/mem/gpu{i}_*`` 与
    ``system/util/gpu{i}_pct`` 由 NVML 直接查物理卡，故包含同一张卡上其他进程的占用。

    所有外部依赖（NVML、CUDA、tensorboard）缺失或调用失败时都只是少记若干指标，不影响训练。
    """

    def __init__(self):
        self._writer = None
        self._nvml = None
        self._gpu_indices: list = []
        self._last = None           # 上次 on_log 的 (wall_time, global_step, num_tokens)
        self._train_start = None

    # ------------------------------------------------------------------ 生命周期
    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return

        self._writer = self._build_writer(args.logging_dir)
        if self._writer is None:
            return

        self._nvml = _NvmlProbe()
        self._gpu_indices = self._nvml.device_indices()
        self._last = None
        self._train_start = time.time()

        if torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception as exc:
                logger.warning("重置显存峰值统计失败，torch_peak_gb 将是从进程启动起的峰值：%s", exc)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or self._writer is None:
            return

        metrics = {}
        metrics.update(self._memory_metrics())
        metrics.update(self._speed_metrics(args, state))

        for key, value in metrics.items():
            self._writer.add_scalar(key, value, state.global_step)
        self._writer.flush()

        self._last = (time.time(), state.global_step, state.num_input_tokens_seen)

    def on_train_end(self, args, state, control, **kwargs):
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    # ------------------------------------------------------------------ 采集
    def _memory_metrics(self) -> dict:
        metrics = {}

        if torch.cuda.is_available():
            try:
                metrics["system/mem/torch_allocated_gb"] = torch.cuda.memory_allocated() / _GB
                metrics["system/mem/torch_reserved_gb"] = torch.cuda.memory_reserved() / _GB
                metrics["system/mem/torch_peak_gb"] = torch.cuda.max_memory_allocated() / _GB
            except Exception:
                pass

        used_max = None
        for index in self._gpu_indices:
            usage = self._nvml.memory(index)
            if usage is not None:
                used, total = usage
                metrics[f"system/mem/gpu{index}_used_gb"] = used
                metrics[f"system/mem/gpu{index}_total_gb"] = total
                used_max = used if used_max is None else max(used_max, used)

            utilization = self._nvml.utilization(index)
            if utilization is not None:
                metrics[f"system/util/gpu{index}_pct"] = utilization

        if used_max is not None:
            metrics["system/mem/gpu_used_max_gb"] = used_max

        return metrics

    def _speed_metrics(self, args, state) -> dict:
        metrics = {}
        now = time.time()

        if self._last is not None:
            last_time, last_step, last_tokens = self._last
            delta_t = now - last_time
            delta_step = state.global_step - last_step

            if delta_t > 0 and delta_step > 0:
                metrics["system/speed/step_time_sec"] = delta_t / delta_step
                metrics["system/speed/steps_per_sec"] = delta_step / delta_t
                metrics["system/speed/samples_per_sec"] = (
                    delta_step * args.per_device_train_batch_size * args.world_size
                    * args.gradient_accumulation_steps / delta_t
                )

                # num_input_tokens_seen 只在开启 include_num_input_tokens_seen（SFT）或 TRL 自行
                # 累加（GRPO）时有值，未开启时保持 0，此时不记以免画出恒为 0 的假曲线。
                delta_tokens = state.num_input_tokens_seen - last_tokens
                if delta_tokens > 0:
                    metrics["system/speed/tokens_per_sec"] = delta_tokens / delta_t

        if self._train_start is not None and state.global_step > 0 and state.max_steps > 0:
            elapsed = now - self._train_start
            remaining = state.max_steps - state.global_step
            metrics["system/eta_hours"] = remaining * elapsed / state.global_step / 3600

        return metrics

    @staticmethod
    def _build_writer(log_dir):
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            logger.warning("tensorboard 未安装，跳过资源指标记录")
            return None

        try:
            return SummaryWriter(log_dir=log_dir)
        except Exception as exc:
            logger.warning("创建 TensorBoard writer 失败，跳过资源指标记录：%s", exc)
            return None


class _NvmlProbe:
    """NVML 的薄封装：任一调用失败都返回 None，由调用方跳过对应指标。"""

    def __init__(self):
        self._pynvml = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._pynvml = pynvml
        except Exception as exc:
            logger.warning("NVML 不可用，跳过整卡显存与利用率记录：%s", exc)

    def device_indices(self) -> list:
        """本任务实际使用的物理卡号，直接取自 ``CUDA_VISIBLE_DEVICES``（值为物理卡号）。

        变量为空说明当前没有设备隔离，CUDA 卡号即物理卡号，取全部可见卡；若被设成非数字
        标识（UUID / MIG），返回空列表跳过整卡指标。
        """
        if self._pynvml is None:
            return []

        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible.strip():
            try:
                return list(range(self._pynvml.nvmlDeviceGetCount()))
            except Exception:
                return []

        return [int(part) for part in visible.split(",") if part.strip().isdigit()]

    def memory(self, index: int):
        """返回 (已用 GiB, 总量 GiB)，失败返回 None。"""
        if self._pynvml is None:
            return None
        try:
            handle = self._pynvml.nvmlDeviceGetHandleByIndex(index)
            info = self._pynvml.nvmlDeviceGetMemoryInfo(handle)
            return info.used / _GB, info.total / _GB
        except Exception:
            return None

    def utilization(self, index: int):
        """返回整卡算力利用率百分比，失败返回 None。"""
        if self._pynvml is None:
            return None
        try:
            handle = self._pynvml.nvmlDeviceGetHandleByIndex(index)
            return float(self._pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        except Exception:
            return None
