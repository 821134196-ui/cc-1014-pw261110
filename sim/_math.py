"""fp16/fp32 量化、饱和算术与稳定指纹。

刻意不用 numpy: 模拟器复现的是 fp16 计算 + 溢出 的确定性行为, 所有舍入
都显式写出, 因此同一输入在任何机器、任何进程里逐位一致。

约定:
* 元素在 fp16 存储后仍是 Python float, 但一定是 fp16 可表示值;
* 超出 fp16 有限范围时按 IEEE 饱和为 ±inf;
* ``inf * 0`` / ``inf + (-inf)`` 产生 nan。
"""

from __future__ import annotations

import math
import struct
from typing import Iterable, Sequence

FP16_MAX = 65504.0
_NAN = float("nan")
_INF = math.inf


def to_fp16(x: float) -> float:
    """按 fp16 舍入; 溢出时饱和为 ±inf。"""
    if x != x:
        return _NAN
    if x == _INF or x == -_INF:
        return x
    try:
        return struct.unpack("<e", struct.pack("<e", x))[0]
    except OverflowError:
        return _INF if x > 0 else -_INF


def to_fp32(x: float) -> float:
    """master 权重/优化器状态按 fp32 精度保存 (Python float 本就是 fp64,
    这里显式量化到 fp32 以模拟真实混合精度的状态)。"""
    if x != x:
        return _NAN
    if x == _INF or x == -_INF:
        return x
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fp16_add(a: float, b: float) -> float:
    if a != a or b != b:
        return _NAN
    if abs(a) == _INF or abs(b) == _INF:
        if a == -b:
            return _NAN
        return a if abs(a) == _INF else b
    return to_fp16(a + b)


def fp16_mul(a: float, b: float) -> float:
    if a != a or b != b:
        return _NAN
    if abs(a) == _INF or abs(b) == _INF:
        if a == 0.0 or b == 0.0:
            return _NAN
        sign = math.copysign(1.0, a) * math.copysign(1.0, b)
        return _INF if sign > 0 else -_INF
    return to_fp16(a * b)


def fp16_div(a: float, b: float) -> float:
    if a != a or b != b:
        return _NAN
    if b == 0.0:
        if a == 0.0 or abs(a) == _INF:
            return _NAN
        return _INF if math.copysign(1.0, a) * math.copysign(1.0, b) > 0 else -_INF
    if abs(a) == _INF:
        return _INF if math.copysign(1.0, a) * math.copysign(1.0, b) > 0 else -_INF
    if abs(b) == _INF:
        return to_fp16(math.copysign(0.0, a) * math.copysign(0.0, b))
    return to_fp16(a / b)


def fp16_neg(a: float) -> float:
    return -a


def is_finite(x: float) -> bool:
    return x == x and x != _INF and x != -_INF


def all_finite(values: Iterable[float]) -> bool:
    for v in values:
        if not is_finite(v):
            return False
    return True


def combine(accums: Sequence[Sequence[float]]) -> tuple:
    """按传入顺序逐元素求和。

    求和顺序固定为 ``accums`` 的下标顺序, 这是多进程归约与单进程基准
    逐位一致的前提 —— 协调者必须按 ``worker_index`` 排序后再调用。
    """
    if not accums:
        return ()
    out = list(accums[0])
    for acc in accums[1:]:
        if len(acc) != len(out):
            raise ValueError("accum 长度不一致")
        out = [fp16_add(out[i], acc[i]) for i in range(len(out))]
    return tuple(out)


# ---------------------------------------------------------------------------
# 稳定指纹 (FNV-1a 64)
# ---------------------------------------------------------------------------

_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_MASK64 = 0xFFFFFFFFFFFFFFFF


_CANON_NAN = struct.pack(">Q", 0x7FF8000000000000)


def _bits(x: float) -> bytes:
    if x != x:
        return _CANON_NAN
    if x == 0.0:
        x = 0.0
    return struct.pack(">d", x)


def _encode(buf: bytearray, value) -> None:
    if isinstance(value, bool):
        buf.extend(b"B")
        buf.append(1 if value else 0)
    elif isinstance(value, int):
        buf.extend(b"I")
        buf.extend(value.to_bytes(8, "big", signed=True))
    elif isinstance(value, float):
        buf.extend(b"F")
        buf.extend(_bits(value))
    elif isinstance(value, str):
        raw = value.encode("utf-8")
        buf.extend(b"S")
        buf.extend(len(raw).to_bytes(4, "big"))
        buf.extend(raw)
    elif isinstance(value, (tuple, list)):
        buf.extend(b"T")
        buf.extend(len(value).to_bytes(4, "big"))
        for item in value:
            _encode(buf, item)
    elif isinstance(value, dict):
        buf.extend(b"D")
        buf.extend(len(value).to_bytes(4, "big"))
        for k in sorted(value):
            _encode(buf, k)
            _encode(buf, value[k])
    else:
        raise TypeError(f"无法指纹化类型: {type(value)!r}")


def fingerprint(*parts) -> str:
    """跨进程稳定、与 PYTHONHASHSEED 无关的 64 位十六进制指纹。"""
    buf = bytearray()
    _encode(buf, list(parts))
    h = _FNV_OFFSET
    for byte in buf:
        h ^= byte
        h = (h * _FNV_PRIME) & _MASK64
    return format(h, "016x")
