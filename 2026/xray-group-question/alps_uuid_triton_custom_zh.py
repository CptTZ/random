#!/usr/bin/env python3
"""使用 Triton SHA-512 内核在 GPU 上暴力搜索 UUIDv4。

默认搜索以下形式：
    eb366895-xxxx-4xxx-[89ab]xxx-xxxxebac62b9

可通过 ``--prefix`` 和 ``--suffix`` 分别指定 UUID 的首 8 位和末 8 位。
SHA-512 的输入是 UUID 的原始 16 字节，不是带连字符的 36 字符文本。
默认要求摘要前 33 位全为 0。

此版本兼容以下 Triton 行为：嵌套 ``@triton.jit`` 辅助函数不一定保留
位置传入的 constexpr；运行时标量内核参数在显式调用 ``tl.to_tensor``
之前可能仍是 Python 标量。

示例：
    python alps_uuid_triton_custom_zh.py --bits 20
    python alps_uuid_triton_custom_zh.py --bits 33
    python alps_uuid_triton_custom_zh.py --prefix eb366895 --suffix ebac62b9
"""

from __future__ import annotations

import argparse
import hashlib
import math
import secrets
import time
import uuid
from typing import Final

try:
    import torch
    import triton
    import triton.language as tl
except ImportError as exc:
    raise SystemExit(
        "此脚本需要带 CUDA 或 ROCm 支持的 PyTorch，以及 Triton。"
        "Linux/WSL 可安装官方 triton；原生 Windows 可使用第三方 triton-windows。"
    ) from exc

SPACE_BITS: Final = 58
SPACE_SIZE: Final = 1 << SPACE_BITS
SPACE_MASK: Final = SPACE_SIZE - 1
DEFAULT_PREFIX: Final = "eb366895"
DEFAULT_SUFFIX: Final = "ebac62b9"
UUID_PATTERN_TEMPLATE: Final = "{prefix}-xxxx-4xxx-[89ab]xxx-xxxx{suffix}"
HELPER_STRING_TEMPLATE: Final = (
    "寻找 UUIDv4 {pattern}，对 UUID 原始 16 字节计算 SHA-512，"
    "要求摘要前 {bits} 位全为 0。"
)


@triton.jit
def _add2(x, y):
    return tl.add(x, y, sanitize_overflow=False)


@triton.jit
def _add4(a, b, c, d):
    x = tl.add(a, b, sanitize_overflow=False)
    x = tl.add(x, c, sanitize_overflow=False)
    return tl.add(x, d, sanitize_overflow=False)


@triton.jit
def _add5(a, b, c, d, e):
    x = tl.add(a, b, sanitize_overflow=False)
    x = tl.add(x, c, sanitize_overflow=False)
    x = tl.add(x, d, sanitize_overflow=False)
    return tl.add(x, e, sanitize_overflow=False)


@triton.jit
def _rotr(x, n: tl.constexpr):
    return (x >> n) | (x << (64 - n))


@triton.jit
def _big_sigma0(x):
    return _rotr(x, 28) ^ _rotr(x, 34) ^ _rotr(x, 39)


@triton.jit
def _big_sigma1(x):
    return _rotr(x, 14) ^ _rotr(x, 18) ^ _rotr(x, 41)


@triton.jit
def _small_sigma0(x):
    return _rotr(x, 1) ^ _rotr(x, 8) ^ (x >> 7)


@triton.jit
def _small_sigma1(x):
    return _rotr(x, 19) ^ _rotr(x, 61) ^ (x >> 6)


@triton.jit
def _choose(x, y, z):
    return (x & y) ^ ((~x) & z)


@triton.jit
def _majority(x, y, z):
    return (x & y) ^ (x & z) ^ (y & z)


@triton.jit
def _sha512_h0(counter, prefix_u64, suffix_u64):
    """返回每个 58 位计数器对应 SHA-512 摘要的前 64 位。"""
    z = tl.zeros_like(counter)
    counter = counter & ((1 << 58) - 1)

    # 计数器从低位到高位的布局：
    # 第二组 16 位；第三组有效载荷 12 位；第四组有效载荷 14 位；
    # 第五组前缀 16 位。下方会插入 UUID 版本位与变体固定位。
    value = counter
    group2 = value & 0xffff
    value = value >> 16
    group3 = 0x4000 | (value & 0x0fff)
    value = value >> 12
    group4 = 0x8000 | (value & 0x3fff)
    value = value >> 14
    group5_prefix = value & 0xffff

    fixed_w0 = z + ((prefix_u64 & 0xffffffff) << 32)
    fixed_w1 = z + (suffix_u64 & 0xffffffff)
    w0 = fixed_w0 | (group2 << 16) | group3
    w1 = (group4 << 48) | (group5_prefix << 32) | fixed_w1
    w2 = (z + 0x8000000000000000)
    w3 = z
    w4 = z
    w5 = z
    w6 = z
    w7 = z
    w8 = z
    w9 = z
    w10 = z
    w11 = z
    w12 = z
    w13 = z
    w14 = z
    w15 = (z + 128)  # 16 字节消息等于 128 位。

    iv0 = (z + 0x6a09e667f3bcc908)
    a = iv0
    b = (z + 0xbb67ae8584caa73b)
    c = (z + 0x3c6ef372fe94f82b)
    d = (z + 0xa54ff53a5f1d36f1)
    e = (z + 0x510e527fade682d1)
    f = (z + 0x9b05688c2b3e6c1f)
    g = (z + 0x1f83d9abfb41bd6b)
    h = (z + 0x5be0cd19137e2179)
    k = (z + 0x428a2f98d728ae22)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w0)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    k = (z + 0x7137449123ef65cd)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w1)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    k = (z + 0xb5c0fbcfec4d3b2f)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w2)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    k = (z + 0xe9b5dba58189dbbc)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w3)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    k = (z + 0x3956c25bf348b538)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w4)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    k = (z + 0x59f111f1b605d019)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w5)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    k = (z + 0x923f82a4af194f9b)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w6)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    k = (z + 0xab1c5ed5da6d8118)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w7)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    k = (z + 0xd807aa98a3030242)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w8)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    k = (z + 0x12835b0145706fbe)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w9)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    k = (z + 0x243185be4ee4b28c)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w10)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    k = (z + 0x550c7dc3d5ffb4e2)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w11)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    k = (z + 0x72be5d74f27b896f)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w12)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    k = (z + 0x80deb1fe3b1696b1)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w13)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    k = (z + 0x9bdc06a725c71235)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w14)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    k = (z + 0xc19bf174cf692694)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w15)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w0 = _add4(w0, _small_sigma0(w1), w9, _small_sigma1(w14))
    k = (z + 0xe49b69c19ef14ad2)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w0)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w1 = _add4(w1, _small_sigma0(w2), w10, _small_sigma1(w15))
    k = (z + 0xefbe4786384f25e3)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w1)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w2 = _add4(w2, _small_sigma0(w3), w11, _small_sigma1(w0))
    k = (z + 0x0fc19dc68b8cd5b5)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w2)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w3 = _add4(w3, _small_sigma0(w4), w12, _small_sigma1(w1))
    k = (z + 0x240ca1cc77ac9c65)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w3)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w4 = _add4(w4, _small_sigma0(w5), w13, _small_sigma1(w2))
    k = (z + 0x2de92c6f592b0275)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w4)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w5 = _add4(w5, _small_sigma0(w6), w14, _small_sigma1(w3))
    k = (z + 0x4a7484aa6ea6e483)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w5)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w6 = _add4(w6, _small_sigma0(w7), w15, _small_sigma1(w4))
    k = (z + 0x5cb0a9dcbd41fbd4)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w6)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w7 = _add4(w7, _small_sigma0(w8), w0, _small_sigma1(w5))
    k = (z + 0x76f988da831153b5)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w7)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w8 = _add4(w8, _small_sigma0(w9), w1, _small_sigma1(w6))
    k = (z + 0x983e5152ee66dfab)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w8)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w9 = _add4(w9, _small_sigma0(w10), w2, _small_sigma1(w7))
    k = (z + 0xa831c66d2db43210)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w9)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w10 = _add4(w10, _small_sigma0(w11), w3, _small_sigma1(w8))
    k = (z + 0xb00327c898fb213f)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w10)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w11 = _add4(w11, _small_sigma0(w12), w4, _small_sigma1(w9))
    k = (z + 0xbf597fc7beef0ee4)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w11)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w12 = _add4(w12, _small_sigma0(w13), w5, _small_sigma1(w10))
    k = (z + 0xc6e00bf33da88fc2)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w12)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w13 = _add4(w13, _small_sigma0(w14), w6, _small_sigma1(w11))
    k = (z + 0xd5a79147930aa725)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w13)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w14 = _add4(w14, _small_sigma0(w15), w7, _small_sigma1(w12))
    k = (z + 0x06ca6351e003826f)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w14)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w15 = _add4(w15, _small_sigma0(w0), w8, _small_sigma1(w13))
    k = (z + 0x142929670a0e6e70)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w15)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w0 = _add4(w0, _small_sigma0(w1), w9, _small_sigma1(w14))
    k = (z + 0x27b70a8546d22ffc)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w0)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w1 = _add4(w1, _small_sigma0(w2), w10, _small_sigma1(w15))
    k = (z + 0x2e1b21385c26c926)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w1)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w2 = _add4(w2, _small_sigma0(w3), w11, _small_sigma1(w0))
    k = (z + 0x4d2c6dfc5ac42aed)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w2)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w3 = _add4(w3, _small_sigma0(w4), w12, _small_sigma1(w1))
    k = (z + 0x53380d139d95b3df)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w3)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w4 = _add4(w4, _small_sigma0(w5), w13, _small_sigma1(w2))
    k = (z + 0x650a73548baf63de)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w4)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w5 = _add4(w5, _small_sigma0(w6), w14, _small_sigma1(w3))
    k = (z + 0x766a0abb3c77b2a8)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w5)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w6 = _add4(w6, _small_sigma0(w7), w15, _small_sigma1(w4))
    k = (z + 0x81c2c92e47edaee6)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w6)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w7 = _add4(w7, _small_sigma0(w8), w0, _small_sigma1(w5))
    k = (z + 0x92722c851482353b)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w7)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w8 = _add4(w8, _small_sigma0(w9), w1, _small_sigma1(w6))
    k = (z + 0xa2bfe8a14cf10364)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w8)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w9 = _add4(w9, _small_sigma0(w10), w2, _small_sigma1(w7))
    k = (z + 0xa81a664bbc423001)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w9)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w10 = _add4(w10, _small_sigma0(w11), w3, _small_sigma1(w8))
    k = (z + 0xc24b8b70d0f89791)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w10)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w11 = _add4(w11, _small_sigma0(w12), w4, _small_sigma1(w9))
    k = (z + 0xc76c51a30654be30)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w11)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w12 = _add4(w12, _small_sigma0(w13), w5, _small_sigma1(w10))
    k = (z + 0xd192e819d6ef5218)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w12)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w13 = _add4(w13, _small_sigma0(w14), w6, _small_sigma1(w11))
    k = (z + 0xd69906245565a910)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w13)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w14 = _add4(w14, _small_sigma0(w15), w7, _small_sigma1(w12))
    k = (z + 0xf40e35855771202a)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w14)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w15 = _add4(w15, _small_sigma0(w0), w8, _small_sigma1(w13))
    k = (z + 0x106aa07032bbd1b8)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w15)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w0 = _add4(w0, _small_sigma0(w1), w9, _small_sigma1(w14))
    k = (z + 0x19a4c116b8d2d0c8)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w0)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w1 = _add4(w1, _small_sigma0(w2), w10, _small_sigma1(w15))
    k = (z + 0x1e376c085141ab53)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w1)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w2 = _add4(w2, _small_sigma0(w3), w11, _small_sigma1(w0))
    k = (z + 0x2748774cdf8eeb99)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w2)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w3 = _add4(w3, _small_sigma0(w4), w12, _small_sigma1(w1))
    k = (z + 0x34b0bcb5e19b48a8)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w3)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w4 = _add4(w4, _small_sigma0(w5), w13, _small_sigma1(w2))
    k = (z + 0x391c0cb3c5c95a63)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w4)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w5 = _add4(w5, _small_sigma0(w6), w14, _small_sigma1(w3))
    k = (z + 0x4ed8aa4ae3418acb)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w5)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w6 = _add4(w6, _small_sigma0(w7), w15, _small_sigma1(w4))
    k = (z + 0x5b9cca4f7763e373)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w6)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w7 = _add4(w7, _small_sigma0(w8), w0, _small_sigma1(w5))
    k = (z + 0x682e6ff3d6b2b8a3)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w7)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w8 = _add4(w8, _small_sigma0(w9), w1, _small_sigma1(w6))
    k = (z + 0x748f82ee5defb2fc)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w8)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w9 = _add4(w9, _small_sigma0(w10), w2, _small_sigma1(w7))
    k = (z + 0x78a5636f43172f60)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w9)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w10 = _add4(w10, _small_sigma0(w11), w3, _small_sigma1(w8))
    k = (z + 0x84c87814a1f0ab72)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w10)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w11 = _add4(w11, _small_sigma0(w12), w4, _small_sigma1(w9))
    k = (z + 0x8cc702081a6439ec)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w11)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w12 = _add4(w12, _small_sigma0(w13), w5, _small_sigma1(w10))
    k = (z + 0x90befffa23631e28)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w12)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w13 = _add4(w13, _small_sigma0(w14), w6, _small_sigma1(w11))
    k = (z + 0xa4506cebde82bde9)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w13)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w14 = _add4(w14, _small_sigma0(w15), w7, _small_sigma1(w12))
    k = (z + 0xbef9a3f7b2c67915)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w14)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w15 = _add4(w15, _small_sigma0(w0), w8, _small_sigma1(w13))
    k = (z + 0xc67178f2e372532b)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w15)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w0 = _add4(w0, _small_sigma0(w1), w9, _small_sigma1(w14))
    k = (z + 0xca273eceea26619c)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w0)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w1 = _add4(w1, _small_sigma0(w2), w10, _small_sigma1(w15))
    k = (z + 0xd186b8c721c0c207)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w1)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w2 = _add4(w2, _small_sigma0(w3), w11, _small_sigma1(w0))
    k = (z + 0xeada7dd6cde0eb1e)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w2)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w3 = _add4(w3, _small_sigma0(w4), w12, _small_sigma1(w1))
    k = (z + 0xf57d4f7fee6ed178)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w3)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w4 = _add4(w4, _small_sigma0(w5), w13, _small_sigma1(w2))
    k = (z + 0x06f067aa72176fba)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w4)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w5 = _add4(w5, _small_sigma0(w6), w14, _small_sigma1(w3))
    k = (z + 0x0a637dc5a2c898a6)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w5)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w6 = _add4(w6, _small_sigma0(w7), w15, _small_sigma1(w4))
    k = (z + 0x113f9804bef90dae)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w6)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w7 = _add4(w7, _small_sigma0(w8), w0, _small_sigma1(w5))
    k = (z + 0x1b710b35131c471b)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w7)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w8 = _add4(w8, _small_sigma0(w9), w1, _small_sigma1(w6))
    k = (z + 0x28db77f523047d84)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w8)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w9 = _add4(w9, _small_sigma0(w10), w2, _small_sigma1(w7))
    k = (z + 0x32caab7b40c72493)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w9)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w10 = _add4(w10, _small_sigma0(w11), w3, _small_sigma1(w8))
    k = (z + 0x3c9ebe0a15c9bebc)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w10)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w11 = _add4(w11, _small_sigma0(w12), w4, _small_sigma1(w9))
    k = (z + 0x431d67c49c100d4c)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w11)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w12 = _add4(w12, _small_sigma0(w13), w5, _small_sigma1(w10))
    k = (z + 0x4cc5d4becb3e42b6)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w12)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w13 = _add4(w13, _small_sigma0(w14), w6, _small_sigma1(w11))
    k = (z + 0x597f299cfc657e2a)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w13)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w14 = _add4(w14, _small_sigma0(w15), w7, _small_sigma1(w12))
    k = (z + 0x5fcb6fab3ad6faec)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w14)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a
    w15 = _add4(w15, _small_sigma0(w0), w8, _small_sigma1(w13))
    k = (z + 0x6c44198c4a475817)
    t1 = _add5(h, _big_sigma1(e), _choose(e, f, g), k, w15)
    t2 = _add2(_big_sigma0(a), _majority(a, b, c))
    new_a = _add2(t1, t2)
    new_e = _add2(d, t1)
    h = g
    g = f
    f = e
    e = new_e
    d = c
    c = b
    b = a
    a = new_a

    return _add2(iv0, a)


@triton.jit
def _search_kernel(
    found_ptr,
    result_ptr,
    start,
    n_candidates,
    prefix,
    suffix,
    TARGET_BITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active = offsets < n_candidates

    start_u64 = tl.cast(tl.to_tensor(start), tl.uint64)
    offsets_u64 = offsets.to(tl.uint64)
    counter = tl.add(start_u64, offsets_u64, sanitize_overflow=False)
    counter = counter & ((1 << 58) - 1)

    prefix_u64 = tl.cast(tl.to_tensor(prefix), tl.uint64)
    suffix_u64 = tl.cast(tl.to_tensor(suffix), tl.uint64)
    digest_h0 = _sha512_h0(counter, prefix_u64, suffix_u64)
    hit = active & ((digest_h0 >> (64 - TARGET_BITS)) == 0)

    # 所有执行通道都指向同一个标量标志；原子交换只允许一个命中通道获胜。
    zeros = tl.zeros((BLOCK_SIZE,), tl.int32)
    previous = tl.atomic_xchg(found_ptr + zeros, 1, mask=hit, sem="relaxed")
    winner = hit & (previous == 0)
    tl.store(result_ptr + zeros, counter.to(tl.int64), mask=winner)


@triton.jit
def _self_test_kernel(
    output_ptr,
    counter,
    prefix,
    suffix,
    BLOCK_SIZE: tl.constexpr,
):
    # SHA 辅助函数从计数器张量推断执行通道形状，不接收 BLOCK_SIZE，
    # 从而避开嵌套 JIT 中编译期常量传播不稳定的问题。
    offsets = tl.arange(0, BLOCK_SIZE)
    counter_u64 = tl.cast(tl.to_tensor(counter), tl.uint64)
    value = counter_u64 + tl.zeros((BLOCK_SIZE,), tl.uint64)
    prefix_u64 = tl.cast(tl.to_tensor(prefix), tl.uint64)
    suffix_u64 = tl.cast(tl.to_tensor(suffix), tl.uint64)
    digest_h0 = _sha512_h0(value, prefix_u64, suffix_u64)
    tl.store(output_ptr + offsets, digest_h0)


def counter_to_bytes(counter: int, prefix: str, suffix: str) -> bytes:
    value = counter & SPACE_MASK
    group2 = value & 0xFFFF
    value >>= 16
    group3 = 0x4000 | (value & 0x0FFF)
    value >>= 12
    group4 = 0x8000 | (value & 0x3FFF)
    value >>= 14
    group5_prefix = value & 0xFFFF

    return (
        bytes.fromhex(prefix)
        + group2.to_bytes(2, "big")
        + group3.to_bytes(2, "big")
        + group4.to_bytes(2, "big")
        + group5_prefix.to_bytes(2, "big")
        + bytes.fromhex(suffix)
    )


def uuid_from_counter(counter: int, prefix: str, suffix: str) -> uuid.UUID:
    return uuid.UUID(bytes=counter_to_bytes(counter, prefix, suffix))


def cpu_digest_h0(counter: int, prefix: str, suffix: str) -> int:
    digest = hashlib.sha512(counter_to_bytes(counter, prefix, suffix)).digest()
    return int.from_bytes(digest[:8], "big")


def make_pattern(prefix: str, suffix: str) -> str:
    return UUID_PATTERN_TEMPLATE.format(prefix=prefix, suffix=suffix)


def make_helper_string(prefix: str, suffix: str, bits: int) -> str:
    return HELPER_STRING_TEMPLATE.format(
        pattern=make_pattern(prefix, suffix),
        bits=bits,
    )


def leading_zero_bits(data: bytes) -> int:
    count = 0
    for byte in data:
        if byte == 0:
            count += 8
            continue
        count += 8 - byte.bit_length()
        break
    return count


def parse_int(text: str) -> int:
    return int(text, 0)


def parse_hex32(text: str) -> str:
    value = text.strip().lower()
    if value.startswith("0x"):
        value = value[2:]
    if len(value) != 8 or any(ch not in "0123456789abcdef" for ch in value):
        raise argparse.ArgumentTypeError("必须是恰好 8 个十六进制字符，例如 eb366895")
    return value


def format_duration(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "无限"
    if seconds < 60:
        return f"{seconds:.1f} 秒"
    if seconds < 3600:
        return f"{seconds / 60:.1f} 分钟"
    if seconds < 86400:
        return f"{seconds / 3600:.1f} 小时"
    return f"{seconds / 86400:.1f} 天"


def run_self_test(device: torch.device, prefix: str, suffix: str) -> None:
    # 使用多种位模式，而不是只测试全零计数器。
    test_counters = [
        0,
        1,
        0x0123456789ABCDEF & SPACE_MASK,
        SPACE_MASK,
        secrets.randbits(SPACE_BITS),
    ]
    output = torch.empty(1, dtype=torch.uint64, device=device)
    for counter in test_counters:
        _self_test_kernel[(1,)](
            output,
            counter,
            int(prefix, 16),
            int(suffix, 16),
            BLOCK_SIZE=1,
            num_warps=1,
        )
        torch.cuda.synchronize(device)
        gpu_h0 = int(output.item())
        cpu_h0 = cpu_digest_h0(counter, prefix, suffix)
        if gpu_h0 != cpu_h0:
            candidate = uuid_from_counter(counter, prefix, suffix)
            raise RuntimeError(
                "GPU SHA-512 自检失败："
                f"{candidate}；GPU={gpu_h0:016x}，CPU={cpu_h0:016x}"
            )
    print("GPU SHA-512 自检：通过")


def validate_args(args: argparse.Namespace) -> None:
    if not 1 <= args.bits <= 64:
        raise SystemExit("--bits 必须在 1 到 64 之间")
    if args.block_size not in (16, 32, 64, 128, 256):
        raise SystemExit("--block-size 必须是 16、32、64、128 或 256")
    if args.batch_log2 < int(math.log2(args.block_size)):
        raise SystemExit("--batch-log2 必须足以容纳至少一个线程块")
    if args.batch_log2 > 30:
        raise SystemExit("为避免单批任务过大，--batch-log2 不能超过 30")
    if args.num_warps not in (1, 2, 4, 8):
        raise SystemExit("--num-warps 必须是 1、2、4 或 8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "辅助模板：PREFIX-xxxx-4xxx-[89ab]xxx-xxxxSUFFIX\n"
            "哈希输入：UUID 的原始 16 字节，而不是带连字符的文本。"
        ),
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=33,
        help="要求 SHA-512 摘要开头为 0 的位数；默认 33",
    )
    parser.add_argument(
        "--prefix",
        type=parse_hex32,
        default=DEFAULT_PREFIX,
        metavar="HEX8",
        help=f"UUID 首 8 个十六进制字符；默认 {DEFAULT_PREFIX}",
    )
    parser.add_argument(
        "--suffix",
        type=parse_hex32,
        default=DEFAULT_SUFFIX,
        metavar="HEX8",
        help=f"UUID 末 8 个十六进制字符；默认 {DEFAULT_SUFFIX}",
    )
    parser.add_argument(
        "--batch-log2",
        type=int,
        default=24,
        help="每轮候选数的以 2 为底指数；默认 24",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=64,
        help="每个 Triton 程序的执行通道数；默认 64",
    )
    parser.add_argument(
        "--num-warps",
        type=int,
        default=2,
        help="每个 Triton 程序的线程束数；默认 2",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA/ROCm GPU 设备编号；默认 0",
    )
    parser.add_argument(
        "--start",
        type=parse_int,
        default=None,
        help="58 位起始计数器；支持十进制或带 0x 前缀的十六进制",
    )
    parser.add_argument(
        "--self-test-only",
        action="store_true",
        help="只编译并执行 GPU SHA-512 自检，然后退出",
    )
    parser.add_argument(
        "--progress-seconds",
        type=float,
        default=1.0,
        help="两条进度输出之间的最短秒数；默认 1.0",
    )
    args = parser.parse_args()
    validate_args(args)

    if not torch.cuda.is_available():
        raise SystemExit("此 PyTorch 环境未检测到可用的 CUDA/ROCm GPU；Apple MPS 不能运行官方 Triton GPU 内核")
    if args.device < 0 or args.device >= torch.cuda.device_count():
        raise SystemExit(f"无效的 GPU 设备编号：{args.device}")

    torch.cuda.set_device(args.device)
    device = torch.device(f"cuda:{args.device}")
    props = torch.cuda.get_device_properties(device)
    backend = "ROCm/HIP" if getattr(torch.version, "hip", None) else "CUDA"
    pattern = make_pattern(args.prefix, args.suffix)
    helper_string = make_helper_string(args.prefix, args.suffix, args.bits)
    prefix_u32 = int(args.prefix, 16)
    suffix_u32 = int(args.suffix, 16)

    print(f"PyTorch 版本：{torch.__version__}")
    print(f"Triton 版本 ：{triton.__version__}")
    print(f"GPU 后端     ：{backend}")
    print(f"GPU 设备     ：{props.name}")
    print("哈希输入     ：UUID 的原始 16 字节")
    print(f"UUID 模式    ：{pattern}")
    print(f"辅助说明     ：{helper_string}")

    run_self_test(device, args.prefix, args.suffix)
    if args.self_test_only:
        return 0

    batch_size = 1 << args.batch_log2
    if batch_size % args.block_size != 0:
        raise SystemExit("每轮候选数必须能被线程块大小整除")
    grid = (batch_size // args.block_size,)

    start = secrets.randbits(SPACE_BITS) if args.start is None else args.start & SPACE_MASK
    found = torch.zeros(1, dtype=torch.int32, device=device)
    result = torch.full((1,), -1, dtype=torch.int64, device=device)

    # 在开始吞吐量计时前先编译搜索内核。
    _search_kernel[(1,)](
        found,
        result,
        start,
        0,
        prefix_u32,
        suffix_u32,
        TARGET_BITS=args.bits,
        BLOCK_SIZE=args.block_size,
        num_warps=args.num_warps,
    )
    torch.cuda.synchronize(device)
    found.zero_()
    result.fill_(-1)

    print(f"目标         ：前 {args.bits} 位全为 0")
    print(f"起始计数器   ：0x{start:015x}")
    print(f"每轮任务     ：2^{args.batch_log2} 个候选，线程块={args.block_size}，线程束={args.num_warps}")
    print("按 Ctrl+C 停止；可使用输出的下一个 --start 值继续。")

    tested = 0
    started_at = time.perf_counter()
    last_progress = started_at

    try:
        while tested < SPACE_SIZE:
            batch_start = (start + tested) & SPACE_MASK
            _search_kernel[grid](
                found,
                result,
                batch_start,
                batch_size,
                prefix_u32,
                suffix_u32,
                TARGET_BITS=args.bits,
                BLOCK_SIZE=args.block_size,
                num_warps=args.num_warps,
            )
            torch.cuda.synchronize(device)
            tested += batch_size

            if int(found.item()) != 0:
                counter = int(result.item())
                raw = counter_to_bytes(counter, args.prefix, args.suffix)
                candidate = uuid.UUID(bytes=raw)
                digest = hashlib.sha512(raw).digest()
                zero_count = leading_zero_bits(digest)

                if candidate.version != 4:
                    raise RuntimeError(f"内部错误：{candidate} 不是 UUIDv4")
                if (raw[8] & 0xC0) != 0x80:
                    raise RuntimeError(f"内部错误：{candidate} 的 UUID 变体不正确")
                if zero_count < args.bits:
                    raise RuntimeError(
                        f"GPU 误报：实际只有 {zero_count} 个前导零位"
                    )

                elapsed = time.perf_counter() - started_at
                rate = tested / elapsed
                print("\n已找到")
                print(f"UUID         ：{candidate}")
                print(f"计数器       ：0x{counter:015x}")
                print(f"SHA-512      ：{digest.hex()}")
                print(f"前导零位     ：{zero_count}")
                print(f"已测试不超过 ：{tested:,}")
                print(f"平均速度     ：{rate / 1e6:,.2f} MH/s")
                return 0

            now = time.perf_counter()
            if now - last_progress >= args.progress_seconds:
                elapsed = now - started_at
                rate = tested / elapsed
                probability = -math.expm1(-tested / float(1 << args.bits))
                mean_remaining = (1 << args.bits) / rate
                next_start = (start + tested) & SPACE_MASK
                print(
                    f"已测试 {tested:,} | {rate / 1e6:,.2f} MH/s | "
                    f"累计命中概率 {probability * 100:6.2f}% | "
                    f"平均剩余时间 {format_duration(mean_remaining)} | "
                    f"下一个 --start 0x{next_start:015x}",
                    flush=True,
                )
                last_progress = now
    except KeyboardInterrupt:
        next_start = (start + tested) & SPACE_MASK
        print(f"\n已停止。继续运行参数：--start 0x{next_start:015x}")
        return 130

    print("已穷尽整个 58 位搜索空间，未找到结果")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
