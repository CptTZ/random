# XRay TG 进群验证

问题：在最新版 Chrome 中,发送的 ALPS 扩展是从哪 个commit 开始的?取该 commit hash 的后8 位。

提供一个 UUIDv4

[commit后8位]-xxxx-xxxx-xxxx-xxxx8e8eac0d

第一段为 commit 后8位

·末8位固定为8e8eac0d

使其字节sha512的【前33个bit 全为0】。

## 特别注意

每个人的后8位都不一样，不用再改代码，`--suffix` 是必填参数。`--prefix` 默认
`eb366895`，换 commit 时用 `--prefix` 覆盖。

## 实现

1. Python CPU，i7-13700 上 28 MH/s（`-j 24`），33 bit 平均 5 分钟
2. CUDA C++，4090 上 2.6 GH/s，33 bit 平均 3 秒
3. Triton JIT Kernel

```
tony@CPTTONYSFF ~> time ./alps_uuid_cuda --suffix 8e8eac0d --bits 33
GPU          : NVIDIA GeForce RTX 4090
SHA-512      : CudaSHA512 (sha512.cuh)
UUID pattern : eb366895-xxxx-4xxx-[89ab]xxx-xxxx8e8eac0d
Hash input   : raw 16 UUID bytes
Target       : SHA-512 leading 33 bits = 0
Start        : 0x36f6axxxxxxxx
Launch       : 1024 blocks x 128 threads x 64 candidates/thread
Self-test    : passed

Tried 2902458368 | 2614.69 MH/s | success probability ~ 28.67% | mean time at this rate 3.29 s

FOUND
UUID         : eb366895-c223-4bb7-9fd9-d4d18e8eac0d
SHA-512      : 000000007a30a440deddf7648ae640cc...
Leading bits : 33 zero bits verified
Batch upper bound on attempts: 2902458368
Elapsed      : 1.11 s
```

## 怎么用

### CUDA C++

SHA-512 用 [CudaSHA512](https://github.com/BilawalAhmed0900/CudaSHA512) 的

```
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=native alps_uuid_cuda.cu -o alps_uuid_cuda
./alps_uuid_cuda --suffix 8e8eac0d --bits 33
```

换 commit 前缀：

```
./alps_uuid_cuda --prefix deadbeef --suffix cafebabe --bits 33
```

`--bits 20` 秒出，用来先验证环境。

### Python

只用标准库，没有第三方依赖：

```
python3 alps_uuid_sha512.py --suffix 8e8eac0d --bits 33
python3 alps_uuid_sha512.py --prefix deadbeef --suffix cafebabe --bits 33 -j 8
```

两个脚本的 `--seed` / `--start` 可以固定起点，方便复现。

## 说明

哈希输入是 UUID 的 16 个原始字节（`uuid.UUID(...).bytes`），不是 36 个字符的文本
形式。UUID 的 version（4）和 variant（`10`）位固定，所以可枚举空间是 58 bit。
