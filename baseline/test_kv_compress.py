#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KV Cache 压缩功能验证脚本

三个层次的测试：
  Level 1 — 单元测试：不需要 GPU / 模型
    test_select_positions()    : 位置选择策略是否正确
    test_compact_layer_kv()    : KV 数据搬移后内容是否正确

  Level 2 — 集成测试：需要 CUDA，不需要真实模型
    test_compress_pipeline()   : 从分数采集到 KV 压实的完整流程

  Level 3 — 端到端对比：需要真实模型
    比较开启 / 关闭压缩时的输出质量与物理块使用量
"""

import sys
import math
import torch

# ══════════════════════════════════════════════════════════════════════════════
# 辅助
# ══════════════════════════════════════════════════════════════════════════════
PASS = "\033[32m PASS\033[0m"
FAIL = "\033[31m FAIL\033[0m"

def check(cond: bool, name: str, detail: str = ""):
    status = PASS if cond else FAIL
    print(f"  [{status}] {name}" + (f"  — {detail}" if detail else ""))
    return cond


# ══════════════════════════════════════════════════════════════════════════════
# Level 1：单元测试（CPU）
# ══════════════════════════════════════════════════════════════════════════════
def test_select_positions():
    """验证 _select_positions 的位置选择策略。"""
    print("\n=== Level 1a: 位置选择策略 ===")
    from kv_compress import KVCompressor

    c = KVCompressor(max_seq_len=100, budget=20, sink_size=4, recent_size=6)

    # 均匀分数（无明显 heavy hitter）
    seq_len = 50
    scores  = torch.ones(seq_len)
    pos     = c._select_positions(seq_len, scores)

    ok = True
    ok &= check(pos == sorted(pos),         "位置列表已排序")
    ok &= check(len(pos) <= c.budget,        "不超出 budget",   f"got {len(pos)}")
    ok &= check(all(p in pos for p in range(c.sink_size)),
                "前缀 sink 全部保留",   f"sink={list(range(c.sink_size))}")
    ok &= check(all(p in pos for p in range(seq_len - c.recent_size, seq_len)),
                "末尾 recent 全部保留", f"recent={list(range(seq_len-c.recent_size, seq_len))}")
    ok &= check(all(0 <= p < seq_len for p in pos),
                "所有位置在合法范围内")

    # 明显重要 token（位置 20 分数极高）
    scores2          = torch.zeros(seq_len)
    scores2[20]      = 999.0
    pos2             = c._select_positions(seq_len, scores2)
    ok &= check(20 in pos2, "高分 token 被保留（位置 20）")

    # 边界：seq_len 正好等于 budget
    scores3 = torch.ones(20)
    pos3    = c._select_positions(20, scores3)
    ok &= check(len(pos3) <= 20, "seq_len == budget 时不越界")

    return ok


def test_compact_layer_kv():
    """验证 _compact_layer_kv 后 KV 数据内容正确。"""
    print("\n=== Level 1b: KV 数据搬移正确性 ===")
    from kv_cache import KVCachePool, BlockAllocator, SequenceState
    from kv_compress import _compact_layer_kv

    device     = "cuda" if torch.cuda.is_available() else "cpu"
    num_layers = 2
    num_blocks = 16
    block_size = 4
    num_kv_h   = 2
    head_dim   = 8

    pool = KVCachePool(
        num_layers, num_blocks, num_kv_h, head_dim, block_size,
        dtype=torch.float32, device=device,
    )
    alloc = BlockAllocator(num_blocks)
    state = SequenceState(alloc, block_size)

    # 写入 12 个 token 的 KV（值 = token 索引，便于验证）
    seq_len = 12
    state.ensure_blocks_for(seq_len)
    state.seq_len = seq_len

    for layer_idx in range(num_layers):
        for pos in range(seq_len):
            blk = pos // block_size
            off = pos %  block_size
            phys = state.block_table[blk]
            # K 和 V 分别填 float(pos) 和 float(pos + 100)
            pool.data[layer_idx, phys, 0, :, off, :] = float(pos)
            pool.data[layer_idx, phys, 1, :, off, :] = float(pos + 100)

    # 保留位置 0,1,2（sink），3,7,9（中间），10,11（recent）
    keep = [0, 1, 2, 3, 7, 9, 10, 11]

    ok = True
    for layer_idx in range(num_layers):
        _compact_layer_kv(pool, layer_idx, keep, state)

    # 验证：压缩后位置 0..len(keep)-1 的 K/V 等于原始对应 token 的值
    for new_pos, orig_pos in enumerate(keep):
        blk  = new_pos // block_size
        off  = new_pos %  block_size
        phys = state.block_table[blk]
        k_val = pool.data[0, phys, 0, 0, off, 0].item()
        v_val = pool.data[0, phys, 1, 0, off, 0].item()
        ok &= check(
            abs(k_val - float(orig_pos)) < 1e-5,
            f"  new_pos={new_pos} K 值正确",
            f"expected {float(orig_pos):.0f}, got {k_val:.0f}",
        )
        ok &= check(
            abs(v_val - float(orig_pos + 100)) < 1e-5,
            f"  new_pos={new_pos} V 值正确",
            f"expected {float(orig_pos+100):.0f}, got {v_val:.0f}",
        )

    return ok


# ══════════════════════════════════════════════════════════════════════════════
# Level 2：集成测试（CUDA，无真实模型）
# ══════════════════════════════════════════════════════════════════════════════
def test_compress_pipeline():
    """
    模拟完整的「分数采集 → 压缩 → 状态更新」流程，
    验证 seq_len、block_table、物理块回收是否正确。
    """
    print("\n=== Level 2: 压缩流程集成测试 ===")
    if not torch.cuda.is_available():
        print("  [SKIP] 无 CUDA，跳过集成测试")
        return True

    from kv_cache import KVCachePool, BlockAllocator, SequenceState
    from kv_compress import KVCompressor

    device     = "cuda"
    num_layers = 4
    num_blocks = 64
    block_size = 4
    num_kv_h   = 4
    head_dim   = 32
    num_heads  = 8

    pool  = KVCachePool(num_layers, num_blocks, num_kv_h, head_dim, block_size,
                        dtype=torch.float16, device=device)
    alloc = BlockAllocator(num_blocks)

    # 创建两条序列：seq0=600 tokens（超长），seq1=200 tokens（不压缩）
    seq_lens = [600, 200]
    bsz      = len(seq_lens)
    states   = [SequenceState(alloc, block_size) for _ in range(bsz)]
    for b, sl in enumerate(seq_lens):
        states[b].ensure_blocks_for(sl)
        states[b].seq_len = sl

    initial_free = alloc.num_free
    initial_blocks_b0 = len(states[0].block_table)

    # 初始化 compressor，模拟分数采集
    comp = KVCompressor(max_seq_len=512, budget=256, sink_size=4, recent_size=32)
    comp.reset_for_batch(bsz)

    # 模拟各层注意力分数累积
    # q_len = max(seq_lens) = 600（含左 padding），kv_len 同
    q_len = max(seq_lens)
    for _ in range(num_layers):
        # 模拟 attn_weights: [bsz, num_heads, window, kv_len]
        window   = comp.recent_size
        attn_w   = torch.rand(bsz, num_heads, window, q_len,
                              device=device, dtype=torch.float16)
        # softmax 归一化（模拟真实注意力分布）
        attn_w   = attn_w.softmax(dim=-1)
        comp.accumulate_attn_scores(attn_w, seq_lens)

    ok = True
    ok &= check(comp.should_compress(seq_lens), "should_compress() 返回 True")
    ok &= check(comp._scores[0] is not None,    "seq0 累积了分数")
    ok &= check(comp._scores[1] is not None,    "seq1 累积了分数")
    ok &= check(comp._scores[0].shape[0] == seq_lens[0],
                "seq0 分数维度 == seq_lens[0]", f"{comp._scores[0].shape[0]}")
    ok &= check(comp._scores[1].shape[0] == seq_lens[1],
                "seq1 分数维度 == seq_lens[1]", f"{comp._scores[1].shape[0]}")

    # 执行压缩
    new_lens = comp.compress(seq_lens, states, pool, alloc)

    ok &= check(new_lens[0] == comp.budget,
                "seq0 压缩后长度 == budget",   f"{new_lens[0]}")
    ok &= check(new_lens[1] == seq_lens[1],
                "seq1 未被压缩，长度不变",     f"{new_lens[1]}")
    ok &= check(states[0].seq_len == comp.budget,
                "seq0 SequenceState.seq_len 已更新")
    ok &= check(states[1].seq_len == seq_lens[1],
                "seq1 SequenceState.seq_len 不变")

    # 压缩后物理块数应减少
    new_blocks_b0 = len(states[0].block_table)
    expected_blocks = math.ceil(comp.budget / block_size)
    ok &= check(new_blocks_b0 == expected_blocks,
                "seq0 物理块数正确缩减",
                f"expected={expected_blocks}, got={new_blocks_b0}")

    # 释放的块数 = 压缩前块数 - 压缩后块数
    freed_blocks = initial_blocks_b0 - new_blocks_b0
    ok &= check(alloc.num_free == initial_free + freed_blocks,
                "物理块已正确归还分配器",
                f"freed={freed_blocks}, free_now={alloc.num_free}")

    return ok


# ══════════════════════════════════════════════════════════════════════════════
# Level 3：端到端对比（需要真实模型路径）
# ══════════════════════════════════════════════════════════════════════════════
def test_e2e(model_path: str):
    """
    用同一长 prompt 分别跑「无压缩」和「有压缩」两次推理，比较：
      1. 压缩后 free_blocks 更多（KV 内存减少）
      2. 输出内容语义相似（不乱码）
      3. 压缩信息打印中 seq_len 确实减小
    """
    print("\n=== Level 3: 端到端对比 ===")
    import torch
    from model_utils import load_model, build_paged_context, install_torch_compile_ffn
    from attention import install_paged_attention
    from inference import infer_batch

    # 构造一个超过 KV_MAX_LEN 的长 prompt
    base = ("请详细解释以下概念：大语言模型（LLM）中的 KV cache 机制是如何工作的？"
            "它在推理加速中起到了什么作用？有哪些常见的 KV cache 优化方法？"
            "请从内存占用、推理速度和模型精度三个维度来分析。")
    # 重复拼接使 token 数 > 512
    long_prompt = (base + " ") * 4

    tokenizer, model = load_model(model_path)

    print("\n--- 无压缩 ---")
    ctx_no = build_paged_context(model, kv_compress_enable=False)
    install_paged_attention(model, ctx_no)
    res_no = infer_batch(tokenizer, model, [long_prompt], ctx_no)
    free_no = ctx_no.allocator.num_free
    r_no = res_no[0]

    print("\n--- 有压缩 (max_seq_len=512, budget=256) ---")
    ctx_kv = build_paged_context(
        model,
        kv_compress_enable=True,
        kv_max_len=512,
        kv_budget=256,
        kv_sink_size=4,
        kv_recent_size=32,
    )
    install_paged_attention(model, ctx_kv)
    res_kv = infer_batch(tokenizer, model, [long_prompt], ctx_kv)
    free_kv = ctx_kv.allocator.num_free
    r_kv = res_kv[0]

    print("\n=== 对比结果 ===")
    print(f"  输入 tokens          : {r_no['input_tokens']}")
    print(f"  [无压缩] 输出        : {r_no['output'][:120]}...")
    print(f"  [有压缩] 输出        : {r_kv['output'][:120]}...")
    print(f"  [无压缩] 空闲物理块  : {free_no}")
    print(f"  [有压缩] 空闲物理块  : {free_kv}  (应 ≥ 无压缩)")

    ok = True
    ok &= check(free_kv >= free_no,
                "压缩后空闲物理块更多（KV 内存实际减少）",
                f"{free_kv} >= {free_no}")
    ok &= check(len(r_kv['output']) > 0,
                "压缩后输出非空（模型未崩溃）")
    ok &= check(not any(s in r_kv['output'] for s in ["<unk>", "???"]),
                "输出不含明显乱码")

    freed = free_kv - free_no
    total = ctx_no.kv_pool.data.shape[1]
    print(f"  物理块节省           : {freed} 块 ({freed / total * 100:.1f}%)")

    return ok


# ══════════════════════════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=None,
                        help="真实模型路径（省略则只跑 Level 1 + 2）")
    args = parser.parse_args()

    results = []

    print("\n" + "=" * 60)
    print("  KV Cache 压缩功能验证")
    print("=" * 60)

    results.append(("位置选择策略",     test_select_positions()))
    results.append(("KV 数据搬移正确性", test_compact_layer_kv()))
    results.append(("压缩流程集成",      test_compress_pipeline()))

    if args.model_path:
        results.append(("端到端对比",    test_e2e(args.model_path)))
    else:
        print("\n[提示] 传入 --model_path 可额外运行端到端对比测试")

    print("\n" + "=" * 60)
    print("  汇总")
    print("=" * 60)
    all_ok = True
    for name, ok in results:
        status = PASS if ok else FAIL
        print(f"  [{status}] {name}")
        all_ok = all_ok and ok

    sys.exit(0 if all_ok else 1)
