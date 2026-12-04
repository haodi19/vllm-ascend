# SPDX-License-Identifier: Apache-2.0
"""Fail closed unless external quantization matches fused routing, including replay."""

import torch
import torch_npu


def main():
    torch.npu.set_device(0)
    torch.manual_seed(1729)
    for dtype in (torch.bfloat16, torch.float16):
        for rows in (1, 2, 3):
            x = torch.randn(rows, 4096, device="npu", dtype=dtype)
            ids = (torch.arange(rows * 8, device="npu").reshape(rows, 8) % 24).int()

            def run(x=x, ids=ids, rows=rows):
                options = dict(
                    active_num=rows * 8,
                    expert_num=24,
                    expert_tokens_num_type=1,
                    expert_tokens_num_flag=True,
                    active_expert_range=[0, 24],
                )
                reference = torch_npu.npu_moe_init_routing_v2(x, ids, quant_mode=1, **options)
                quantized, scale = torch_npu.npu_dynamic_quant(x)
                candidate = torch_npu.npu_moe_init_routing_v2(quantized, ids, scale=scale, quant_mode=-1, **options)
                return reference, candidate

            def check(pair):
                for left, right in zip(*pair):
                    if left is None or right is None:
                        assert left is right
                    else:
                        # No relaxed tolerance: changed quantization must not silently pass.
                        torch.testing.assert_close(left, right, rtol=0, atol=0)

            for _ in range(3):
                check(run())
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                pair = run()
            for magnitude in (0.0, 0.01, 1.0, 100.0):
                x.copy_(torch.randn_like(x) * magnitude)
                graph.replay()
                torch.npu.synchronize()
                check(pair)
    print("PASS native input quantization parity: eager and graph replay", flush=True)


if __name__ == "__main__":
    main()
