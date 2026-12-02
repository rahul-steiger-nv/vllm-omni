# Cosmos3-Nano QKV fusion at 448×256

Each pair shows the first timed output with split and packed QKV for the same precision. Both use the same prompt, seed 0, 189 frames, 24 fps, 50 steps, guidance 6 and flow shift 10. The H.264 files are for viewing. Pixel errors and SHA-256 video comparisons in the JSON records use the original decoded arrays before MP4 encoding.

The source tree is the one tested at commit `565ef1351645b1f0d9535aabddd210140092da7b`. Each precision ran on one NVIDIA GB300. Each engine received one warmup and three timed requests at this size. Runs used regional compilation, FlashInfer attention, no SeaCache and no tensor, sequence or CFG parallelism. The quantized runs used A16 for the reasoner and the first and last three denoising steps. NVFP4 used CUTLASS and FP8 used the native FlashInfer FP8 linear kernel.

| Checkpoint | Split | Packed | Timings and raw pixel errors |
|---|---|---|---|
| BF16 | [Before](bf16-256p-before-off.mp4) | [After](bf16-256p-after-auto.mp4) | [JSON](bf16-256p.json) |
| FP8 | [Before](fp8-256p-before-off.mp4) | [After](fp8-256p-after-requantize.mp4) | [JSON](fp8-256p.json) |
| NVFP4 | [Before](nvfp4-256p-before-off.mp4) | [After](nvfp4-256p-after-requantize.mp4) | [JSON](nvfp4-256p.json) |

Each precision used an initial split control, a packed engine, then an independent split control on the same GPU. All three precisions produced different output across policies. BF16 also produced different output across independent split controls. These data cover one prompt and seed.

[Peak CUDA allocator memory](worker-memory.json) was collected in separate 448×256 diagnostics with the same request settings and one warmup plus three measured requests. Values describe the diffusion worker during a request and exclude model loading. PyTorch was 2.14.0+cu130 and vLLM was 0.34.0.
