# Cosmos3 Nano BF16 benchmark

Source commit `edacaf718243864b60f9f064cb18a72560cffe77`. One GB300 on `nvl72d036-t17`, regional torch.compile, SeaCache disabled. The three modes ran sequentially. Each generated 189 frames at 1280×720, 24 fps, 50 steps, seed 42. The timed call includes decode and excludes engine setup and video encoding.

| Mode | Warmup (s) | Run 1 (s) | Run 2 (s) | Run 3 (s) | Median (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| bf16-dense | 113.630 | 109.117 | 109.111 | 109.345 | 109.117 |
| bf16-mixed60 | 91.588 | 87.733 | 87.607 | 87.558 | 87.607 |
| bf16-all-sparse | 77.889 | 76.035 | 75.968 | 76.095 | 76.035 |

Each mode directory contains its four original elapsed times, the fourth generation as an MP4, and a manifest with hashes for the encoded MP4 and uncompressed RGB frames. Quality metrics in `summary.json` compare uncompressed uint8 RGB against dense. The combined MP4 is a presentation copy. To recover the original pixels, concatenate each mode’s raw-rgb.mkv.part* files in filename order into raw-rgb.mkv. The lossless video was decoded to rgb24 and verified against the manifest’s raw_rgb_sha256.

The JSON files define the exact engine configurations and prompt. The archived scripts show the Enroot launch, dependencies, timing boundaries, and comparison calculation. Paths in the scripts reflect the benchmark host. The source archive was generated with git archive from the recorded commit. The empty source.patch records that no source modifications were applied.
