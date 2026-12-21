# KernelLab | CUDA, WebGPU and GLSL

[**Try the live demo**](https://modelforge-gpu-lab.vercel.app/) · [Benchmark this device](https://modelforge-gpu-lab.vercel.app/#benchmark) · [Run CUDA in Colab](https://colab.research.google.com/github/akash-decoder/modelforge/blob/main/gpu-lab/ModelForge_GPU.ipynb) · [Read the kernels](distances.cu)

How does a change in memory access affect the cost of comparing handwritten digits? KernelLab implements the distance calculation behind ModelForge's nearest-neighbor classifier in C++, CUDA, JavaScript, WGSL and GLSL.

[![KernelLab showing a handwritten three and its three nearest matches](explorer.png)](https://modelforge-gpu-lab.vercel.app/)

## Try a failure case

1. In the sample browser, select **Errors at k = 3**. The five images are the mistakes made by the frozen model.
2. Open a neighbor to see the pixel differences. Change the vote count to one or five and inspect the new result. A change on one image does not establish an improvement across the dataset.
3. Draw your own digit. Predictions run locally. Drawings stay in the page.
4. Run the browser benchmark to compare the CPU, WebGPU and WebGL 2 implementations. Export JSON for individual timings and any unsupported backend errors.

## One workload, two timing methods

The workload compares 360 query images with 1,437 reference images. Each distance is the sum of 64 squared pixel differences. The classifier can rank distances without taking a square root.

| Code | Measurement | Correctness check |
| --- | --- | --- |
| [Browser](site/compute.js) | Median of five runs after warmup. Includes dispatch and readback into JavaScript. | Compare every output of the WGSL compute shader and GLSL fragment shader with JavaScript. |
| [Native CUDA](distances.cu) | CUDA events on device data. Records batches of 20 launches. | Compare each kernel with a C++ loop, then verify the final matrix with NumPy. |

The two timers cover different operations. Only compare ratios within the same method on the same hardware. The browser's explorer uses JavaScript for a single query, while the benchmark evaluates the full matrix. The WebGL path reads R8UI pixel textures and writes integer distances into an R32UI framebuffer.

## Reproduce the browser demo

From the repository root, use Python 3.10+ and Node.js 22.12+.

```bash
cd gpu-lab
python prepare.py
node --test test.mjs
python -m http.server 8100 --directory site
```

Open [localhost:8100](http://localhost:8100). The preparation step verifies the frozen [JSON export](../public/benchmark.json) before packing it into a 117,165-byte file. It also copies the native source for the code viewer. The generated site is a static deployment with no server-side inference or API keys.

## Verification results

- WebGPU and WebGL 2 each matched all 517,320 JavaScript distances under Chromium 138 with software rendering. The CPU fallback also passed with both browser GPU paths disabled. These checks establish functional correctness on that backend.

- The C++ CPU implementation passed five shape tests and exactly matched NumPy on all 517,320 distances. See [cpu-results.txt](cpu-results.txt).
- All 360 predictions matched the exported model. Of those, 355 matched the actual labels. Four rows had equal distances across the third and fourth neighbors. Stable reference order breaks distance ties. The smallest digit wins a tied vote.
- CUDA 13.5 compiled the three kernels for sm_75 and sm_80. Native CUDA execution, profiling and speed measurements remain open. The CPU replay alone cannot establish GPU correctness or performance.

## Run the native experiment

**Notebook** · Upload [ModelForge_GPU.ipynb](ModelForge_GPU.ipynb) to [Colab](https://colab.research.google.com/), select an NVIDIA GPU runtime and run all cells. It includes the source code. The verifier downloads the public ModelForge JSON and checks its SHA-256 digest. If you edit the standalone code, sync the notebook before comparing results.

**Local** · Use Python 3.10+, NumPy, and a C++17 compiler. The GPU run also needs a compatible NVIDIA driver, GPU and CUDA toolkit with nvcc support for the native architecture.

```bash
python -m pip install numpy
g++ -O3 -std=c++17 -x c++ distances.cu -o cpu
python verify.py ./cpu

nvcc -O3 -lineinfo -std=c++17 -arch=native distances.cu -o gpu
python verify.py ./gpu
```

For offline testing, append `--synthetic-only` or supply `--data /path/to/benchmark.json` from a local ModelForge checkout. The synthetic cases include exact duplicates, opposite pixel extremes, complete tiles and partial tiles. Each pixel is an integer from 0 to 16. Even the largest squared distance, 16,384, is exactly representable in float32.

## What changes across the kernels?

| Variant | How it reads the inputs | Question to test |
| --- | --- | --- |
| direct | One thread per distance. Neighboring reference rows start 64 floats apart. | How well do the caches handle the stride? |
| tiled | Each block loads 16 rows from each input in 16-feature chunks. Threads reuse the chunks in shared memory. | Does reuse outweigh the added synchronization? |
| padded | One extra float per shared reference row changes the stride for column reads. | Do fewer shared memory bank conflicts improve time? |

Each variant first writes into a buffer filled with NaNs. A mismatch against the CPU stops the run. Each timing uses CUDA events, five warmup launches per variant and 21 batches of 20 launches. The order rotates between batches. The report gives the median and quartiles of per-launch batch averages. The ratio divides the direct median by the variant median. Below 1 means the variant was slower. Transfers, CPU checks and neighbor voting are outside this timing window.

## Investigate the result

On a machine with profiling access, run the following separately from normal timings.

```bash
compute-sanitizer --tool memcheck --target-processes all --error-exitcode 1 python verify.py ./gpu --synthetic-only
ncu --target-processes all --launch-skip 15 --launch-count 3 --section MemoryWorkloadAnalysis python verify.py ./gpu
```

The first five test shapes each launch three kernels. Skipping those 15 launches targets the full-size verification pass. Compare global load sectors and shared memory bank conflicts between variants. Save the GPU name, driver, runtime, raw timings and profiler observations. If padding changes the conflict count but leaves the median within normal variation, report that uncertainty.

For an independent extension, try a rectangular block or pre-transposed reference matrix. Include preprocessing costs when comparing full inference latency. Check every result against the same frozen data.

## Data

The fixture comes from [ModelForge](https://github.com/akash-decoder/modelforge) and uses the scikit-learn digits dataset from UCI Optical Recognition of Handwritten Digits. The native test client fetches the fixture separately by default. A changed export requires reviewing the new data before updating the digest in verify.py.


The site bundles [Inter](site/Inter-LICENSE.txt) under the SIL Open Font License.
