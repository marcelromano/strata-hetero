# Strata Hetero

Strata Hetero is a community fork of [Strata](https://github.com/Niko1221/Strata), whose MIT-licensed project credits Niko1221 and its contributors. The fork focuses on heterogeneous CPU, NVIDIA, and AMD engine support.

## Build and test

Build and run the CPU test suite with CMake:

```sh
cmake --preset cpu-check -S engine
cmake --build engine/build/cpu-check --parallel
ctest --test-dir engine/build/cpu-check --output-on-failure
```

GPU backends are optional and require their respective toolchains. This repository does not distribute model weights or claim upstream Strata binaries or releases as Strata Hetero releases.

## Model and component credits

- Qwen4-35B-A3B: Qwen team. See `notices/QWEN4-35B-A3B-APACHE-2.0.txt` for the applicable model notice.
- Muse-Glimmer 1.5: Meta.
- Inkling 2 Mini: Thinking Machines. See `notices/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt` for the source model and conversion notice.
- DFlash 2 port: tjm8874; see `notices/DFLASH2-TJM8874-MIT.txt`.

Model licenses and third-party component notices remain with their respective materials. See `LICENSE` for this fork's MIT license and attribution.
