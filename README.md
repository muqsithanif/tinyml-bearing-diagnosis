# tinyml-bearing-diagnosis

Bearing fault diagnosis on an ESP32, evaluated without data leakage and tested in an emulator.

A vibration window goes through a high-pass filter, a squared-envelope spectrum and a small int8 neural network, all running in the ESP32 firmware. The result is published over MQTT. The firmware runs unmodified in Espressif's QEMU, so it can be tested without a board. A virtual sensor replays the Paderborn University bearing dataset into it.

The study asks how well such a node would do on bearing damage it was **not** trained on. The models are trained on bearings with artificial damage (EDM, drilling, engraving) and tested on bearings that failed in accelerated lifetime tests. Every split is made by bearing, never by window.

Running the diagnosis on the sensor node itself is the TinyML predictive-maintenance setting reviewed by Njor et al. (2024). Lei et al. (2020) review machine-learning fault diagnosis more generally.

## Results in brief

| | Finding (test bearings never seen in training) |
|---|---|
| P1 | Trained on artificial damage, the envelope-feature MLP at 16 kHz reaches macro-F1 **0.671 ± 0.013** on real damage (extended split; 95 % CI over bearings 0.50–0.82). With the smaller training set of Lessmeier's split it reaches 0.410 ± 0.036, close to chance (0.33). |
| P1 | Outer-race damage is the weak class: recall 0.47. Two of the five real outer-race bearings (KA15, KA22) are recognised in under 10 % of windows. |
| P2 | At 16 kHz the features beat the CNN (0.671 vs. 0.567). At 4 kHz the CNN does about as well (0.665 ± 0.037), but its seed spread is about three times larger and it needs a 20.7 KB arena instead of 1.2 KB. |
| P3 | int8 quantization changes macro-F1 by at most 0.007 in any configuration. On 64 replayed windows the firmware gives the same class as PC TFLite every time. |
| P4 | The feature model is best at 16 kHz and loses 0.14 at 4 kHz. The CNN is best at 4 kHz. At 64 kHz both reach about 0.62. |
| P5 | A 20 s broker outage loses no results. A stalled task is reset by the watchdog after 9.9 s, and the sequence numbers continue after the reset. |
| — | A random window split, as used in much of the literature, reports 0.837 (MLP) and 0.917 (CNN) on the same data. That is 0.17 and 0.35 higher than splitting by bearing, and it ranks the two models the other way round. |

The deployed model (`extended_feature_mlp_fs16000`) is the extended configuration with the highest mean macro-F1. It was chosen after the test results were known, so its score is slightly optimistic for a model selected this way.

## Research questions

| | Question | How it is answered |
|---|---|---|
| P1 | Does a model trained on artificial damage recognise real damage? | Train on artificial, test on real bearings, split by bearing; per-bearing results |
| P2 | Physics features or a CNN on the raw signal, for a microcontroller? | Envelope-spectrum features + MLP vs. 1-D CNN: accuracy, parameters, arena, instructions |
| P3 | How much does int8 quantization cost? | Float32 vs. int8 on PC; firmware output vs. PC TFLite on the same windows |
| P4 | How does the sampling rate matter? | 64, 16 and 4 kHz (anti-aliased resampling, same 0.256 s window) |
| P5 | Is the node reliable as an IoT device? | Memory, instruction counts, results lost or duplicated during a link outage, watchdog recovery |

## Data and protocol

- **Dataset:** Paderborn University bearing dataset (Lessmeier et al., 2016). It has 32 bearings of type 6203: 6 healthy, 12 with artificial damage and 14 with real damage. Vibration was recorded at 64 kHz under 4 operating settings, with 20 recordings of about 4 s per setting. The data is downloaded from the official server by `scripts/download_paderborn.sh` and is not redistributed here.
- **Classes:** healthy, outer-race damage, inner-race damage. The three bearings with damage on both rings (KB) are excluded.
- **Windows:** 0.256 s, non-overlapping. The first 8 windows after a 50 ms filter start-up are used from each recording.
- **One unreadable file:** `N15_M01_F10_KA08_2.mat` cannot be parsed (SciPy: "Expecting matrix here"), so 2,319 of the 2,320 recordings of the 29 bearings used are available.
- **Splits.** In `lessmeier` and `extended` no bearing appears in both train and test, and this is asserted in code.
  - `lessmeier`: exactly Table 8 of Lessmeier et al. (2016). Train on 1 healthy and 6 artificial-damage bearings; test on 1 healthy and 10 real-damage bearings.
  - `extended`: same direction, but train on 3 healthy and all 12 artificial-damage bearings, and test on 3 healthy and all 11 real-damage bearings.
  - `random`: windows from all bearings pooled and split 70/30 at random. This is the common, leaky practice, included only to measure how much it inflates the score (Kapoor & Narayanan, 2023; Wheat et al., 2024; Zhao et al., 2020).
- **Hyperparameters:** fixed before any test result was seen, with no early stopping on test data. Five seeds per configuration.
- **Uncertainty:** mean ± SD over seeds. The 95 % confidence intervals use a bootstrap over test bearings, because windows from one bearing are not independent.

## Pipeline

```
virtual sensor (PC)            ESP32 firmware (QEMU)                                     PC
Paderborn .mat ──TCP──► acquisition ─► high-pass (2 biquads, esp-dsp)                   
 resample 64→16/4 kHz      task         ├─► RMS, kurtosis, crest, skewness               
 warm-up + windows                      └─► squared envelope ─► Hann ─► real FFT         
                                              └─► line strength at 1–3× shaft, BPFO, BPFI
                                        int8 MLP / CNN (TFLite Micro, ESP-NN)            
                                        store-and-forward queue (RTC memory, CRC) ─MQTT QoS1─► Mosquitto
                                        task watchdog on acquisition and processing        
```

The fault frequencies come from the 6203 geometry in Lessmeier et al. (2016, Table 1), using the standard kinematic formulas (Randall & Antoni, 2011): BPFO = 3.054 × and BPFI = 4.946 × shaft speed.

The feature model is an MLP with 13 inputs, two hidden layers of 16 units and 547 parameters. The CNN follows WDCNN (Zhang et al., 2017): a wide first kernel (4 ms, stride 1 ms), then three blocks of small kernels and global average pooling. Both are quantized to int8 after training (Jacob et al., 2018) and run with TensorFlow Lite Micro (David et al., 2021).

## Results

All numbers are macro-F1 over windows of the test bearings, mean ± SD over 5 seeds, unless stated otherwise. The CI column gives the range of the 95 % bootstrap intervals over test bearings across seeds. Recording-level F1 uses a majority vote over the 8 windows of a recording. Full table: `results/summary.md`; raw results: `results/runs/`.

| Protocol | Model | Rate | Macro-F1 float (mean ± SD, 5 seeds) | Range of 95% CI over test bearings | Macro-F1 int8 | Drop | Recording-level F1 | Params | int8 model |
|---|---|---|---|---|---|---|---|---|---|
| lessmeier | feature_mlp | 64 kHz | 0.271 ± 0.018 | 0.10–0.42 | 0.271 | -0.000 | 0.268 | 547 | 3.9 KB |
| lessmeier | feature_mlp | 16 kHz | 0.410 ± 0.036 | 0.28–0.57 | 0.410 | +0.000 | 0.397 | 547 | 3.9 KB |
| lessmeier | feature_mlp | 4 kHz | 0.338 ± 0.034 | 0.14–0.52 | 0.344 | -0.007 | 0.332 | 547 | 3.9 KB |
| lessmeier | raw_cnn | 64 kHz | 0.381 ± 0.012 | 0.21–0.53 | 0.381 | -0.001 | 0.371 | 9,955 | 22.8 KB |
| lessmeier | raw_cnn | 16 kHz | 0.353 ± 0.007 | 0.18–0.50 | 0.352 | +0.000 | 0.341 | 6,883 | 19.8 KB |
| lessmeier | raw_cnn | 4 kHz | 0.396 ± 0.025 | 0.24–0.53 | 0.397 | -0.001 | 0.397 | 6,115 | 19.1 KB |
| extended | feature_mlp | 64 kHz | 0.623 ± 0.013 | 0.46–0.78 | 0.625 | -0.001 | 0.625 | 547 | 3.9 KB |
| extended | feature_mlp | 16 kHz | 0.671 ± 0.013 | 0.50–0.82 | 0.670 | +0.001 | 0.706 | 547 | 3.9 KB |
| extended | feature_mlp | 4 kHz | 0.529 ± 0.014 | 0.40–0.63 | 0.524 | +0.004 | 0.580 | 547 | 3.9 KB |
| extended | raw_cnn | 64 kHz | 0.621 ± 0.017 | 0.50–0.74 | 0.624 | -0.002 | 0.658 | 9,955 | 22.8 KB |
| extended | raw_cnn | 16 kHz | 0.567 ± 0.029 | 0.43–0.70 | 0.569 | -0.002 | 0.573 | 6,883 | 19.8 KB |
| extended | raw_cnn | 4 kHz | 0.665 ± 0.037 | 0.43–0.85 | 0.666 | -0.001 | 0.697 | 6,115 | 19.1 KB |
| random | feature_mlp | 16 kHz | 0.837 ± 0.003 | 0.77–0.90 | 0.833 | +0.004 | 0.873 | 547 | 3.9 KB |
| random | raw_cnn | 16 kHz | 0.917 ± 0.009 | 0.85–0.96 | 0.918 | -0.001 | 0.943 | 6,883 | 19.8 KB |

Drop = float − int8 macro-F1. The 64 kHz CNN is trained for comparison only; its window buffers alone would not fit in the ESP32's free DRAM.

![Macro-F1 for the three splits](results/figures/leakage.png)

![Macro-F1 against sampling rate](results/figures/sampling_rate.png)

![Window accuracy per test bearing](results/figures/per_bearing.png)

![Confusion matrix of the deployed model](results/figures/confusion.png)

For comparison, Lessmeier et al. (2016, Table 9) report 62–75 % accuracy for vibration-based classifiers trained and tested on the same bearings as the `lessmeier` split, at setting N15_M07_F10. On that split and setting the models here reach 51 ± 2 % (feature MLP, 16 kHz) and 52 ± 8 % (CNN, 4 kHz). The feature sets, classifiers and window lengths differ, so this is not a like-for-like comparison.

## Verification

| Check | Result |
|---|---|
| Firmware DSP vs. Python (`firmware/test_app`, Unity in QEMU), real Paderborn windows | high-pass ≤ 3.2e-6 relative, envelope spectrum ≤ 1.7e-7 relative, time features identical, envelope features ≤ 3.6e-7 absolute (`results/firmware/dsp_equivalence_paderborn.txt`) |
| Same tests on synthetic signals (committed, run in CI) | `results/firmware/dsp_equivalence_synthetic.txt` |
| Python DSP against signals with a known answer | `tests/test_dsp.py` (simulated outer- and inner-race faults, sine statistics) |
| Firmware int8 output vs. PC TFLite on replayed windows | see system test below |
| Link outage, watchdog recovery | `firmware/system_test` (pytest-embedded + QEMU) |

### System test (P3, P5)

One QEMU run of `firmware/system_test/test_node.py` with the deployed model `extended_feature_mlp_fs16000`. The virtual sensor streams windows in real time. The node publishes to Mosquitto through a TCP proxy that the test can cut. Raw output: `results/system/system_test.json`.

| Phase | What the test does | Result |
|---|---|---|
| Equivalence | Compare the first 64 results from the node with PC TFLite on the same windows | 64/64 same class; largest probability difference 0 |
| Link outage | Close the proxy for 21.1 s, then reopen it | 170 results with no gap in sequence numbers and no duplicates; queue peaked at 80 of 96 entries; nothing dropped |
| Watchdog | Send a command that makes the processing task stop feeding the watchdog | Reset after 9.9 s, reported as `task_wdt`; sequence numbers continue (169 → 170); first new result 12.7 s after the stall |
| Memory | Status messages during the run | Lowest free heap 104,724 B; tensor arena used 1,164 B |

MQTT QoS 1 delivers at least once (Mishra & Kertész, 2020), so duplicates are possible after a reconnect. The subscriber removes them by (boot, seq); none occurred in this run.

On the ESP32 the default restart after a watchdog panic is a CPU reset. In QEMU the firmware then faulted in `esp_timer_init` on every boot. The firmware therefore does a full digital system reset from the task-watchdog hook (`firmware/main/app_main.c`). This has not been checked on a board.

The store-and-forward queue was empty when the stall began (`restored_from_rtc`: 0). This run therefore does not exercise restoring unsent results from RTC memory after a reset.

### Resources per model variant (P2, P4)

Measured by `scripts/measure_device.sh` in QEMU with `-icount shift=0`, then tabulated by `scripts/device_table.py`. Memory and compute are reported per variant, as in MLPerf Tiny (Banbury et al., 2021). Instruction counts are averages over 24 windows. They include interrupt handlers that ran on the same core in that interval.

| Variant | Image (B) | Static DRAM (B) | Arena used (B) | Min free heap (B) | DSP + features (instr) | Inference (instr) | Lower-bound time at 240 MHz (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `extended_feature_mlp_fs16000` | 623,011 | 26,372 | 1,164 | 95,332 | 3,732,916 | 31,891 | 15.6 + 0.1 |
| `extended_feature_mlp_fs4000` | 623,007 | 26,372 | 1,164 | 195,528 | 985,532 | 20,463 | 4.1 + 0.1 |
| `extended_raw_cnn_fs16000` | 675,971 | 116,676 | 28,108 | 8,592 | 3,749,837 | 6,872,873 | 15.6 + 28.6 |
| `extended_raw_cnn_fs4000` | 675,199 | 116,676 | 20,684 | 104,900 | 940,370 | 2,453,159 | 3.9 + 10.2 |

- The firmware computes the envelope features for every model, so the DSP column also appears for the CNN, which does not use them. A CNN-only build would skip that stage.
- The CNN builds reserve a static 96 KB arena (8 KB for the MLP), which is most of the difference in static DRAM. The 16 kHz CNN needs 28 KB of it, so its lowest free heap of 8.6 KB could be raised by about 60 KB with a tighter arena.
- At 4 kHz the lowest free heap is about 100 KB higher than at 16 kHz for both models, because the window-sized buffers (frames, filter output, FFT) are four times smaller.
- These builds reserve an 8 KB arena for the MLP; the deployed build in the system test reserves 2 KB, which is part of why its lowest free heap is higher.
- The times are lower bounds at 240 MHz, assuming one cycle per instruction. A 0.256 s window leaves headroom for every variant, but real latency has to be measured on a board.

## Reproduce

Everything runs on a PC with WSL2/Linux; no board is needed.

```bash
# 1. data (≈5 GB download; keeps only the vibration channel, ≈2.6 GB)
bash scripts/download_paderborn.sh
python scripts/prepare_data.py

# 2. experiments (CPU only) and figures
bash scripts/run_experiments.sh
python scripts/analyze.py

# 3. firmware DSP tests (ESP-IDF v5.5)
pip install -r firmware/requirements-test.txt
(cd firmware/test_app && idf.py build && pytest pytest_dsp.py --embedded-services idf,qemu --target esp32)

# 4. deployed firmware and system test: Mosquitto installed; ports 1883/1884/5555 free.
#    The test computes PC reference predictions with the Python in $BEARING_PY
#    (default ~/venvs/tinyml/bin/python), which needs requirements.txt installed.
python scripts/export_firmware_model.py artifacts/extended_feature_mlp_fs16000 --arena 2048
(cd firmware && idf.py build && pytest system_test --embedded-services idf,qemu --target esp32 \
    --build-dir build --qemu-extra-args="-nic user,model=open_eth")

# 5. memory and instruction counts per variant: rebuilds the firmware in ~/build/bearing_node
#    for each variant, so export the deployed model again afterwards
bash scripts/measure_device.sh extended_feature_mlp_fs16000:8192 extended_raw_cnn_fs4000:98304
python scripts/device_table.py
```

### Live demo

```bash
bash scripts/demo.sh      # needs tmux; BUILD=<dir> if the firmware was built elsewhere
```

One tmux window shows the firmware log, the virtual sensor and the results next to the true class. Keys in the results pane: `c` cuts the network link, `r` restores it, `h` hangs the processing task, `q` quits. `idf.py qemu` disables the emulated watchdogs by default; the script turns them back on.

## Limitations

- **Timing:** QEMU does not model the ESP32's timing, a known limit of firmware re-hosting (Wright et al., 2021). Memory figures and instruction counts are exact. Instruction counts are measured with `-icount`, where virtual time advances once per executed instruction. Times derived from them are lower bounds, because cache misses and pipeline stalls are not modelled. Real latency has to be measured on a board.
- **Data:** signals come from one laboratory test rig and one bearing type. A model trained here does not transfer to other machines without new data.
- **Sampling rate:** resampling 64 kHz recordings to 16 or 4 kHz is not the same as using a MEMS accelerometer, which has a different frequency response and noise. P4 shows a trend, not a sensor specification.
- **Sensor input:** the virtual sensor delivers calibrated float samples and the shaft speed taken from the operating setting. A real node needs a tachometer or drive signal, or a speed estimate.
- **Store-and-forward:** the queue is kept in RTC memory, which is meant to survive a software or watchdog reset but not a power loss. Restoring a non-empty queue after a reset is not covered by the system test. The queue holds results, not raw signals: a window that was received but not yet diagnosed when the node resets is lost, and the count of missing results does not show it.

## References

- Banbury, C., Reddi, V. J., Torelli, P., Holleman, J., Jeffries, N., Kiraly, C., Montino, P., Kanter, D., Ahmed, S., Pau, D., Thakker, U., Torrini, A., Warden, P., Cordaro, J., Di Guglielmo, G., Duarte, J., Gibellini, S., Parekh, V., Tran, H., Tran, N., Wenxu, N., & Xuesong, X. (2021). MLPerf Tiny benchmark. *Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks 1 (NeurIPS 2021)*. https://doi.org/10.48550/arXiv.2106.07597
- David, R., Duke, J., Jain, A., Reddi, V. J., Jeffries, N., Li, J., Kreeger, N., Nappier, I., Natraj, M., Regev, S., Rhodes, R., Wang, T., & Warden, P. (2021). TensorFlow Lite Micro: Embedded machine learning for TinyML systems. *Proceedings of Machine Learning and Systems, 3* (MLSys 2021). https://doi.org/10.48550/arXiv.2010.08678
- Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., & Kalenichenko, D. (2018). Quantization and training of neural networks for efficient integer-arithmetic-only inference. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 2704–2713). https://doi.org/10.1109/CVPR.2018.00286
- Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804
- Lei, Y., Yang, B., Jiang, X., Jia, F., Li, N., & Nandi, A. K. (2020). Applications of machine learning to machine fault diagnosis: A review and roadmap. *Mechanical Systems and Signal Processing, 138*, 106587. https://doi.org/10.1016/j.ymssp.2019.106587
- Lessmeier, C., Kimotho, J. K., Zimmer, D., & Sextro, W. (2016). Condition monitoring of bearing damage in electromechanical drive systems by using motor current signals of electric motors: A benchmark data set for data-driven classification. *PHM Society European Conference, 3*(1). https://doi.org/10.36001/phme.2016.v3i1.1577
- Mishra, B., & Kertész, A. (2020). The use of MQTT in M2M and IoT systems: A survey. *IEEE Access, 8*, 201071–201086. https://doi.org/10.1109/ACCESS.2020.3035849
- Njor, E., Hasanpour, M. A., Madsen, J., & Fafoutis, X. (2024). A holistic review of the TinyML stack for predictive maintenance. *IEEE Access, 12*. https://doi.org/10.1109/ACCESS.2024.3512860
- Randall, R. B., & Antoni, J. (2011). Rolling element bearing diagnostics—A tutorial. *Mechanical Systems and Signal Processing, 25*(2), 485–520. https://doi.org/10.1016/j.ymssp.2010.07.017
- Wheat, L., Mohrenschildt, M. v., Habibi, S. R., & Al-Ani, D. (2024). Impact of data leakage in vibration signals used for bearing fault diagnosis. *IEEE Access, 12*, 169879–169895. https://doi.org/10.1109/ACCESS.2024.3497716
- Wright, C., Moeglein, W. A., Bagchi, S., Kulkarni, M., & Clements, A. A. (2021). Challenges in firmware re-hosting, emulation, and analysis. *ACM Computing Surveys, 54*(1), 1–36. https://doi.org/10.1145/3423167
- Zhang, W., Peng, G., Li, C., Chen, Y., & Zhang, Z. (2017). A new deep learning model for fault diagnosis with good anti-noise and domain adaptation ability on raw vibration signals. *Sensors, 17*(2), 425. https://doi.org/10.3390/s17020425
- Zhao, Z., Li, T., Wu, J., Sun, C., Wang, S., Yan, R., & Chen, X. (2020). Deep learning algorithms for rotating machinery intelligent diagnosis: An open source benchmark study. *ISA Transactions, 107*, 224–255. https://doi.org/10.1016/j.isatra.2020.08.010

## License

Code: MIT. The Paderborn dataset is not included; cite Lessmeier et al. (2016) when using it.
