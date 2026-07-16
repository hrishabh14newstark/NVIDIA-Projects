# GPU Compute & Hardware Verification Portfolio

A collection of projects spanning GPU kernel programming, RTL design, FPGA acceleration, and functional verification — built to demonstrate depth across the hardware/compute stack, from silicon-level design to high-performance software.

## Table of Contents

- [CUDA-Accelerated Signal Processing Library](#cuda-accelerated-signal-processing-library)
- [5-Stage Pipelined RISC-V Processor](#5-stage-pipelined-risc-v-processor)
- [FPGA-Based Neural Network Accelerator](#fpga-based-neural-network-accelerator)
- [UVM Verification Environment for AXI4-Lite Protocol](#uvm-verification-environment-for-axi4-lite-protocol)
- [GPU Matrix Multiplication Optimization Engine](#gpu-matrix-multiplication-optimization-engine)
- [Tech Stack Summary](#tech-stack-summary)

---

## CUDA-Accelerated Signal Processing Library

A GPU-accelerated DSP framework covering FFT, FIR filtering, convolution, and spectrogram generation.

- Developed GPU-accelerated FFT, FIR filtering, convolution, and spectrogram framework using CUDA
- Achieved **38x speedup** compared to an optimized CPU implementation
- Optimized memory access patterns using shared memory tiling and warp-level execution

**Tech:** CUDA, C++

---

## 5-Stage Pipelined RISC-V Processor

A fully pipelined 32-bit RISC-V CPU implemented in SystemVerilog, with hazard handling and verified functional correctness.

- Designed a fully pipelined 32-bit RISC-V CPU using SystemVerilog
- Integrated hazard detection, forwarding logic, and branch handling
- Verified processor functionality using a UVM testbench with **99% functional coverage**

**Tech:** SystemVerilog, UVM

---

## FPGA-Based Neural Network Accelerator

An FPGA inference accelerator for neural networks, built on the Xilinx Zynq platform.

- Built an FPGA accelerator for neural network inference on the Xilinx Zynq platform
- Implemented parallel MAC units and optimized memory architecture for inference acceleration

**Tech:** Xilinx Zynq, Verilog/SystemVerilog, HLS

---

## UVM Verification Environment for AXI4-Lite Protocol

A reusable, protocol-compliant UVM verification environment for the AXI4-Lite bus protocol.

- Developed a reusable UVM framework including drivers, monitors, assertions, scoreboard, and coverage collection
- Automated constrained-random verification and protocol compliance testing

**Tech:** SystemVerilog, UVM, AXI4-Lite

---

## GPU Matrix Multiplication Optimization Engine

A tiled matrix multiplication kernel suite optimized for GPU shared memory, benchmarked against cuBLAS.

- Implemented tiled matrix multiplication kernels using CUDA shared memory optimization
- Achieved performance close to cuBLAS benchmark levels

**Tech:** CUDA, C++

---

## Tech Stack Summary

| Domain | Tools & Languages |
|---|---|
| GPU Programming | CUDA, C++ |
| RTL Design | SystemVerilog, Verilog |
| Verification | UVM, SystemVerilog Assertions |
| FPGA | Xilinx Zynq, HLS |
| Protocols | AXI4-Lite |

---

## Author

**Hrishabh**
- Portfolio: [hrishabhportfolioo.netlify.app](https://hrishabhportfolioo.netlify.app)
- GitHub: [@hrishabh14newstark](https://github.com/hrishabh14newstark)
