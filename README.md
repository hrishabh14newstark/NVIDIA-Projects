# NVIDIA Projects Portfolio

A comprehensive portfolio showcasing 20 high-performance engineering projects focused on low-level CUDA optimization, edge AI, LLM infrastructure, hardware description (ASIC/FPGA), computer architecture, and digital twin simulations.

---

## 📋 Table of Contents
- [Category 1: Low-Level CUDA & GPU Acceleration](#1-low-level-cuda--gpu-acceleration)
- [Category 2: Real-Time AI, Computer Vision & Edge Systems](#2-real-time-ai-computer-vision--edge-systems)
- [Category 3: Machine Learning Infrastructure & LLM Inference](#3-machine-learning-infrastructure--llm-inference)
- [Category 4: Hardware Description, ASIC & Computer Architecture](#4-hardware-description-asic--computer-architecture)
- [Category 5: High-Performance Graphics, Digital Twins & Systems](#5-high-performance-graphics-digital-twins--systems)
- [Skills Summary & Tech Stack Matrix](#skills-summary--tech-stack-matrix)

---

## 1. Low-Level CUDA & GPU Acceleration

### Project 1: Custom Matrix Multiplication Kernel using CUDA & CUTLASS
* **Description:** Designed and optimized custom GEMM (General Matrix Multiply) CUDA kernels from scratch, progressing from naive implementations to tiling, shared memory memory-coalescing, and Tensor Core acceleration using CUTLASS. Achieved over 90% peak compute utilization on NVIDIA Ampere/Ada Lovelace architectures.
* **Key Features:** Tiled GEMM with shared memory, double buffering / software pipelining, warp-level matrix operations (WMMA), CUTLASS integration.
* **Skills Needed & Used:** CUDA C++, Modern C++20, GPU Architecture (SMs, Warps, Shared Memory, Tensor Cores), CUTLASS Library, Memory Alignment & Coalescing, Nsight Compute / Nsight Systems profiling.

### Project 2: GPU-Accelerated Parallel Graph Processing Engine
* **Description:** Implemented a massive parallel graph processing framework on CUDA to execute algorithms like PageRank, Breadth-First Search (BFS), and Shortest Path on graphs with hundreds of millions of nodes/edges.
* **Key Features:** Compressed Sparse Row (CSR) graph storage layout, warp-centric and thread-centric workload balancing, atomic memory operations optimization, unified memory prefetching.
* **Skills Needed & Used:** Parallel Graph Algorithms, CUDA C++, Memory Coalescing, Lock-free Synchronization, CUDA Atomics, Load Balancing.

### Project 3: Custom Memory Allocator for Heterogeneous Computing
* **Description:** Built a high-performance custom dynamic memory manager designed specifically for heterogeneous Host-GPU memory architectures, reducing allocation overhead and fragmentation during high-frequency memory requests.
* **Key Features:** Free-list & pool allocation strategies, pinned host memory management, asynchronous CUDA stream allocations (`cudaMallocAsync`), page-locked memory page caching.
* **Skills Needed & Used:** C++ Memory Management, Heterogeneous Memory Models, CUDA Driver & Runtime API, PCIe Host-Device Transfer Bandwidth Optimization.

### Project 4: CUDA-Based Ray-Tracing Pipeline
* **Description:** Constructed a real-time ray tracing engine written natively in CUDA to simulate light transport, reflections, refractions, and bounding volume hierarchies (BVH) traversal directly on GPU hardware.
* **Key Features:** BVH tree construction and parallel stackless traversal, OptiX / OptiX-style ray intersection kernels, custom BSDF material shaders, Monte Carlo path tracing.
* **Skills Needed & Used:** CUDA C++, Computer Graphics, Ray-Tracing Principles, Acceleration Structures (BVH), Spatial Partitioning, OptiX SDK.

---

## 2. Real-Time AI, Computer Vision & Edge Systems

### Project 5: TensorRT Optimized Multi-Stream Video Pipeline
* **Description:** Developed a high-throughput, low-latency video analytical engine capable of decoding, processing, and inferencing 16+ parallel HD RTSP video streams concurrently.
* **Key Features:** DeepStream-style pipeline, ONNX model parsing, FP16/INT8 post-training quantization with calibration, zero-copy CUDA IPC memory sharing.
* **Skills Needed & Used:** NVIDIA TensorRT, DeepStream SDK, GStreamer, Video Decoders (NVDEC/NVENC), INT8 Quantization, C++ / Python API.

### Project 6: Jetson Edge AI Monitoring System with Isaac ROS
* **Description:** Deployed an edge monitoring solution on an NVIDIA Jetson Orin platform for autonomous operational tracking using Isaac ROS hardware-accelerated ROS 2 nodes.
* **Key Features:** Hardware-accelerated image processing (NVMM), ROS 2 humble workspace, real-time object detection and tracking, power/thermal throttling management.
* **Skills Needed & Used:** Embedded Linux, NVIDIA Jetson SDK (JetPack), ROS 2, Isaac ROS, Hardware Acceleration, Edge AI, Docker containerization.

### Project 7: Real-Time Human Pose Estimation & Gesture Controller
* **Description:** Built a zero-latency human pose estimation and gesture interpretation engine driving system commands via real-time camera feed.
* **Key Features:** Lightweight pose estimation neural networks optimized with TensorRT, CUDA keypoint extraction kernels, spatial-temporal gesture tracking logic.
* **Skills Needed & Used:** Computer Vision, TensorRT, OpenCV, MediaPipe / OpenPose, CUDA Kernel Acceleration, Real-time Multithreading.

### Project 8: Autonomous Navigation Agent with NVIDIA Omniverse / Isaac Sim
* **Description:** Simulated an autonomous mobile robot (AMR) in photorealistic virtual environments using NVIDIA Omniverse Isaac Sim, utilizing Synthetic Data Generation (SDG) for model training and domain randomization.
* **Key Features:** Photorealistic 3D environment creation, PhysX engine integration, ROS 2 navigation bridge (Nav2), synthetic dataset generator for obstacle avoidance.
* **Skills Needed & Used:** NVIDIA Isaac Sim, Omniverse Kit, Python API, ROS 2 Nav2, Robotics Kinematics, Synthetic Data Generation (SDG).

---

## 3. Machine Learning Infrastructure & LLM Inference

### Project 9: Custom LLM Inference Engine with FlashAttention
* **Description:** Architected an optimized, standalone C++/CUDA LLM inference engine from scratch implementing state-of-the-art attention kernels like FlashAttention-2 and KV-caching.
* **Key Features:** Custom FlashAttention CUDA kernel, paged KV-cache management, FP16/BF16 matrix multiplication, token streaming generator, dynamic batching.
* **Skills Needed & Used:** Transformer Architecture, CUDA C++, FlashAttention, Memory Bandwidth Optimization, C++ Multi-threading, PyTorch C++ Extensions (LibTorch).

### Project 10: Enterprise Multimodal RAG Pipeline using NVIDIA NIM
* **Description:** Designed and deployed an enterprise-grade Retrieval-Augmented Generation (RAG) system processing structured text, PDF, and vision data leveraging NVIDIA NIM microservices.
* **Key Features:** NVIDIA NeMo Retriever integration, vector database indexing (Milvus/Faiss), GPU-accelerated embeddings, LLM orchestration via NVIDIA NIM endpoints.
* **Skills Needed & Used:** NVIDIA NIM, NeMo Framework, Vector Databases (Milvus/Qdrant), Python, Fast-API, RAG Architecture, LangChain/LlamaIndex.

### Project 11: Multi-GPU Distributed Fine-Tuning Pipeline
* **Description:** Built a scaled distributed training pipeline for fine-tuning multi-billion parameter foundation models across multi-node GPU clusters.
* **Key Features:** Megatron-LM and DeepSpeed integration, Tensor Parallelism (TP), Pipeline Parallelism (PP), Data Parallelism (DP), NCCL inter-GPU communication tuning.
* **Skills Needed & Used:** PyTorch Distributed (torch.distributed), NCCL, Megatron-LM, DeepSpeed, Slurm Cluster Management, Multi-GPU / Multi-Node Networking.

### Project 12: High-Performance Distributed Key-Value Store (RAPIDS / cuDF)
* **Description:** Created an in-memory, GPU-accelerated distributed key-value storage and analytics engine for massive tabular data using RAPIDS cuDF and UCX communication protocol.
* **Key Features:** Zero-copy GPU memory transfers, NVLink and InfiniBand direct communication (GPUDirect RDMA), high-speed parallel table filtering and joins.
* **Skills Needed & Used:** RAPIDS cuDF, UCX/UCX-Py, GPUDirect Storage/RDMA, C++, Python, GPU Memory Management.

---

## 4. Hardware Description, ASIC & Computer Architecture

### Project 13: Verilog/SystemVerilog RISC-V CPU Core
* **Description:** Designed and synthesized a 32-bit 5-stage pipelined RISC-V (RV32I) processor core with full hazard detection and forwarding units.
* **Key Features:** Standard 5-stage pipeline (IF, ID, EX, MEM, WB), branch prediction unit, forwarding/stalling mechanism, SystemVerilog testbenches with UVM.
* **Skills Needed & Used:** SystemVerilog / Verilog, Computer Architecture, Digital Logic Design, RISC-V ISA, ModelSim/Icarus Verilog, EDA Synthesis Tools.

### Project 14: Hardware Accelerator for Neural Networks (NVDLA-style)
* **Description:** Designed a dedicated hardware accelerator (NVDLA architectural concept) for 2D convolution and matrix operations targeted for deep learning workloads on FPGA/ASIC.
* **Key Features:** Systolic array architecture, weight/activation buffers, configurable precision support (INT8/FP16), AXI4 bus interface integration.
* **Skills Needed & Used:** Hardware Description Languages (HDL), Systolic Arrays, Deep Learning HW Accelerators, AXI Protocol, Vivado / Synopsys Design Compiler.

### Project 15: PCIe / AXI Bus Protocol Controller
* **Description:** Implemented an AXI4-Lite and PCIe Gen 3/4 bus controller IP module facilitating high-bandwidth memory transfers between host processors and custom hardware engines.
* **Key Features:** Master/Slave state machines, burst transaction handling, split transactions, DMA engine integration, SystemVerilog assertions (SVA).
* **Skills Needed & Used:** PCIe Architecture, AXI4 Protocol, Bus Interconnects, SystemVerilog Assertions, Functional Verification, Hardware Interfaces.

### Project 16: GPU Functional Simulator
* **Description:** Developed a cycle-approximate functional GPU architecture simulator capable of executing custom SIMT (Single Instruction, Multiple Threads) instruction sets and analyzing cache hit rates and warp scheduling efficiency.
* **Key Features:** Warp scheduler simulation, scoreboarding mechanism, SIMT branching/divergence stacks, cache/memory hierarchy modeling.
* **Skills Needed & Used:** C++, Computer Architecture, SIMT Execution Model, GPGPU Microarchitecture, Performance Modeling & Metrics.

---

## 5. High-Performance Graphics, Digital Twins & Systems

### Project 17: Physically-Based Rendering (PBR) Engine with OpenUSD
* **Description:** Developed a modern, physically-based rendering engine using Universal Scene Description (OpenUSD) standards and Vulkan/Ray-Tracing pipelines for photorealistic asset rendering.
* **Key Features:** OpenUSD scene parsing and stage composition, Cook-Torrance BRDF shading models, image-based lighting (IBL), realtime ray-traced shadows and GI.
* **Skills Needed & Used:** OpenUSD API, C++, Vulkan / DirectX 12 / OptiX, Physically Based Rendering (PBR), Shading Languages (GLSL/HLSL/SLANG).

### Project 18: Digital Twin Factory Floor Simulation
* **Description:** Built a real-time factory digital twin powered by NVIDIA Omniverse and PhysX, streaming IoT sensor data to synchronize physical equipment state with the 3D visual simulation.
* **Key Features:** Real-time bi-directional IoT data streaming (MQTT/WebSockets), rigid body physics simulation, Omniverse Nucleus collaboration, USD scene composition.
* **Skills Needed & Used:** NVIDIA Omniverse, USD (Universal Scene Description), PhysX Engine, IoT Data Pipelines (MQTT), Python, C++.

### Project 19: High-Speed Network Packet Processor (DPDK / RDMA)
* **Description:** Designed a zero-copy, kernel-bypass high-speed network packet processing pipeline utilizing DPDK and InfiniBand RDMA / RoCE for ultra-low latency cluster communication.
* **Key Features:** Kernel-bypass packet capture, ring buffer queues, RoCE v2 implementation, zero-copy packet transfer into GPU memory (GPUDirect RDMA).
* **Skills Needed & Used:** C++, DPDK (Data Plane Development Kit), RDMA / InfiniBand, Linux Networking, Kernel-Bypass Protocols, PCIe Bandwidth Tuning.

### Project 20: Linux Kernel Driver for a PCIe Virtual Device
* **Description:** Wrote a fully functional custom Linux character device driver for a simulated PCIe hardware accelerator device, exposing user-space control interfaces via ioctl and DMA memory mappings.
* **Key Features:** Character device registration, DMA buffer allocation (`dma_alloc_coherent`), interrupt handling (MSI-X), memory mapping (`mmap`), sysfs/procfs interfaces.
* **Skills Needed & Used:** Linux Kernel Programming, C, PCIe Device Drivers, Memory Management (DMA, Page Tables), Concurrency & Synchronization (Spinlocks, Mutexes).

---

## 📊 Skills Summary & Tech Stack Matrix

| Skill Category | Technologies & Tools Used |
| :--- | :--- |
| **GPU Programming & Compute** | CUDA C/C++, CUTLASS, TensorRT, OptiX, OpenCL, Thrust, cuBLAS, cuDNN, cuDF, FlashAttention |
| **NVIDIA Platforms & SDKs** | NVIDIA NIM, DeepStream, Isaac ROS, Isaac Sim, Omniverse (OpenUSD), NeMo, Megatron-LM |
| **Languages & Frameworks** | C++, C, Python, SystemVerilog, Verilog, PyTorch, LibTorch, ROS 2, OpenUSD |
| **Hardware & Architecture** | RISC-V ISA, ASIC/FPGA Synthesis, AXI4, PCIe Gen4/5, Systolic Arrays, NVDLA Architecture, SIMT Scheduling |
| **Systems & Networking** | Linux Kernel Driver Development, DPDK, RDMA / RoCE, GPUDirect, POSIX Threads, DMA, Memory Allocators |
| **Tools & Profiling** | Nsight Systems, Nsight Compute, ModelSim, Vivado, Docker, Git, CMake, GDB |

---

## 🚀 How to Run & Requirements
Each folder in this repository contains its own independent project directory with individual build scripts (`CMakeLists.txt`, `Makefile`, or `build.sh`), hardware requirement documentation, and execution guides.

```bash
# Example for building CUDA projects
cd 1_low_level_cuda/1_matrix_multiplication
mkdir build && cd build
cmake ..
make -j$(nproc)
./matrix_mul_cuda
```
## Author

**Hrishabh**
- Portfolio: [hrishabhportfolioo.netlify.app](https://hrishabhportfolioo.netlify.app)
- GitHub: [@hrishabh14newstark](https://github.com/hrishabh14newstark)
