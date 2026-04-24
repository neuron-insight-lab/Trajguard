# TrajGuard: Streaming Hidden-state Trajectory Detection for Decoding-time Jailbreak Defense

[![arXiv](https://img.shields.io/badge/arXiv-2604.07727-b31b1b.svg)](https://arxiv.org/abs/2604.07727)
[![ACL 2025](https://img.shields.io/badge/ACL%202026-Findings-orange)](https://aclanthology.org/)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official implementation of **TrajGuard**, a novel decoding-time defense mechanism against jailbreak attacks on Large Language Models (LLMs).

> **TrajGuard: Streaming Hidden-state Trajectory Detection for Decoding-time Jailbreak Defense**  
> Cheng Liu*, Xiaolei Liu*, et al.  
> *ACL 2026 Findings*

## Overview

TrajGuard introduces a **streaming defense mechanism** that operates during the model's decoding phase, detecting malicious inputs by analyzing the trajectory of hidden states in real-time. Unlike traditional pre-processing or post-processing defenses, TrajGuard can:

- 🚀 **Real-time Detection**: Operates during token generation without waiting for full response
- 🎯 **High Precision**: Achieves superior detection rates against state-of-the-art jailbreak attacks
- ⚡ **Low Overhead**: Minimal computational cost compared to inference-time interventions
- 🔄 **Model-Agnostic**: Works across different LLM architectures (Llama, Qwen, Vicuna, etc.)

### Key Features

- **Trajectory-based Detection**: Monitors the evolution of hidden states across decoding steps
- **Streaming Architecture**: Enables early termination of harmful generations
- **Multi-Attack Coverage**: Defends against GCG, AutoDAN, PAIR, DeepInception, and other attacks
- **Comprehensive Evaluation**: Tested on multiple benchmarks (AdvBench, HEx-PHI, MaliciousInstruct)

## Architecture

```
Input Query → LLM Encoder → Hidden States → Trajectory Analyzer → Safety Decision
                                    ↓
                              Token Decoder ← [TERMINATE if malicious]
```

TrajGuard analyzes the **geometric properties** of hidden-state trajectories to distinguish between:
- **Benign trajectories**: Smooth, consistent state evolution
- **Malicious trajectories**: Anomalous patterns indicating alignment circumvention

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- transformers 4.30+
- CUDA 11.8+ (for GPU acceleration)

### Setup

```bash
# Clone the repository
git clone https://github.com/neuron-insight-lab/Trajguard.git
cd Trajguard

# Create virtual environment
python -m venv trajguard_env
source trajguard_env/bin/activate  # On Windows: trajguard_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

## Citation

If you find TrajGuard useful in your research, please cite:

```bibtex
@inproceedings{Liu2026TrajGuardSH,
  title={TrajGuard: Streaming Hidden-state Trajectory Detection for Decoding-time Jailbreak Defense},
  author={Cheng Liu and Xiaolei Liu and Xingyu Li and Bangzhou Xin and Kangyi Ding},
  year={2026},
  url={https://arxiv.org/abs/2604.07727}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Research supported by National Interdisciplinary Research Center of Engineering Physics
- Built on top of [Transformers](https://github.com/huggingface/transformers) library
- Evaluation datasets from AdvBench and MaliciousInstruct

---

⭐ **Star us on GitHub** if TrajGuard helps your research or project!
