"""Setup for moe-dispatch-kernels.

Pure-Python package (Triton kernels JIT-compile at runtime — no nvcc build step).

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.MachineLearning/knowledge/frameworks/Triton.md
"""
from setuptools import setup, find_packages

setup(
    name="moe_dispatch_kernels",
    version="0.1.0",
    description="MoE trainer with Triton dispatch/combine kernels for sm_75 (T1200)",
    packages=find_packages(),
    py_modules=["model", "moe_layer", "upcycle", "trainer", "data_prep", "cli"],
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.4",
        "triton>=3.0",
        "transformers>=4.40",
        "datasets>=2.18",
        "numpy>=1.24",
    ],
    entry_points={
        "console_scripts": [
            "moe-cli=cli:main",
        ],
    },
)
