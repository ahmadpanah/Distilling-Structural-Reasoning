from setuptools import setup, find_packages

setup(
    name="distilling-structural-reasoning",
    version="1.0.0",
    description=(
        "Efficient Semantic Parsing via Chain-of-Thought Rationalization "
        "and Contrastive Demonstration Selection"
    ),
    author="Seyed Hossein Ahmadpanah",
    author_email="h.ahmadpanah@iau.ac.ir",
    url="https://github.com/yourusername/distilling-structural-reasoning",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.40.0",
        "peft>=0.10.0",
        "sentence-transformers>=2.6.0",
        "numpy>=1.24.0",
        "tqdm>=4.65.0",
        "accelerate>=0.27.0",
    ],
    extras_require={
        "dev": ["pytest", "black", "isort"],
        "fast": ["vllm>=0.4.0"],
        "quantization": ["bitsandbytes>=0.43.0"],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    keywords=[
        "semantic parsing",
        "natural language processing",
        "knowledge distillation",
        "chain-of-thought",
        "contrastive learning",
    ],
)
