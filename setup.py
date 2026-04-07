"""
Setup script for lumbar spine classification package.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="lumbar-spine-classifier",
    version="1.0.0",
    author="Medical AI Research",
    description="Deep learning for lumbar spine degenerative classification from MRI",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/lumbar-spine-classifier",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Healthcare Industry",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "lumbar-train=src.train:main",
            "lumbar-infer=src.inference:main",
            "lumbar-app=src.app:main",
        ],
    },
)
