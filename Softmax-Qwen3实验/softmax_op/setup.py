from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


setup(
    name="fastsoftmax",
    version="0.1.0",
    description="CUDA softmax kernel optimization experiments",
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            name="fastsoftmax._C",
            sources=["csrc/bindings.cpp", "csrc/kernels.cu"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "-std=c++17",
                    "--expt-relaxed-constexpr",
                    "-lineinfo",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(no_python_abi_suffix=True)},
    zip_safe=False,
)
