# EconModelLocal

A copy of [EconModel](https://github.com/NumEconCopenhagen/EconModel) (version 0.17, commit `367f22048e49cad10cc54c3f09f5f313180cca6f`, MIT license, see `LICENSE`) with changes that let the C++ code of the application model compile and run on Linux as well as Windows. It is used only by the application model (`Application/DynamicTimeAllocationModel.py`). The illustrative model and the package `consav` use the regular EconModel installed from `pyproject.toml`.

Changes relative to the original (Windows behaviour is unchanged):

- `cppstruct.py`, `cpptools.py`: C++ `int` is mapped to `ctypes.c_int` instead of `ctypes.c_long` (8 bytes on Linux, 4 bytes on Windows).
- `cppcompile.py`: new compiler option `'gcc'` (default outside Windows), which compiles with `g++ -O3 -fopenmp -shared -fPIC -std=c++17` into a `.so` file and links NLopt from the folder in option `nlopt_dir` (default `cppfuncs/nlopt-2.4.2-linux`).
- `cpptools.py`: with `'gcc'`, the library is a `.so` file, the Windows NLopt DLL is not loaded, the OpenMP runtime (`libgomp.so.1`) is loaded once and kept loaded, and libraries are unloaded with `dlclose` instead of the Windows `FreeLibrary`.

`__init__.py`, `EconModel.py` and `jit.py` are unchanged.
