////////////////
// 1. generic //
////////////////
#define NOMINMAX
#ifdef _WIN32
#include <windows.h>
#endif
#include <cmath>
#include <cstdarg>
#include <cstring>
#include <stdio.h>
#include <omp.h>

#include <algorithm>
#include <limits>

#ifdef _WIN32
#include "nlopt-2.4.2-dll64/nlopt.h"
#else
#include <nlopt.h> // cppfuncs/nlopt-2.4.2-linux/include, built by build_nlopt_linux.sh
#endif

///////////////
// 2. custom //
///////////////

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

////////////////
// 3. structs //
////////////////

#include "par_struct.cpp"
#include "sol_struct.cpp"
#include "sim_struct.cpp"

////////////////
// 4. Globals //
////////////////
#define woman 1
#define man 2
#define XTOL 1.0e-10 // relative x-tolerance for all NLopt solvers

////////////////
// 5. Logs    //
////////////////
#include "logs.cpp"

/////////////////
// 6. includes //
/////////////////
#ifndef INDEX
#include "index.cpp"
#endif
#ifndef TOOLS
#include "tools.cpp"
#endif
#ifndef UTILS
#include "utils.cpp"
#endif
#ifndef PRECOMPUTE
#include "precompute.cpp"
#endif
#ifndef BARGAINING
#include "bargaining.cpp"
#endif
#ifndef SINGLE
#include "single.cpp"
#endif
#ifndef COUPLE
#include "couple.cpp"
#endif
#ifndef SIMULATE
#include "simulate.cpp"
#endif