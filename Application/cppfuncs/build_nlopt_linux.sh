#!/usr/bin/env bash
# Builds NLopt 2.4.2 (the version used on Windows) into cppfuncs/nlopt-2.4.2-linux/ for Linux and macOS.
# Requires: curl, a C/C++ compiler, make, autoconf, automake, libtool.
set -euo pipefail

VERSION=2.4.2
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="$HERE/nlopt-$VERSION-linux"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

# a. source (GitHub tag; it lacks generated files, hence autogen and maintainer mode below)
curl -fsSL -o "$BUILD/nlopt.tar.gz" "https://github.com/stevengj/nlopt/archive/refs/tags/nlopt-$VERSION.tar.gz"
tar -xzf "$BUILD/nlopt.tar.gz" -C "$BUILD"
cd "$BUILD/nlopt-nlopt-$VERSION"

# b. configure
sh autogen.sh --no-configure
./configure --prefix="$BUILD/install" --enable-shared --enable-maintainer-mode \
    --without-python --without-octave --without-matlab --without-guile

# c. build and install the C library only (skips the language bindings in octave/, test/ and swig/)
LIBDIRS="util direct cdirect stogo praxis luksan crs mlsl mma cobyla newuoa neldermead auglag bobyqa isres slsqp esch api ."
make SUBDIRS="$LIBDIRS"
make SUBDIRS="$LIBDIRS" install

# d. copy to cppfuncs (installed in the temporary folder first, as autotools cannot install into a path with spaces)
rm -rf "$PREFIX"
mkdir -p "$PREFIX"
cp -R "$BUILD/install/include" "$BUILD/install/lib" "$PREFIX/"

echo "NLopt $VERSION installed in $PREFIX"
