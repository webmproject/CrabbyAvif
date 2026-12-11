#!/usr/bin/env python3

# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generates kernels.rs: the 1D inverse transforms of the x86 kernels.

Usage (from the crate root):
  python3 src/decoder/av1/dsp/x86/itx/gen_kernels_x86.py
    > src/decoder/av1/dsp/x86/itx/kernels.rs

The butterfly networks (spec 7.13.2) and their zero propagation are the
ones of `src/decoder/av1/dsp/itx/gen_kernels.py`, executed here with a
different code emitter. The output has one `macro_rules!` macro per
transform (`itx_idct8!` .. `itx_idct64!`, `itx_iadst8!`,
`itx_iadst16!`) defining its kernels for one lane flavor. A flavor
module (16-bit or 32-bit lanes) instantiates the transforms it uses and
provides the vector type `V`, the clamp type `Rc` and the operations

* `m1::<K>(a)`: `Round2(a * K, 12)`,
* `m2::<KA, KB>(a, b)`: `Round2(a * KA + b * KB, 12)`,
* `add(r, a, b)` / `sub(r, a, b)`: clamped sum / difference,
* `clamp(r, a)` / `nclamp(r, a)`: clamped `a` / `-a`,
* `neg(a)`: `-a`.

As in the `std::simd` lane kernels, the magnitude of every value is
tracked and checked so that no 32-bit product sum overflows for inputs
and clamping ranges of at most 18 bits.
"""

import contextlib
import importlib.util
import io
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_GEN = os.path.join(_HERE, "..", "..", "itx", "gen_kernels.py")


def _load_networks():
    # gen_kernels.py writes its own output when loaded; discard it.
    spec = importlib.util.spec_from_file_location("gen_kernels", _GEN)
    mod = importlib.util.module_from_spec(spec)
    argv = sys.argv
    sys.argv = [_GEN]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    return mod


gk = _load_networks()
ZERO = None
IN_BOUND = 1 << 17
I32_MAX = (1 << 31) - 1


class X86Net:
    """Symbolic transform state emitting flavor-generic Rust code."""

    def __init__(self, n, nz, lanes=False, in_map=None):
        self.n = n
        self.nz = nz
        self.lines = []
        self.count = 0
        self.bound = {}
        self.loaded = set()
        self.uses_r = False
        self.t = [f"i{i}" if i < nz else ZERO for i in range(n)]
        for i in range(nz):
            self.bound[f"i{i}"] = IN_BOUND

    def barrier(self):
        pass

    def use(self, v):
        if v is not ZERO and v.startswith("i") and v not in self.loaded:
            self.loaded.add(v)
            self.lines.append(f"let {v} = t[{int(v[1:])}];")

    def var(self, expr, bound):
        name = f"v{self.count}"
        self.count += 1
        self.lines.append(f"let {name} = {expr};")
        self.bound[name] = bound
        return name

    def perm(self, idx):
        copy = list(self.t)
        self.t = [copy[idx(i)] for i in range(self.n)]

    def B(self, a, b, angle, flip):
        ta, tb = self.t[a], self.t[b]
        self.use(ta)
        self.use(tb)
        c, s = gk.cos128(angle), gk.sin128(angle)

        def lin(terms):
            terms = [(v, k) for v, k in terms if v is not ZERO and k != 0]
            if not terms:
                return ZERO
            total = sum(self.bound[v] * abs(k) for v, k in terms) + 2048
            assert total <= I32_MAX, "kernel may overflow"
            bound = (total >> 12) + 1
            if len(terms) == 1:
                (v, k), = terms
                return self.var(f"m1::<{{ {k} }}>({v})", bound)
            (v0, k0), (v1, k1) = terms
            return self.var(f"m2::<{{ {k0} }}, {{ {k1} }}>({v0}, {v1})", bound)

        if tb is ZERO and c == s:
            x = lin([(ta, c)])
            self.t[a], self.t[b] = x, x
            return
        x = lin([(ta, c), (tb, -s)])
        y = lin([(ta, s), (tb, c)])
        if flip:
            x, y = y, x
        self.t[a], self.t[b] = x, y

    def H(self, a, b, flip):
        if flip:
            a, b = b, a
        x, y = self.t[a], self.t[b]
        if x is ZERO and y is ZERO:
            return
        self.use(x)
        self.use(y)
        self.uses_r = True
        for v in (x, y):
            if v is not ZERO:
                assert self.bound[v] * 2 <= I32_MAX
        if y is ZERO:
            sa = self.var(f"clamp(r, {x})", IN_BOUND)
            self.t[a], self.t[b] = sa, sa
        elif x is ZERO:
            self.t[a] = self.var(f"clamp(r, {y})", IN_BOUND)
            self.t[b] = self.var(f"nclamp(r, {y})", IN_BOUND)
        else:
            self.t[a] = self.var(f"add(r, {x}, {y})", IN_BOUND)
            self.t[b] = self.var(f"sub(r, {x}, {y})", IN_BOUND)

    def neg(self, i):
        if self.t[i] is not ZERO:
            v = self.t[i]
            self.use(v)
            self.t[i] = self.var(f"neg({v})", self.bound[v])

    def finish(self):
        for v in self.t:
            self.use(v)
        for i, v in enumerate(self.t):
            self.lines.append(f"t[{i}] = {v if v is not ZERO else 'zero()'};")
        return self


def kernel(name, doc, n, net, out):
    r = "r" if net.uses_r else "_r"
    out.append(f"        /// {doc}")
    out.append("        #[inline(never)]" if n >= 32 else "        #[inline]")
    out.append("        #[target_feature(enable = $feat)]")
    out.append(f"        fn {name}(t: &mut [V; {n}], {r}: Rc) {{")
    for l in net.lines:
        out.append("            " + l)
    out.append("        }")
    out.append("")


def dispatcher(name, n, variants, out):
    """`name(t, nz, r)`: the smallest variant with at least `nz` inputs."""
    out.append(f"        /// {name.upper()} with only the first `nz` inputs non-zero.")
    out.append("        #[inline]")
    out.append("        #[target_feature(enable = $feat)]")
    out.append(f"        fn {name}(t: &mut [V; {n}], nz: usize, r: Rc) {{")
    out.append("            match nz {")
    for k in variants[:-1]:
        out.append(f"                ..={k} => {name}_nz{k}(t, r),")
    out.append(f"                _ => {name}_nz{variants[-1]}(t, r),")
    out.append("            }")
    out.append("        }")
    out.append("")


HEADER = """\
// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Generated by src/decoder/av1/dsp/x86/itx/gen_kernels_x86.py; do not
//! edit.
//!
//! Straight-line 1D inverse transforms (spec 7.13.2) over lane vectors
//! (one transform per lane), as one macro per transform instantiated by
//! each lane flavor (see the generator for the operations it must
//! provide).
//! `*_nzK` variants assume that only the first `K` inputs are non-zero;
//! each kernel reads `t[..K]` and writes `t[..n]`.
"""


def family(name, n, variants, gen, doc, out):
    """Emits macro `itx_{name}!($feat)` defining the `{name}_nzK` kernels
    and their dispatcher `{name}(t, nz, r)`."""
    out.append("#[rustfmt::skip]")
    out.append(f"macro_rules! itx_{name} {{")
    out.append("    ($feat:literal) => {")
    for nz in variants:
        d = f"{doc} with inputs `{nz}..` zero." if nz < n else f"{doc}."
        kernel(f"{name}_nz{nz}", d, n, gen(nz), out)
    dispatcher(name, n, variants, out)
    out.append("    };")
    out.append("}")
    out.append(f"pub(super) use itx_{name};")
    out.append("")


def main():
    out = [HEADER]
    for N in range(3, 7):
        n = 1 << N
        variants = [k for k in (1, 2, 4, 8, 16, 32) if k <= n]
        family(f"idct{n}", n, variants, lambda nz, N=N: gk.dct(N, nz, net=X86Net),
               f"Inverse DCT{n}", out)
    for n, fn in ((8, gk.adst8), (16, gk.adst16)):
        variants = [k for k in (1, 2, 4, 8, 16) if k <= n]
        family(f"iadst{n}", n, variants, lambda nz, fn=fn: fn(nz, net=X86Net),
               f"Inverse ADST{n}", out)
    sys.stdout.write("\n".join(out).rstrip() + "\n")


if __name__ == "__main__":
    main()
