# Third-party notices

m11-emulator is licensed under the GNU General Public License, version 2 only
(see [LICENSE](LICENSE)). It includes no third-party source files, but it does
build on the work below.

## matnetik/m11-firmware-notes

The `.FW` container and image-table readers (`m11lab/container.py`, its C
counterpart `m11_lz_decompress` in `m11lab/_native/m11_simd.c`, and
`m11lab/image.py`) are based on the format notes and tools published at
<https://github.com/matnetik/m11-firmware-notes>, under this licence:

    MIT License

    Copyright (c) 2026 notmattlara

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## Unicorn

m11-emulator needs [Unicorn](https://github.com/unicorn-engine/unicorn), which `pip`
downloads separately. It is not part of this repository or of the m11lab
packages. Its upstream repository is under the GNU General Public License,
version 2, and some of the QEMU code in it may be under version 2 only. m11-emulator
is under version 2 too, so the two are compatible. If you
distribute them together, for example as one application or container image,
follow version 2 for the whole, including its source code requirements.

## Capstone

[Capstone](https://github.com/capstone-engine/capstone) (BSD licence) is
optional, used by one script in `experiments/`, and not included.

## Names

Leica and other camera and product names belong to their owners, who have not
reviewed, approved or endorsed this project. The film looks are colour formulas
written for this project. They are not copies or measurements of any film, or of
any manufacturer's looks.
