# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Regression tests for the native loader, JPEG limits and backend parity."""
from __future__ import annotations

import base64
import contextlib
import math
import os
import random
import stat
import struct
import tempfile
import unittest
import warnings
import zlib
from pathlib import Path
from unittest import mock

from m11lab import _simd, dng, focus, jpeg
from m11lab.lut import CubeLut, FilmRecipe

# A 48x48 photo-like pattern encoded by macOS ImageIO at quality 60 (metadata removed), and
# the luma ImageIO itself decodes from it. Unlike hand-built fixtures it has AC coefficients.
_REAL_JPEG = base64.b85decode(
    '|JeV)01*fPFaR(E0U`hb5di}c0sq7R9{>OW1pxs80RaI300000000010s{mE1_uZU3Jd?l0JRVR0s#X90t5pE1q1{D00Dgg0'
    's{a95d{(<F+m0sQDFxnaTGFvk)a49Lb1UWQqk}vGh%Xr2?`b$7#SKRCMPH<Dl|1VH#j*uLqtVJM@UIZQ&d$}S6EqEV`OD!XJ'
    '~0^b98lfcX)YvgM@{Khlq)al9QB`mY0~BnxdnmrKYE-sj9NGw6(UkxVgH*!^FkL$H>Xb($mz{*4NnC+Tr5k<mKk)=;`Y5^7H'
    'id_V@Vt`v1fL9{~UZ0RaI40RaI40RR91000010s{mE1_uZU3Jd?l0JRYS0s#U91Oo&I1q1{D0Rndb0RjUN1O*{61`<J02Vrp'
    '&A~Jyp6he`qvB3!=Gg9ysVsg<679=#`CGi&+85$-hC@Cs6Ha9pqIzvQ7Mn_0VN>fx-R##YAT4Q8oW@l(=YIAgTc6WGrdV+(5'
    'g@%WSiHeewl$Dm3n3<ZQqok##r>Lo_va__cwzs&sy28W6#m2|T$;#5x)YaD4*xB0R<K*S$=jiF`^7Hid_V@Vt`v2PiLjVK>1'
    'Ox;G1_T5K2?hoR2@DAd2?-1j3=9km3=a|y4-XFy4-yg*5)u*;5)~B{6%`d385tQF92^`R92^`R9321K07C%;1qBBO2Mh-X3>'
    '_2@6dfHM9UUDV9UUDV9UUDV9UUDV9UUDV9UUDV9UUDV9UUDV9UUDV9UUDV9UUDV9UUG2-2emt1OM6p3<CiG0ucid06zf2kK#'
    'V1s%nV^hHyz7eGN(Cj|uDEBD9K2o!eM9U&6hA!@mu*eGb^&+^QstgSY?>QQo$^P2&v<N75&WcFNJH+q>q+UYV#(U?jLREr&H'
    'q@10b)x{|ZATmJydxA&v#XlJyclwu>2(7lsa{=H69;P1n&GfC29p8IY>vFGY)ri<eZ3&Z18iq~%CSLyUM<Q9Jsb-hk&`+YFT'
    'kq!V%g&7{)b4>8RgLNHh9c82;B`RD2fZK8bBOK$LXWqRWW?l8#uC8faNBcd;nl1kT6OpU(ult7g?vIelcz(T17F~?aD!y4pt'
    'FqZ%FMqsW7<@w2b&V57hRb#h(Hwn6TGG51t?Te>Qr+&_(nr_*>h&)Ocmqh&d^x7gs%?~|%8}-L*yQIKsr+l>%_qZ;;yZ0Qf&'
    '`Kf6%GLD*jG$Ark)EGE+xw-UKQJ>qxO?iio1J%%eVKVk!KP5s>||P8me*kt^WW}^*_x2(7|tsTHlDTg^VoC6oi5R$3c<Es~Y'
    'En^_#m7w8&a0*;%9~o)@0~0F8R@h5j1oo)|%>PIDw!IDBKCJqN8{@#l>6M9{7+6Ka)=pxOS|Am=&stp2@;!^vd0T5ef{-Rac'
    '5<e;r|s&2H5^iQvu_W5pihW^i~Ln@*Bt)%VKt3G+Nv$wE;ZS9aEfHFV;u>cLtfHF=wHGUc9w~$S5BSj#{41}o}7(9<qaaE$0'
    'IpRs8JCa2Vr_>RUYD)a?5b92(-Fvw<?|tvq_v_y0?eytV_DY>Jxh-V6Tl|WCF!6@Cntqw5X{4bySYo{Ap&fJUQfdDH4>dm%F'
    '1LHCD>F$XMTsPIIPJ$u_8lw28cXP!b^funWLvP@V?3Vu&tNJK7yL=nJTAT=)AZ1UM<gH<*PI^2de`asR(To_rHXV^u#$?3T&'
    'cxXP6|>`_+xoSqq<9fGx>it&ETq6z;N9aWUQpN<@ObAXVqHPKmXCexcHH*c&g;-)@aeJryGIJG0#j7O3=FSCbK=Cn|Zobn0N'
    'VckI&Y<Q^H>lG@lAGU+N_Yi>MuW<Gwv={{X~4A88P2Ee@BpS`{Gf<F8C(K9vhO$4X1;w144EJ5zQ_T$*0dUgOc!)u#9CkFBA'
    'dNBbiYg~;f8mUn)Bzj4fbJ@{v!uAM!`ru$Ikwq%SDF`R-uD-zSiJ`mFmtNop5iFF)qk;+}9C_C*8a0vq$9N>|h5-ZL8JLCOd'
    'QA?``goLPJl<Cht-n6~}_-CzM{{U+08kx*$7?3lbc<u+ScjK~3F0a<HlTvNP;+FikYo7PNCI0|<e`m|LlDExd*lbk{zX0=mY'
    '?LJ$zT%TgNk!Q-ouAI-4Nu0p-Oh`p#c8@#p6j>Ej339=wQW8bYQ86vUDR(~kV_;dX&J@{9dbP@*R<aUXm)-Z(dBKb(A@mn`0'
    '9PL=~4Kn;(m|exHbJg*lv<JA{k6$lb>%|>xN~7sfv~Z3rg8qZ`r+6dHLgeNqg^CQ%2g~vOJ}o)t(h$@;VlmvyI)leO{;h1OM'
    '3'
)
_REAL_LUMA = zlib.decompress(base64.b85decode(
    'c-lpicT?J19>!n7&d%)KT$AigZo0|FB*qr8#DZN^te^p<2>2@$1q4wL8;U51H6kctK}E!ZB?5{a3yMZfaT9NHb8nK(&CI@n#'
    'mwI9nK^U*d7kHd&NJULIWaagFk~|IX%v#|$op6Ra?UrCE>&x|V3BnC@a5{z)ZU??C{NTtjYENC#NAPSuc}p{RyQ|PaFW9AUG'
    'cbzBue@w$EAX@PRsG@MUCFR(u_e-iqnF^Ddb>pb$f$Yz^bee@>xJqnBPBd`(ev;wjGB~CLdTjdOj;_8J^;V`y}AQy$}Ry^y7'
    'LFo0^A*84MN!&PYUth9q)YX7^8D_O~c?a~mrfE>EG(y?f;`Cd4b0A;6}yDA~y<R4x@{aCvxKPI@LzHnREa=U<G?($>)_a}^#'
    'hs80CF1Az(iM~WJ0jI89Ch_L8v8oji(j#JEGF!_V?N1y+AJ6Ka9RH{|9sQ7$dq{q1sLULSoXLm(yRB&KmXnaAjMA6;Xs%Vr}'
    'N)4+oKD>7|Gw~$0ScLUKJOQKraSg>GlS<~TJzasmK7rvVo~Wa5YG$NY(^=nUTsk;8T;=29lk=EV)IC2ejPmr&l=6Aa%iCl6z'
    '<}TwEGW`WF758F&yMKY+caYfOJ;3O<bz-|IWzpGUqLA`KCDEqmi50rnKLA3;tR`^a^3j+rt76^d9tUyrlz%{iJKSc9gd@>_+'
    '9qSsgM;2CY|$2jdQE7i2@7cssa7@@|Nr9mlyWIRtYs<P{zQd26%?z1eu6?k@WU{dHcdAXIs~XU0%VjZ0es}v@P!+9vvNTjLH'
    'Q-N*a-hONn`SH<D6?M@QkCMlHPqjz4yvsuq^Zpyr-Y%f{a3=HA}!#-_PbNJ0gLCTFEaNBjGw3);oRT+Yz4(`elLyj4{@qJ5H'
    'TG%s$tj<z;-)~!<}btx(K(arl2DXFOB@QB<FgG$7fnq5azCdXSlhpnnZAr{xRT?hO2xfxTRva^z$5P0X}^@tQ)4grf1>lP>5'
    'CGEE3z0v*|r{M{{67adPw&mR0SsT~uIuxZMdV0iz8<)JvYzD*x0GRXEHX!e^AFXNI2j?3QvH3Z-&+ly7ZB|ofQ$3#v((>Yiy'
    '*#gwK{_3VAP}N6?Z&!R<I=c{SJPU0%{wLL>fbGMrqLl)WpNP`B<E!!A3Z2^3t<pGvlPH31vPU0v<A)*%JOb_ro`X6q*2xixg'
    '0*HkO`49VuSqeG9mW@LATuPg8`9L)64VqiONOZ@+Hut!Yhg>1Wa}TOlKCdG0Cwp01VUJ;om$k9W3B7C9T<>mmj5v-H+soFa!'
    '{vo)VRiOJlJ3A_AF80O_Dx=q7UGf4c%G5=UO}2uMSQ#8oQ+eo{<WSO_u~WQ$}iC8Z+B{ZKjtoE<O&a$g41$n4Pb7en#sXxhM'
    '_R1u8uK?KKA`O>z2eRqe7;g+~bKmY;&I^gy(;Jm`ftDa~vL@b+L&}#yGeS)Ji%A{JuoONQTpK?awW``l*+Xku76Hem&pj>&K'
    'P~&jT3_W}lj=~X@BMaNdFIS$8QQ<QZ$esVc1?SVN^P|&*hMo@N$*FZLBpQt?5}Ry$Cm-H#&YM_g(P!QKsi#ANULk?lYc=*xe'
    '|T>mz+{ryjop@=laK%YZP(I61>tY4K;QG39mCxm?!=*O(EP9Cp^l2C9>cV4eecDqSBHDnLGD@gAjJ5d59O=o=KBX7pElc`TF'
    'p#Cn|^A^xxclw>vSwFn&b=+b{Fri|4%uCWpp^FCJ(;sRaT62KS?${Ti!W3+*n;%oEw~I;^6Xtv+;qx>jf3oqr++A+G`sPXb?'
    'yH+t)Xp&s{dNX?UQvy%-l4c7_A~pT9<Bd*vE=I<+)}$`p{iuWs);x1B3veQH@vSs5)k<W9l2$@y+j_RjCFw%6#!mEK4k`o@L'
    'zRl8+&SRoM<(<u~8G~)h!KkV83(3k+k%HP$?8cY_mkXfT(-@b*4x$I$kW*pRZ@tF{nm_x!OJ`M^F&0`g@Kqf$?k-l1b#6s1e'
    'nuei^axeUxfV%ecptemW5#q5~=^0r>A~pq`p21ccE#r%mTF2Yp<{CjtxlEKCp3O=9;in{wuTOhJIgdfg%E-vfApj6aCIO6k!'
    '}|Wt%IM_Crc1|7LIM2zV81M8!sUB-C^SAVBPJG^fFZ&>VJXY~1(`hMob%o1HzShbI;}xlnwm~$$DRKnFgF!}ZtLSz#34f-1x'
    '4am+#2Q6>Z)>4N#&6J<o8b}U7S*SRlO`bAe_huJ@+G$l$QaHjJ7l*{QQH$Pz<4>$1u^?-O*OpXs|zjbFwBQp|Ax4e&U?~Tv6'
    '2Z+t?}&TxDC=_xt<!hs37W$n@r=wVAR09(jksva`Ek24fMAGl&$Vryov$4hVr1vZ@~E@${H40*NMo-KLfOHzy9usJ6adtskE'
    ';JWcezaxW$;C*c7SY@}eaq-I^$#ObMZG$J0G&#f`r4^BV6-?0ui*A~||t29b+#EtWwQ5aH6Xhzk5hz4lZr}Q(wzM1IFA}~cw'
    'ed{kieEH8uhq+r!&1P`RB_fLVkAJ-uO)e&80=gM>iFjsjZg~3SptrHGMB38-?C|$5U%#H(v=TTaAv2%F=i%<0`<qu<Ndpfmw'
    '>YO{P3Gs;zVU;#TE0Z7ov?1bJpJ(QWNTQ$!iM<=#9$dLg74LvNT5sAP_5p0v)tYF>~OkPJ~aX0=I2+pcXu5dYc{i9*GNwb^t'
    '%2qG8KzWOGFoUO^>wj<*RR<hM|RnX@DZ*h5N2Kwq35x*-=AJOGP6m2kGm1(JLaSfCT1J6*GtP-LlSwqpg9q342#e5(|IllGC'
    '}pwJ|@?)gl#hIpoB^2RASKq1pU0d3m+Y@y;=<P|a@Jm6e(y{^P(b^mUK_0tWhsZv'
))


@contextlib.contextmanager
def _pure_python():
    with mock.patch.dict(os.environ, {"M11LAB_DISABLE_SIMD": "1"}):
        yield


def _backends():
    """Yield ``(name, context manager)`` for each backend that works here."""
    yield "python", _pure_python()
    if _simd.available():
        yield "native", contextlib.nullcontext()


def _header_only_jpeg(width: int, height: int, components: int = 1) -> bytes:
    table = b"".join(bytes([i + 1, 0x11, 0]) for i in range(components))
    return (
        b"\xff\xd8\xff\xdb" + struct.pack(">HB", 67, 0) + bytes([8] + [1] * 63)
        + b"\xff\xc0" + struct.pack(">HBHHB", 8 + 3 * components, 8, height, width, components) + table
        + b"\xff\xc4" + struct.pack(">HB", 20, 0x00) + bytes([1] + [0] * 15) + b"\x00"
        + b"\xff\xc4" + struct.pack(">HB", 20, 0x10) + bytes([1] + [0] * 15) + b"\x00"
        + b"\xff\xda" + struct.pack(">HB", 8, 1) + bytes([1, 0, 0, 63, 0]) + b"\x00\xff\xd9"
    )


class JpegTests(unittest.TestCase):
    def test_real_jpeg_matches_an_independent_decoder(self) -> None:
        for name, backend in _backends():
            with self.subTest(name), backend:
                w, h, y, _uv = jpeg.decode_jpeg_to_nv12(_REAL_JPEG)
                self.assertEqual((w, h), (48, 48))
                errors = [abs(a - b) for a, b in zip(y, _REAL_LUMA)]
                # The reference went through RGB and back, which clips saturated colours.
                self.assertLess(sum(errors) / len(errors), 3.0)
                self.assertLess(max(errors), 24)

    def test_size_limit_is_applied_before_allocating(self) -> None:
        for name, backend in _backends():
            with self.subTest(name), backend:
                with self.assertRaisesRegex(ValueError, "too large"):
                    jpeg.decode_jpeg_to_nv12(_header_only_jpeg(65535, 65535))
                with self.assertRaisesRegex(ValueError, "too large"):
                    jpeg.decode_jpeg_to_nv12(_REAL_JPEG, max_pixels=48 * 48 - 1)
                self.assertEqual(jpeg.decode_jpeg_to_nv12(_REAL_JPEG, max_pixels=48 * 48)[0], 48)

    def test_cmyk_is_rejected(self) -> None:
        for name, backend in _backends():
            with self.subTest(name), backend, self.assertRaisesRegex(ValueError, "colour format"):
                jpeg.decode_jpeg_to_nv12(_header_only_jpeg(8, 8, components=4))

    def test_rgb_and_progressive_files_are_refused_with_a_reason(self) -> None:
        def with_adobe(transform: int, before: bytes = b"") -> bytes:
            data = _header_only_jpeg(8, 8, components=3)
            return data[:2] + before + b"\xff\xee\x00\x0eAdobe\x00\x64\0\0\0\0" + bytes([transform]) + data[2:]

        jfif = b"\xff\xe0\x00\x10JFIF\0\1\1\0\0\1\0\1\0\0"
        progressive = _header_only_jpeg(8, 8).replace(b"\xff\xc0", b"\xff\xc2")
        for name, backend in _backends():
            with self.subTest(name), backend:
                with self.assertRaisesRegex(ValueError, "stored as RGB"):
                    jpeg.decode_jpeg_to_nv12(with_adobe(0))
                with self.assertRaisesRegex(ValueError, "progressive"):
                    jpeg.decode_jpeg_to_nv12(progressive)
                # YCbCr files with the same marker must not be mistaken for RGB.
                for data in (with_adobe(1), with_adobe(0, jfif)):
                    try:
                        jpeg.decode_jpeg_to_nv12(data)
                    except ValueError as exc:
                        self.assertNotIn("RGB", str(exc))


class FocusParityTests(unittest.TestCase):
    @unittest.skipUnless(_simd.available(), "native library unavailable")
    def test_public_focus_metrics_do_not_depend_on_the_backend(self) -> None:
        rng = random.Random(11)
        w, h = 120, 72
        row = [rng.randrange(256) for _ in range(w + 8)]
        left = bytes((row[x] + y) & 0xFF for y in range(h) for x in range(w))
        right = bytes((row[max(0, x - 3)] + y) & 0xFF for y in range(h) for x in range(w))
        rgba = bytes(rng.randrange(256) for _ in range(w * h * 4))
        calls = (
            lambda: focus.ncc_disparity_1d(left, right, w, h, 10, 2, 100, 68, 8),
            lambda: focus.loca_fringe_metrics(rgba, w, h, 5, 5, 90, 60),
        )
        for call in calls:
            native = call()
            with _pure_python():
                python = call()
            for a, b in zip(native, python):
                self.assertTrue(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6), (native, python))


class NativeLoaderTests(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "POSIX permissions")
    def test_cache_that_others_can_write_to_is_not_used(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blocked = root / "file"
            blocked.write_bytes(b"")
            cache = root / "cache"
            cache.mkdir()
            with mock.patch.object(_simd, "_BUILD_DIR", blocked / "build"), \
                    mock.patch.object(_simd, "_user_cache_dir", return_value=cache):
                cache.chmod(0o777)
                chosen = _simd._select_build_dir()
                self.assertNotEqual(chosen, cache)
                self.assertEqual(stat.S_IMODE(chosen.stat().st_mode), 0o700)
                cache.chmod(0o700)
                self.assertEqual(_simd._select_build_dir(), cache)
                link = root / "link"
                link.symlink_to(cache)
                self.assertFalse(_simd._only_we_can_write(link, directory=True))

    @unittest.skipIf(os.name == "nt" or _simd._find_compiler() is None, "POSIX permissions and a C compiler")
    def test_library_built_with_a_group_umask_is_accepted_again(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "lib.so"
            previous = os.umask(0o002)
            try:
                self.assertIsNone(_simd._compile_library(target, avx2=False))
            finally:
                os.umask(previous)
            self.assertTrue(_simd._only_we_can_write(target, directory=False))

    @unittest.skipUnless(_simd.available(), "native library unavailable")
    def test_image_buffers_are_released_at_once(self) -> None:
        frame = bytearray(8 * 8 * 4)
        out = _simd.composite_masked_rgba_simd(frame, frame, bytearray(64), 8, 8)
        # Resizing fails while anything still holds on to the buffer.
        out.append(1)
        frame.append(1)

    def test_out_of_range_integers_are_rejected_not_wrapped(self) -> None:
        self.assertEqual(_simd._CheckedInt.from_param(-(1 << 31)).value, -(1 << 31))
        with self.assertRaises(ValueError):
            _simd._CheckedInt.from_param(1 << 32)

    @unittest.skipIf(_simd._find_compiler() is None, "no C compiler")
    def test_damaged_library_is_rebuilt(self) -> None:
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            with mock.patch.object(_simd, "_BUILD_DIR", Path(first)):
                name = _simd._open_library()[1].name
            damaged = Path(second) / name
            damaged.write_bytes(b"not a library")
            with mock.patch.object(_simd, "_BUILD_DIR", Path(second)):
                self.assertEqual(_simd._open_library()[1], damaged)
            self.assertGreater(damaged.stat().st_size, 1000)

    def test_missing_compiler_warns_and_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_simd, "_BUILD_DIR", Path(tmp)), \
                mock.patch.object(_simd, "_find_compiler", return_value=None), \
                mock.patch.multiple(_simd, _LIB=None, _LIB_LOADED=False, _LIB_PATH=None, _LIB_ARCH="python"), \
                warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertIsNone(_simd._load_library())
            self.assertIsNone(_simd._load_library())
        self.assertEqual([w.category for w in caught], [RuntimeWarning])
        self.assertIn("compiler", str(caught[0].message))


class CubeFileTests(unittest.TestCase):
    ROWS = "0 0 0\n1 1 1\n"

    def test_byte_order_mark_and_input_range(self) -> None:
        lut = CubeLut.from_text("\ufeffLUT_1D_SIZE 2\nLUT_1D_INPUT_RANGE 0.0 2.0\n" + self.ROWS)
        self.assertEqual(lut.domain_max, (2.0, 2.0, 2.0))
        self.assertAlmostEqual(lut.apply_rgb(1.0, 1.0, 1.0)[0], 0.5)

    def test_awkward_titles_round_trip(self) -> None:
        lut = CubeLut(title='a "b"\nLUT_3D_SIZE 9', size=2, is_3d=False, table=[(0, 0, 0), (1, 1, 1)])
        again = CubeLut.from_text(lut.to_text())
        self.assertEqual(again.title, "a 'b' LUT_3D_SIZE 9")
        self.assertEqual(again.size, 2)

    def test_values_that_do_not_fit_a_float_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CubeLut.from_text("LUT_1D_SIZE 2\n0 0 0\n1e39 1 1\n")

    def test_extreme_input_ranges_match_python(self) -> None:
        table = [(r / 1.0, g / 1.0, b / 1.0) for b in range(2) for g in range(2) for r in range(2)]
        rgba = bytes([255, 20, 30, 255, 0, 128, 250, 255]) * 9
        for low, high in ((-1e39, 1.0), (0.0, 1e39), (0.5, 0.50000001)):
            cube = CubeLut(title="x", size=2, is_3d=True, table=table,
                           domain_min=(low,) * 3, domain_max=(high,) * 3)
            native = cube.apply_rgba(rgba)
            with _pure_python():
                python = cube.apply_rgba(rgba)
            self.assertLessEqual(max(abs(a - b) for a, b in zip(native, python)), 1, (low, high))

    def test_files_saved_by_other_programs_load(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cube = Path(td) / "look.cube"
            cube.write_bytes("# © Zoë\nLUT_1D_SIZE 2\n".encode("latin-1") + self.ROWS.encode())
            self.assertEqual(CubeLut.load(cube).size, 2)
            recipe = Path(td) / "look.json"
            recipe.write_bytes(b'\xef\xbb\xbf{"name": "Mark"}')
            self.assertEqual(FilmRecipe.load(recipe).name, "Mark")


class DngFileTests(unittest.TestCase):
    def test_small_files_are_padded_for_macos(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "small.dng"
            dng.save_rgba_as_dng(path, bytes(16 * 16 * 4), 16, 16)
            self.assertEqual(path.stat().st_size, 100 * 1024)


if __name__ == "__main__":
    unittest.main()
