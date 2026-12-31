#!/usr/bin/env python3
"""Turn the vk-rttex SPIR-V binaries into vk-rttex-spv.h."""
import pathlib

here = pathlib.Path(__file__).parent
out = []
for name, src in [
    ("vert", "vk-rttex.vert"),
    ("frag_fill", "vk-rttex-fill"),
    ("frag_sample", "vk-rttex-sample"),
    ("frag_gather", "vk-rttex-gather"),
    ("frag_shadow", "vk-rttex-shadow"),
    ("frag_filldepth", "vk-rttex-filldepth"),
    ("frag_lod", "vk-rttex-lod"),
]:
    data = (here / f"{src}.spv").read_bytes()
    out.append(f"static const unsigned char vk_rttex_{name}_spv[] = {{")
    for i in range(0, len(data), 12):
        out.append("\t" + ",".join(f"0x{b:02x}" for b in data[i:i + 12]) + ",")
    out.append("};")
    out.append(
        f"static const unsigned int vk_rttex_{name}_spv_len = {len(data)};\n"
    )
(here / "vk-rttex-spv.h").write_text("\n".join(out))
