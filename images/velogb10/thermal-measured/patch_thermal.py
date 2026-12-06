"""Remove thermal lookahead from Velo c7f7f5d5, retaining median filtering and limits."""

import hashlib
import re
import sys
from pathlib import Path

UPSTREAM_SHA256 = "8979a6f14c4e893faf0c3186888883d331837191af803fe27db06f46f22f3870"

REGRESSION = """
    #[test]
    fn guard_uses_measured_temperature_without_forecast() {
        let saved = HOT_DC.swap(812, Relaxed);
        let (temperature, _, _) = temps();
        HOT_DC.store(saved, Relaxed);
        assert_eq!(temperature, 812, "guard must use the filtered sensor reading");
    }
"""


def patch(source: str) -> str:
    if hashlib.sha256(source.encode()).hexdigest() != UPSTREAM_SHA256:
        raise ValueError("thermal.rs differs from the reviewed upstream commit")
    source = source.replace(
        "//! zones run 8-15 C above what `nvidia-smi` reports for the GPU) every 250 ms. [`pace`] is called once per unit",
        "//! zones run 8-15 C above what `nvidia-smi` reports for the GPU) every 250 ms, median-filtered over three readings. [`pace`] is called once per unit",
    )
    source = re.sub(r"^static EFF_DC:.*\n", "", source, flags=re.MULTILINE)
    source = re.sub(
        r"^/// The governor acts on the temperature expected.*?^const MAX_LEAD_DC:[^\n]*\n",
        "",
        source,
        flags=re.MULTILINE | re.DOTALL,
    )
    source = re.sub(
        r"^/// The rise expected over LOOKAHEAD_S.*?^}\n\n",
        "",
        source,
        flags=re.MULTILINE | re.DOTALL,
    )
    source = source.replace("    EFF_DC.store(t0, Relaxed);\n", "")
    source = source.replace(
        "        let mut hist = [t0; 9]; // filtered readings of the last 2 s (250 ms apart)\n",
        "",
    )
    source = source.replace("                hist[i % 9] = med;\n", "")
    source = source.replace(
        "                let old = hist[i % 9]; // the reading 2 s ago (the slot written next)\n",
        "",
    )
    source = source.replace(
        "                EFF_DC.store(med + lead_dc(old, med), Relaxed);\n", ""
    )
    source = source.replace("EFF_DC.load(Relaxed)", "HOT_DC.load(Relaxed)")
    source = source.replace(
        "// release 2 C under the limit (the measured value, not the projection: a cooling box projects no rise)",
        "// release 2 C under the limit using the filtered sensor reading",
    )
    source = re.sub(
        r"    #\[test\]\n    fn lead_projects_a_rise_only_and_is_capped\(\) \{.*?\n    }\n",
        REGRESSION,
        source,
        flags=re.DOTALL,
    )
    assert "lead_dc" not in source and "EFF_DC" not in source
    assert "let med = s[1];" in source
    assert "SOFT_DC: AtomicU32 = AtomicU32::new(850)" in source
    assert "HARD_DC: AtomicU32 = AtomicU32::new(900)" in source
    assert "fn guard_uses_measured_temperature_without_forecast()" in source
    return source


if __name__ == "__main__":
    target = Path(sys.argv[1])
    target.write_text(patch(target.read_text()))
