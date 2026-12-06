"""Compile the actual thermal module with CPU-only stubs; no CUDA or model imports."""

import argparse
import subprocess
import tempfile
from pathlib import Path

from patch_thermal import REGRESSION

STUBS = """extern crate self as anyhow;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub mod opts {
    pub type OptId = &'static str;
    pub fn var(_: OptId) -> std::result::Result<String, std::env::VarError> {
        Err(std::env::VarError::NotPresent)
    }
}
#[macro_export] macro_rules! opt { ($key:literal) => { $key }; }
#[macro_export] macro_rules! reprintln { ($($arg:tt)*) => { eprintln!($($arg)*) }; }
#[macro_export] macro_rules! dreprintln { ($($arg:tt)*) => { eprintln!($($arg)*) }; }
"""

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("--expect-original-failure", action="store_true")
args = parser.parse_args()
source = args.source.read_text()
if args.expect_original_failure:
    source = source.rsplit("}", 1)[0] + REGRESSION + "}\n"
source = "\n".join(line for line in source.splitlines() if not line.startswith("//!"))
with tempfile.TemporaryDirectory(prefix="velo-thermal-cpu-") as directory:
    directory = Path(directory)
    test = directory / "thermal_check.rs"
    test.write_text(STUBS + "\nmod thermal {\n" + source + "\n}\n")
    executable = directory / "thermal_check"
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "--test",
            "-A",
            "dead_code",
            str(test),
            "-o",
            str(executable),
        ],
        check=True,
    )
    command = [str(executable)]
    if args.expect_original_failure:
        command.append("guard_uses_measured_temperature_without_forecast")
    result = subprocess.run(command, check=False)
    if args.expect_original_failure:
        assert result.returncode == 101, (
            "regression did not fail against the original governor"
        )
    else:
        result.check_returncode()
