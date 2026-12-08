"""Fresh release artifact content tests."""

import json
import shlex
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class BuiltReleaseArtifacts:
    """Fresh wheel and sdist paths built for release artifact inspection."""

    wheel_path: Path
    sdist_path: Path


@pytest.fixture(scope="module")
def built_release_artifacts(
    tmp_path_factory: pytest.TempPathFactory,
) -> BuiltReleaseArtifacts:
    """Build fresh release artifacts in an isolated dist directory."""

    dist_dir = tmp_path_factory.mktemp("release-artifacts")
    subprocess.run(
        (
            sys.executable,
            "-m",
            "hatchling",
            "build",
            "-d",
            str(dist_dir),
        ),
        cwd=REPOSITORY_ROOT,
        check=True,
    )

    wheels = tuple(dist_dir.glob("protrepair-*.whl"))
    sdists = tuple(dist_dir.glob("protrepair-*.tar.gz"))
    assert len(wheels) == 1
    assert len(sdists) == 1
    return BuiltReleaseArtifacts(wheel_path=wheels[0], sdist_path=sdists[0])


def test_built_wheel_contains_runtime_assets_and_notices(
    built_release_artifacts: BuiltReleaseArtifacts,
) -> None:
    """Built wheels should carry runtime data, FASPR assets, and notices."""

    with ZipFile(built_release_artifacts.wheel_path) as archive:
        names = frozenset(archive.namelist())
        notices_bytes = _zip_member_bytes(
            archive,
            ".dist-info/licenses/THIRD_PARTY_NOTICES.md",
        )
        rdkit_license_bytes = _zip_member_bytes(
            archive,
            ".dist-info/licenses/vendor/rdkit/LICENSE",
        )
        radii_source_bytes = _zip_member_bytes(
            archive,
            "protrepair/chemistry/radii.py",
        )

    assert {
        "protrepair/py.typed",
        "protrepair/chemistry/radii.py",
        "protrepair/chemistry/resources/nonstandard_components.json.gz",
        "protrepair/chemistry/resources/retained_non_polymer_components.json.gz",
        "protrepair/chemistry/resources/coordination_microstates.json",
        "protrepair/packing/faspr/bin/FASPR",
        "protrepair/packing/faspr/bin/dun2010bbdep.bin",
    } <= names
    assert _has_suffix(names, ".dist-info/licenses/LICENSE")
    assert _has_suffix(names, ".dist-info/licenses/THIRD_PARTY_NOTICES.md")
    assert _has_suffix(names, ".dist-info/licenses/vendor/rdkit/LICENSE")
    assert _has_suffix(names, ".dist-info/licenses/vendor/faspr/LICENSE")
    assert _has_suffix(
        names,
        ".dist-info/licenses/vendor/faspr/DUNBRACK_ROTAMER_LIBRARY_NOTICE.md",
    )
    assert _has_suffix(names, ".dist-info/licenses/vendor/faspr/PROVENANCE.md")
    assert _has_suffix(names, ".dist-info/licenses/vendor/faspr/README.upstream.md")

    assert notices_bytes == (REPOSITORY_ROOT / "THIRD_PARTY_NOTICES.md").read_bytes()
    assert (
        rdkit_license_bytes
        == (REPOSITORY_ROOT / "vendor" / "rdkit" / "LICENSE").read_bytes()
    )
    assert (
        radii_source_bytes
        == (
            REPOSITORY_ROOT / "src" / "protrepair" / "chemistry" / "radii.py"
        ).read_bytes()
    )


def test_release_artifacts_include_the_complete_backbone_references(
    built_release_artifacts: BuiltReleaseArtifacts,
) -> None:
    with (
        ZipFile(built_release_artifacts.wheel_path) as wheel,
        tarfile.open(built_release_artifacts.sdist_path) as sdist,
    ):
        for contour in (
            "general-noGPIVpreP",
            "gly-sym",
            "ileval-nopreP",
            "prepro-noGP",
        ):
            path = f"protrepair/analysis/resources/rama8000-{contour}.data.gz"
            expected = (REPOSITORY_ROOT / "src" / path).read_bytes()
            assert wheel.read(path) == expected
            assert _tar_member_bytes(sdist, f"/src/{path}") == expected


def test_release_artifacts_include_monomer_library_provenance(
    built_release_artifacts: BuiltReleaseArtifacts,
) -> None:
    with (
        ZipFile(built_release_artifacts.wheel_path) as wheel,
        tarfile.open(built_release_artifacts.sdist_path) as sdist,
    ):
        metadata = BytesParser().parsebytes(
            _zip_member_bytes(wheel, ".dist-info/METADATA")
        )
        pkg_info = BytesParser().parsebytes(_tar_member_bytes(sdist, "/PKG-INFO"))
        assert pkg_info["License"] == metadata["License"]
        assert {"ProtRepair code: MIT", "CCP4 restraint data: GNU LGPL v3"} <= set(
            metadata["License"].split("; ")
        )

        path = "protrepair/chemistry/standard/restraint_targets.py"
        source = (REPOSITORY_ROOT / "src" / path).read_bytes()
        assert wheel.read(path) == _tar_member_bytes(sdist, f"/src/{path}") == source

        for name in ("COPYING", "GPL-3.0.txt", "sources.sha256"):
            path = f"vendor/ccp4/{name}"
            assert path in metadata.get_all("License-File", [])
            expected = (REPOSITORY_ROOT / path).read_bytes()
            assert _zip_member_bytes(wheel, f".dist-info/licenses/{path}") == expected
            assert _tar_member_bytes(sdist, f"/{path}") == expected


def test_built_wheel_requires_native_chemistry_without_extras(
    built_release_artifacts: BuiltReleaseArtifacts,
) -> None:
    """Installers must request Gemmi and RDKit for the default distribution."""

    with ZipFile(built_release_artifacts.wheel_path) as archive:
        metadata = BytesParser().parsebytes(
            _zip_member_bytes(archive, ".dist-info/METADATA")
        )

    requirements = tuple(
        Requirement(value) for value in metadata.get_all("Requires-Dist", [])
    )
    default_dependencies = {
        requirement.name.lower()
        for requirement in requirements
        if requirement.marker is None or requirement.marker.evaluate({"extra": ""})
    }
    assert {"gemmi", "rdkit"} <= default_dependencies

    python_versions = SpecifierSet(metadata["Requires-Python"])
    assert all(version in python_versions for version in ("3.10", "3.11", "3.12"))
    assert "3.9" not in python_versions
    assert "3.13" not in python_versions


@pytest.mark.parametrize("enable_fast_math", (False, True))
def test_cmake_generates_fast_math_flags_only_on_request(
    tmp_path: Path, enable_fast_math: bool
) -> None:
    """Check generated compiler commands rather than the CMake source spelling."""

    build_dir = tmp_path / "build"
    command = [
        "cmake",
        "-S",
        str(REPOSITORY_ROOT),
        "-B",
        str(build_dir),
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
    ]
    if enable_fast_math:
        command.append("-DPROTREPAIR_FASPR_ENABLE_FAST_MATH=ON")
    subprocess.run(command, check=True, capture_output=True, text=True)

    commands = json.loads((build_dir / "compile_commands.json").read_text())
    assert commands
    for entry in commands:
        arguments = shlex.split(entry["command"])
        assert ("-ffast-math" in arguments) is enable_fast_math


def test_built_sdist_contains_release_sources_and_vendor_snapshot(
    built_release_artifacts: BuiltReleaseArtifacts,
) -> None:
    """Built sdists should carry release gates and complete vendored sources."""

    with tarfile.open(built_release_artifacts.sdist_path) as archive:
        names = frozenset(archive.getnames())
        notices_bytes = _tar_member_bytes(archive, "/THIRD_PARTY_NOTICES.md")
        rdkit_license_bytes = _tar_member_bytes(
            archive,
            "/vendor/rdkit/LICENSE",
        )
        radius_policy_bytes = _tar_member_bytes(
            archive,
            "/docs/radius-policy.md",
        )
        radii_source_bytes = _tar_member_bytes(
            archive,
            "/src/protrepair/chemistry/radii.py",
        )

    assert _has_suffix(names, "/src/protrepair/py.typed")
    assert _has_suffix(names, "/src/protrepair/chemistry/radii.py")
    assert _has_suffix(
        names,
        "/src/protrepair/chemistry/resources/nonstandard_components.json.gz",
    )
    assert _has_suffix(
        names,
        "/src/protrepair/chemistry/resources/retained_non_polymer_components.json.gz",
    )
    assert _has_suffix(
        names,
        "/src/protrepair/chemistry/resources/coordination_microstates.json",
    )
    assert _has_suffix(names, "/constraints/release.txt")
    assert _has_suffix(names, "/docs/release-checklist.md")
    assert _has_suffix(names, "/docs/radius-policy.md")
    assert _has_suffix(names, "/scripts/run_installed_artifact_smoke.py")
    assert _has_suffix(names, "/THIRD_PARTY_NOTICES.md")
    assert _has_suffix(names, "/vendor/rdkit/LICENSE")

    vendor_root = REPOSITORY_ROOT / "vendor/faspr"
    for vendor_path in sorted(vendor_root.rglob("*")):
        if vendor_path.is_file():
            relative_vendor_path = vendor_path.relative_to(vendor_root).as_posix()
            assert _has_suffix(
                names,
                f"/vendor/faspr/{relative_vendor_path}",
            )

    assert not any("/.tmp/" in name for name in names)
    assert not any("/dist/" in name for name in names)
    smoke_script = "/scripts/run_installed_artifact_smoke.py"
    assert not any(
        "/scripts/" in name and not name.endswith(smoke_script) for name in names
    )
    assert notices_bytes == (REPOSITORY_ROOT / "THIRD_PARTY_NOTICES.md").read_bytes()
    assert (
        rdkit_license_bytes
        == (REPOSITORY_ROOT / "vendor" / "rdkit" / "LICENSE").read_bytes()
    )
    assert (
        radius_policy_bytes
        == (REPOSITORY_ROOT / "docs" / "radius-policy.md").read_bytes()
    )
    assert (
        radii_source_bytes
        == (
            REPOSITORY_ROOT / "src" / "protrepair" / "chemistry" / "radii.py"
        ).read_bytes()
    )


def _tar_member_bytes(archive: tarfile.TarFile, suffix: str) -> bytes:
    """Return one uniquely identified sdist member payload by path suffix."""

    matching_members = tuple(
        member for member in archive.getmembers() if member.name.endswith(suffix)
    )
    assert len(matching_members) == 1
    extracted = archive.extractfile(matching_members[0])
    assert extracted is not None
    return extracted.read()


def _zip_member_bytes(archive: ZipFile, suffix: str) -> bytes:
    """Return one uniquely identified wheel member payload by path suffix."""

    matching_members = tuple(
        member for member in archive.infolist() if member.filename.endswith(suffix)
    )
    assert len(matching_members) == 1
    return archive.read(matching_members[0])


def _has_suffix(names: frozenset[str], suffix: str) -> bool:
    """Return whether any archive member has the expected suffix."""

    return any(name.endswith(suffix) for name in names)
