#!/usr/bin/env python3
"""
Quick installation check script.

Verifies that Active Torchference is properly installed and ready to use.
"""

from importlib.metadata import version
import shlex
import subprocess
import sys


def check_python_version():
    """Check Python version compatibility."""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")

    if version < (3, 11):
        print("❌ Python 3.11 or higher is required")
        return False

    print("✓ Python version compatible")
    return True


def check_package_import():
    """Check distribution metadata and package import."""
    try:
        installed_version = version("active-torchference")
        import active_torchference
    except (ImportError, OSError) as e:
        print(f"❌ Cannot verify the package installation: {e}")
        return False

    print(f"✓ active-torchference {installed_version}: {active_torchference.__file__}")
    return True


def check_core_modules():
    """Check if core modules can be imported."""
    modules = [
        "active_torchference._artifacts",
        "active_torchference._verification",
        "active_torchference.agent",
        "active_torchference.beliefs",
        "active_torchference.cli",
        "active_torchference.config",
        "active_torchference.environment",
        "active_torchference.free_energy",
        "active_torchference.policy",
        "active_torchference.utils",
        "active_torchference.output_manager",
        "active_torchference.orchestrators.animator",
        "active_torchference.orchestrators.logger",
        "active_torchference.orchestrators.runner",
        "active_torchference.orchestrators.visualizer",
    ]

    all_ok = True
    for module in modules:
        try:
            __import__(module)
            print(f"✓ {module}")
        except (ImportError, OSError) as e:
            print(f"❌ {module}: {e}")
            all_ok = False

    return all_ok


def check_dependencies():
    """Check if runtime dependencies are installed."""
    dependencies = [
        ("torch", "PyTorch"),
        ("numpy", "NumPy"),
        ("matplotlib", "Matplotlib"),
        ("tqdm", "tqdm"),
        ("PIL", "Pillow"),
    ]

    all_ok = True
    for module, name in dependencies:
        try:
            mod = __import__(module)
            version = getattr(mod, "__version__", "unknown")
            print(f"✓ {name}: {version}")
        except (ImportError, OSError) as e:
            print(f"❌ {name}: {e}")
            all_ok = False

    return all_ok


def check_python_path():
    """Display Python interpreter information."""
    print(f"Python executable: {sys.executable}")
    print(f"Python version: {sys.version}")

    # Check if pyenv is being used
    if "pyenv" in sys.executable:
        print("⚠️  Using pyenv-managed Python")
        print("   Make sure to install the package in this Python environment")
    elif "homebrew" in sys.executable or "/opt/homebrew" in sys.executable:
        print("ℹ️  Using Homebrew Python")

    return True


def main():
    """Run all checks."""
    print("=" * 70)
    print("Active Torchference Installation Check")
    print("=" * 70)
    print()

    print("0. Python Environment Info")
    print("-" * 70)
    check_python_path()
    print()

    checks = []

    print("1. Checking Python Version")
    print("-" * 70)
    if not check_python_version():
        return 1
    print()

    print("2. Checking Package Installation")
    print("-" * 70)
    checks.append(check_package_import())
    print()

    if checks[-1]:  # Only check modules if the package is importable
        print("3. Checking Core Modules")
        print("-" * 70)
        checks.append(check_core_modules())
        print()

    print("4. Checking Runtime Dependencies")
    print("-" * 70)
    checks.append(check_dependencies())
    print()

    print("=" * 70)
    print("Summary")
    print("=" * 70)

    python = shlex.quote(sys.executable)
    if all(checks):
        print("✅ All checks passed!")
        print("\nYou're ready to use Active Torchference.")
        print(f"  - View CLI options: {python} -m active_torchference --help")
        print("\nFrom a source checkout:")
        print(
            f'  - Run tests: uv pip install --python {python} -e ".[test]"'
            f" && {python} -m pytest -q"
        )
        print(f"  - Run examples: {python} run_all_examples.py")
        print("  - Read docs: docs/QUICKSTART.md")
        return 0
    else:
        print("❌ Some checks failed.")
        print("\nFrom the checkout root, install into this interpreter:")
        print(f"  uv pip install --python {python} -e .")
        print("\nFor more help, see docs/QUICKSTART.md")
        return 1


if __name__ == "__main__":
    if sys.version_info >= (3, 11) and not (sys.flags.ignore_environment and sys.flags.safe_path):
        # Exclude the checkout and PYTHONPATH without disabling user-site installs.
        flags = ["-E", "-P"]
        if sys.flags.no_user_site:
            flags.append("-s")
        sys.exit(subprocess.call([sys.executable, *flags, __file__, *sys.argv[1:]]))
    sys.exit(main())
