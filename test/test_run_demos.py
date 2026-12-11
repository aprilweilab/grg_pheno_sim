import glob
import os
import pytest
import subprocess
import sys
import unittest

THIS_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(THIS_DIR)
from testing_utils import which

DEMO_DIR = os.path.join(THIS_DIR, "..", "demos")

jupyter = which("jupyter", required=False)
ipython = which("ipython", required=False)

all_demos = list(glob.glob(os.path.join(DEMO_DIR, "*", "*.ipynb")))
print(f"Found {len(all_demos)} demo notebooks")
# Update this when demos are added/removed
assert len(all_demos) == 12


# This just makes sure that the demo notebooks complete successfully, it does not test that they
# produce the correct answers. For that, see the other test_*.py files.
@pytest.mark.skipif(
    jupyter is None or ipython is None, reason="Test requires jupyter and ipython"
)
@pytest.mark.parametrize("demo_notebook", all_demos)
class TestRunDemos:
    def test_all_notebooks(self, demo_notebook):
        assert demo_notebook.endswith(".ipynb")
        rundir = os.path.dirname(demo_notebook)
        base_notebook = os.path.basename(demo_notebook)
        output = base_notebook[:-6] + ".py"
        curdir = os.getcwd()
        assert not os.path.isfile(
            output
        ), f"{output} already exists; cleanup results from previous test first"
        try:
            os.chdir(rundir)
            subprocess.check_call(
                [jupyter, "nbconvert", "--to", "python", base_notebook]
            )
            assert os.path.isfile(output)
            subprocess.check_call([ipython, output])
        finally:
            if os.path.isfile(output):
                os.remove(output)
            os.chdir(curdir)
