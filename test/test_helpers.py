import os
import numpy
import pandas
import sys
import unittest
from grg_pheno_sim.phenotype import convert_to_phen

THIS_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.append(THIS_DIR)


class TestHelpers(unittest.TestCase):
    def test_convert_to_phen(self):
        filename = "test.convert.phen"
        test_df = pandas.DataFrame(
            {
                "individual_id": [1, 2, 3, 4, 5],
                "phenotype": numpy.random.standard_normal(5),
            }
        )
        convert_to_phen(test_df, filename, include_header=True)
        data = pandas.read_csv(filename, sep="\t")
        numpy.testing.assert_almost_equal(
            test_df["individual_id"].to_numpy(), data["person_id"].to_numpy()
        )
