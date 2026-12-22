"""Small helpers shared by the notebooks: a chi-square test and LaTeX formatting.

Every number quoted in the written reports is collected in a dictionary and written to a
.tex file of \\newcommand macros, so the text of the report always matches the code output.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def chi_square_test(data, col, target="loan_status"):
    """Chi-square test of independence between `col` and the target, plus Cramer's V
    (strength of the association: 0 = none, 1 = perfect)."""
    table = pd.crosstab(data[col], data[target])
    chi2, p, dof, expected = chi2_contingency(table)
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    cramers_v = np.sqrt(chi2 / (n * k))
    return pd.Series({"chi2": chi2, "dof": dof, "p_value": p,
                      "cramers_v": cramers_v, "min_expected": expected.min()})


def tex_int(x):
    """Integer with LaTeX thousands separator, e.g. 25467 -> 25{,}467"""
    return f"{int(round(x)):,}".replace(",", "{,}")


def tex_pct(x, decimals=1):
    """Proportion as a LaTeX percentage, e.g. 0.2182 -> 21.8\\%"""
    return f"{x * 100:.{decimals}f}\\%"


def tex_p(p):
    """p-value formatted for LaTeX"""
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def tex_escape(text):
    """Escape underscores so variable names compile in LaTeX"""
    return str(text).replace("_", "\\_")


def write_report_numbers(numbers, path):
    """Write a {name: value} dict as LaTeX \\newcommand macros."""
    with open(path, "w", encoding="utf-8") as f:
        for name, value in numbers.items():
            f.write(f"\\newcommand{{\\{name}}}{{{value}}}\n")
    print(f"{len(numbers)} numbers written to {path.name if hasattr(path, 'name') else path}")
