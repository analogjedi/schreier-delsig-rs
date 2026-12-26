# Richard Schreier’s Delta Sigma Toolbox

At a MEAD seminar on sigma-delta ADCs in 2006, Richard Schreier signed Jamie Haas’s copy of the first edition of *Understanding Delta-Sigma Data Converters*. That signed Green Book is the personal connection behind this project’s dedication to Richard.

**Richard Schreier created the [Delta Sigma Toolbox for MATLAB](https://www.mathworks.com/matlabcentral/fileexchange/19-delta-sigma-toolbox), commonly known as `delsig`.** His toolbox established the design workflow this project follows. An engineer can synthesize a noise transfer function, realize it as a loop filter, scale the states, and simulate the converter with a consistent set of functions and data structures.

That continuity matters. In the Rust API, names such as `synthesizeNTF`, `realizeNTF`, `stuffABCD`, `scaleABCD` and `simulateDSM` deliberately point back to Schreier’s work. Please credit the original toolbox when presenting designs or results that use this port.

## Software and books

- **Original software.** Richard Schreier, [*Delta Sigma Toolbox*](https://www.mathworks.com/matlabcentral/fileexchange/19-delta-sigma-toolbox), MATLAB Central File Exchange, submission 19. The published [copyright notice, redistribution conditions and disclaimer](Schreier-Toolbox-LICENSE.txt) come from the [MathWorks distribution](https://addons.mathworks.com/downloads/e5/e5416af0-4a80-11e4-9553-005056977bd0/2020.1.0/license.txt).
- **The Green Book.** Richard Schreier and Gabor C. Temes, [*Understanding Delta-Sigma Data Converters*](https://www.mathworks.com/academia/books/understanding-delta-sigma-data-converters-schreier.html), first edition, Wiley-IEEE Press, 2005. ISBN 978-0-471-46585-0.
- **The Blue Book.** Shanthi Pavan, Richard Schreier and Gabor C. Temes, [*Understanding Delta-Sigma Data Converters*](https://www.wiley.com/en-us/shop/general-introductory-electrical-electronics-engineering/understanding-delta-sigma-data-converters-2nd-edition-p-9781119258278), second edition, Wiley-IEEE Press, 2017. ISBN 978-1-119-25827-8. The second edition expands coverage of continuous-time converters, circuits, incremental ADCs and digital filters.
- **The toolbox chapter.** Richard Schreier, Shanthi Pavan and Gabor C. Temes, [“The Delta-Sigma Toolbox”](https://doi.org/10.1002/9781119258308.app2), Appendix B of the second edition, pp. 499–537. Wiley lists all three authors for this appendix. MathWorks lists Richard Schreier as the software author.

## What the Rust port covers

The [MathWorks release notes](https://www.mathworks.com/matlabcentral/fileexchange/19-delta-sigma-toolbox) record the addition of continuous-time realization and quadrature support in 2009. They credit Jeffrey Gealow for extending the supported DAC timing in 2011. The 2016 releases updated examples. On February 23, 2020, release 2020.0.0 added polynomial-based filter functions and updated `ratapprox`. Release 2020.1.0 corrected the requirements on the listing.

This independent port targets selected behaviors of the original MATLAB package. The v7.4/v7.5 labels in the source identify the port’s historical reference target. They do not establish compatibility with every MATLAB release. For example, this port’s `designPBF` designs a halfband FIR prototype. It does not implement the polynomial-based filter family in the 2020 release. See the [coverage table](README.md#coverage) for the distinctions.

The Rust kernels, JSON interface, pipelines and EDA workflows are maintained independently by analogjedi. The authors of the original toolbox and books have no implied role in maintaining, reviewing or endorsing the port. The [Mozilla Public License 2.0](LICENSE) covers the Rust project’s own work. The original toolbox retains its own notice and terms.
