"""Physical constants and unit conventions.

Conventions (identical to fp32hess.vib, cross-checked at runtime by tests):
  Hessian  H    : Hartree / bohr^2
  gradient g    : Hartree / bohr
  coordinates X : bohr  (geometries stored in Angstrom, converted on load)
  masses       : amu
  wavenumbers  : cm^-1, signed (negative eigenvalue -> negative wavenumber)

Mass weighting uses electron masses, so sqrt(lambda) of the mass-weighted
Hessian is an energy in Hartree and HARTREE2CM converts it to cm^-1.  The
equivalent factor for lambda in Hartree/(bohr^2 amu) is CM1_PER_SQRT_LAMBDA.
"""

AMU2ME = 1822.888486209          # electron masses per amu
HARTREE2CM = 219474.6313705      # cm^-1 per Hartree
BOHR2ANG = 0.529177210903
ANG2BOHR = 1.0 / BOHR2ANG

HARTREE2KJ = 2625.499638        # kJ/mol per Hartree
CM1_2_KJ = HARTREE2KJ / HARTREE2CM

# nu [cm^-1] = CM1_PER_SQRT_LAMBDA * sqrt(lambda [Hartree/(bohr^2 amu)])
CM1_PER_SQRT_LAMBDA = HARTREE2CM / AMU2ME ** 0.5   # ~ 5140.50
