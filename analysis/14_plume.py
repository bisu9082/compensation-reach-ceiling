"""W4: exposure structure from plume geometry.

What this does NOT do: it does not take a released quantity and an agent potency and return a
casualty count. It does not need to. The quantity the indicator depends on is the ratio

    rho = (persons with documented medical contact who fail the qualifying condition)
          / (persons who pass it)

and for a Gaussian plume that ratio is a property of the geometry: the area between two
concentration isopleths relative to the area inside the inner one. Released mass, wind speed and
the agent's potency enter only through the position of the inner isopleth, which is set here
directly as a geometric scale x_s, the downwind extent of the qualifying contour.

Dispersion coefficients: Briggs (1973), open country and urban, as tabulated by the US NRC.
  open country  A  sy=0.22x(1+1e-4 x)^-1/2   sz=0.20x
                B  sy=0.16x(1+1e-4 x)^-1/2   sz=0.12x
                C  sy=0.11x(1+1e-4 x)^-1/2   sz=0.08x(1+2e-4 x)^-1/2
                D  sy=0.08x(1+1e-4 x)^-1/2   sz=0.06x(1+1.5e-3 x)^-1/2
                E  sy=0.06x(1+1e-4 x)^-1/2   sz=0.03x(1+3e-4 x)^-1
                F  sy=0.04x(1+1e-4 x)^-1/2   sz=0.016x(1+3e-4 x)^-1
  urban        AB  sy=0.32x(1+4e-4 x)^-1/2   sz=0.24x(1+1e-3 x)^+1/2
                C  sy=0.22x(1+4e-4 x)^-1/2   sz=0.20x
                D  sy=0.16x(1+4e-4 x)^-1/2   sz=0.14x(1+3e-4 x)^-1/2
               EF  sy=0.11x(1+4e-4 x)^-1/2   sz=0.08x(1+1.5e-3 x)^-1/2

Ground-level release and receptor with full reflection:
    C(x,y) = Q / (pi u sy sz) * exp(-y^2 / (2 sy^2))
Centreline C_cl(x) = Q / (pi u sy sz), monotone decreasing. The isopleth at level C encloses
    A(C) = 2 * integral over {x : C_cl(x) > C} of sy(x) * sqrt(2 ln(C_cl(x)/C)) dx
Under uniform population density, rho = A(C_m)/A(C_s) - 1 with R = C_s/C_m the threshold ratio.
"""
import os as _os
_D = _os.path.dirname(_os.path.abspath(__file__))
_R = _os.path.dirname(_D)
import numpy as np

SIG = {
 ('open','A'): (lambda x: 0.22*x*(1+1e-4*x)**-0.5,  lambda x: 0.20*x),
 ('open','B'): (lambda x: 0.16*x*(1+1e-4*x)**-0.5,  lambda x: 0.12*x),
 ('open','C'): (lambda x: 0.11*x*(1+1e-4*x)**-0.5,  lambda x: 0.08*x*(1+2e-4*x)**-0.5),
 ('open','D'): (lambda x: 0.08*x*(1+1e-4*x)**-0.5,  lambda x: 0.06*x*(1+1.5e-3*x)**-0.5),
 ('open','E'): (lambda x: 0.06*x*(1+1e-4*x)**-0.5,  lambda x: 0.03*x*(1+3e-4*x)**-1.0),
 ('open','F'): (lambda x: 0.04*x*(1+1e-4*x)**-0.5,  lambda x: 0.016*x*(1+3e-4*x)**-1.0),
 ('urban','AB'):(lambda x: 0.32*x*(1+4e-4*x)**-0.5, lambda x: 0.24*x*(1+1e-3*x)**+0.5),
 ('urban','C'): (lambda x: 0.22*x*(1+4e-4*x)**-0.5, lambda x: 0.20*x),
 ('urban','D'): (lambda x: 0.16*x*(1+4e-4*x)**-0.5, lambda x: 0.14*x*(1+3e-4*x)**-0.5),
 ('urban','EF'):(lambda x: 0.11*x*(1+4e-4*x)**-0.5, lambda x: 0.08*x*(1+1.5e-3*x)**-0.5),
}
XG = np.logspace(np.log10(0.5), np.log10(3e5), 6000)   # m

def area(key, Cn):
    """Area enclosed by the isopleth at normalised level Cn, where the centreline profile is
    taken as g(x) = 1/(sy sz). Absolute scale cancels when areas are divided."""
    sy, sz = SIG[key]; Sy = sy(XG); Sz = sz(XG)
    g = 1.0/(Sy*Sz)
    m = g > Cn
    if m.sum() < 2: return 0.0
    x = XG[m]; val = 2*Sy[m]*np.sqrt(2*np.maximum(np.log(g[m]/Cn), 0.0))
    return float(np.trapezoid(val, x))

def rho(key, R, x_s):
    """Exposure ratio for threshold ratio R = C_severe/C_mild with the severe contour reaching
    x_s metres downwind."""
    sy, sz = SIG[key]
    Cs = 1.0/(sy(x_s)*sz(x_s))          # normalised severe level, by definition of x_s
    As = area(key, Cs); Am = area(key, Cs/R)
    if As <= 0: return np.nan
    return Am/As - 1.0

if __name__ == '__main__':
    print('rho = (medical contact, not qualifying) / (qualifying), from plume geometry alone\n')
    for x_s in (50., 200., 1000.):
        print(f'--- severe contour reaches x_s = {x_s:.0f} m ---')
        print(f"{'R = C_sev/C_mild':>17s} " + ' '.join(f'{k[1]+"/"+k[0][:3]:>10s}'
              for k in [('open','A'),('open','D'),('open','F'),('urban','AB'),('urban','D'),('urban','EF')]))
        for R in (3., 10., 30., 100., 300., 1000.):
            row = [rho(k, R, x_s) for k in [('open','A'),('open','D'),('open','F'),
                                            ('urban','AB'),('urban','D'),('urban','EF')]]
            print(f'{R:17.0f} ' + ' '.join(f'{v:10.1f}' for v in row))
        print()
