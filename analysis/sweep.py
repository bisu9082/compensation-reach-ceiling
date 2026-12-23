
import os as _os
_D = _os.path.dirname(_os.path.abspath(__file__))
_R = _os.path.dirname(_D)
import numpy as np, importlib.util as iu, json
spec = iu.spec_from_file_location('m',_os.path.join(_D,'11_uk_ceiling.py')); m = iu.module_from_spec(spec); spec.loader.exec_module(m)
print(f"{'theta13':>8s} {'lam':>5s} | " + " ".join(f"{k[:9]:>9s}" for k in ['tokyo','anthrax','goiania','polonium','salisbury','boston']))
for th in [0.1,0.3,0.5,0.7,0.9,1.0]:
    for lam in [0.3,1.0]:
        m.uk = {'theta13':np.full(m.NDRAW,th),'theta28':np.full(m.NDRAW,0.6),'lam':np.full(m.NDRAW,lam),
                'g28_disab_other':np.full(m.NDRAW,0.8),'g28_mental':np.full(m.NDRAW,0.1)}
        res,g = m.run()
        vals=[]
        for inc in ['tokyo','anthrax','goiania','polonium','salisbury','boston']:
            a,_=res[inc]; N=a['N']
            ct=np.median(a['uk_t']/N); cks=np.median(a['kr_s']/N)
            vals.append(f"{ct:.3f}{'<' if ct<cks else '!'}")
        print(f"{th:8.1f} {lam:5.1f} | " + " ".join(f"{v:>9s}" for v in vals))
