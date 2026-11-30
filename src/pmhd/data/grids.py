import os
import numpy as np
from scipy import optimize as opt
from .. import cons
from .. import pars

def k_grid(kmin=20, kmax=26.9, nk=69):
    return 2*np.pi/np.logspace(kmin, kmax, nk, endpoint = False)

def eps_grid(epsmin=-0.01, epsmax=-1, num =100):
    return np.linspace(epsmin,epsmax,num)

def z_grid(zin=1900, zfin=600, stepsize=-1):
    return np.arange(zin,zfin,stepsize)

def theta_grid(thetamin = 0, thetamax=np.pi/2, thetanum=17):
    return np.linspace(thetamin,thetamax,thetanum)

def theta_gridfull(thetamin = 0, thetamax=np.pi, thetanum=33):
    return np.linspace(thetamin,thetamax,thetanum)

def B0_grid(Bmax, Bmin, nB):
    return np.logspace(np.log10(Bmin), np.log10(Bmax), nB)

# Neutrino decoupling (T = 1 MeV): modes whose natural horizon-crossing
# redshift would be earlier than this are instead initialized at Z_NUDEC, so
# we can skip over the periods of neutrino diffusion and free-streaming
# damping (see paper, Sec. "Fluid regimes in the early Universe"). Applied
# directly to zcrossarr below so every consumer of zcrossarr picks this up
# automatically.
Z_NUDEC = 1.0e6 / (8.617333262e-5 * cons.T0) - 1.0

# -----------------------------
# paths for saved arrays
# -----------------------------
data_dir = os.path.join(os.path.dirname(__file__), 'pre_stored_data')
zc_path = os.path.join(data_dir, 'zcrossarr.npy')
# Free-streaming transition lambda = l_MFP = (a n_e sigma_T)^-1 with n_e including the helium electrons (x_e = 1 + 2 f_He when
# He is fully ionised; manuscript Sec. II A 2 / Table I). PMHD_ZFS_HE=0 reproduces the pre-2026-10-12 hydrogen-only cache.
ZFS_HE = os.environ.get("PMHD_ZFS_HE", "1") != "0"
# The free-streaming redshifts depend on the background x_e, so the file is tagged by the RECFAST fudge setting
# (pars.BG_TAG) and carries a provenance record (the hash of the background it was built on), checked on load.
zf_path = os.path.join(data_dir, ('zfsarr_He' if ZFS_HE else 'zfsarr') + pars.BG_TAG + '.npy')
zf_prov_path = zf_path[:-4] + '.json'
B0_path = os.path.join(data_dir, 'B0arr.npy')


# -----------------------------
# function to regenerate arrays if needed
# -----------------------------
def generate_B_arr(Barr = None):
    """Compute B0arr and save to data/"""
    if Barr is None:
        Barr = np.concatenate((5*np.logspace(-9,-12,101)[:20],5*np.logspace(-9,-12,101)[20::2])) 

    os.makedirs(data_dir, exist_ok=True)
    np.save(B0_path, Barr)
    return Barr

def generate_z_arrays(karr=None, lamarr=None):
    """Compute zcrossarr and zfsarr and save to data/"""
    if karr is None:
        karr = k_grid()
    if lamarr is None:
        lamarr = 2*np.pi / karr  # or your real formula

    zcrossarr = np.zeros(len(karr))
    for kind in range(len(karr)):
        def horizcross(z):
            return cons.c*(1+z)/pars.H(z) - lamarr[kind]
        zcrossarr[kind] = min(opt.brentq(horizcross, 0, 1e11), Z_NUDEC)

    zfsarr = np.zeros(len(karr))
    for kind in range(len(karr)):
        def fscross(z):
            if ZFS_HE:   # n_e = n_H x_e with the helium electrons (plateau 1 + 2 f_He above z = 3e4)
                fhe = cons.yhe/(4.0*(1.0 - cons.yhe))
                xe = (1.0 + 2.0*fhe) if z >= 3e4 else pars.xe_full_He(z)
                hold = (1+z)/( pars.nh(z) * xe * cons.sigmat ) - lamarr[kind]
            elif z >= 3e4:
                hold = (1+z)/( pars.nh(z) * cons.sigmat ) - lamarr[kind]
            else:
                hold = pars.lgamma(z,pars.xe_full)*(1+z) - lamarr[kind]
            return hold
        zfsarr[kind] = opt.brentq(fscross, 0, 1e11)

    os.makedirs(data_dir, exist_ok=True)
    np.save(zc_path, zcrossarr)
    np.save(zf_path, zfsarr)
    import json
    with open(zf_prov_path, 'w') as f:
        json.dump(_background_record(), f, indent=1)
    return zcrossarr, zfsarr


# -----------------------------
# function to load arrays (and optionally regenerate)
# -----------------------------
def _background_record():
    """What the free-streaming cache depends on: the background x_e in use (hash of pars' cache file) and the fudge."""
    import hashlib
    if os.environ.get('PMHD_XE_BG_OLD', '0') != '0':
        return {'background': 'PMHD_XE_BG_OLD default-tolerance solve', 'fudge': pars.FUDGE_F}
    return {'background_cache': pars._xe_bg_cache.name,
            'background_sha256': hashlib.sha256(pars._xe_bg_cache.read_bytes()).hexdigest(), 'fudge': pars.FUDGE_F}


def _check_zfs_provenance():
    import json
    if not os.path.exists(zf_prov_path):
        raise RuntimeError(f'{zf_path} has no provenance record ({os.path.basename(zf_prov_path)}). The free-streaming '
                           'redshifts depend on the background x_e: regenerate with load_or_generate_z_arrays(force=True).')
    rec = json.load(open(zf_prov_path))
    if rec != _background_record():
        raise RuntimeError(f'{zf_path} was built on a different background ({rec}) than the one in use '
                           f'({_background_record()}): regenerate with load_or_generate_z_arrays(force=True).')


def load_or_generate_z_arrays(force=False):
    if not os.path.exists(zc_path) or not os.path.exists(zf_path) or force:
        return generate_z_arrays()
    _check_zfs_provenance()
    zcrossarr = np.load(zc_path)
    zfsarr = np.load(zf_path)
    return zcrossarr, zfsarr

def load_or_generate_B0arr(force=False):
    if not os.path.exists(B0_path) or force:
        return generate_B_arr()
    Barr = np.load(B0_path)
    return Barr

# # -----------------------------
# # load by default on import
# # -----------------------------
# zcrossarr, zfsarr = load_or_generate_z_arrays()
# B0arr = load_or_generate_B0arr()
