"""
Location of the Lyman-alpha moment tables: {a,b,c}barinterpmaster.pkl and f2bars_dict/.

Every consumer (FSR_TLA_Tfs*, cross_corr_and_source_f*, xe2*, single_mode_source) reads the tables through
``tables_dir()``, so an alternative table set (e.g. a rebuild with different physics) can be used by exporting
``PMHD_TABLES_DIR`` without touching the canonical copy.  Other pre-stored inputs (HyRec output, z-crossing caches,
tau0arr) are NOT redirected.

The tables in ``pre_stored_data`` use the non-reflecting closure at ell_max = 14 in all three towers and include the
first-order Doppler l=1 source and the Doppler/aberration keys.
"""
import os
from pathlib import Path

DEFAULT_TABLES_DIR = Path(__file__).resolve().parent / "pre_stored_data"


_CHECKED = set()


def check_tables_provenance(d):
    """If the table directory records its provenance (TABLES_PROVENANCE.json), require the constants set and the
    background it was built on to be the ones in use: the second-order coefficients cancel to several digits, so the
    tables and the background must match."""
    d = Path(d)
    if d in _CHECKED or not (d / "TABLES_PROVENANCE.json").exists():
        return
    import json, hashlib
    from pmhd import cons, pars
    prov = json.loads((d / "TABLES_PROVENANCE.json").read_text())
    if prov.get("codata_set") != cons.CODATA_SET:
        raise RuntimeError(f"tables in {d} were built with {prov.get('codata_set')}, the package uses {cons.CODATA_SET}")
    # Tables built before the fudge switch existed carry no 'fudge' key and are unfudged.
    if float(prov.get("fudge", 1.0)) != pars.FUDGE_F:
        raise RuntimeError(f"tables in {d} were built with RECFAST fudge factor {prov.get('fudge', 1.0)}, the package "
                           f"uses {pars.FUDGE_F} (PMHD_FUDGE / PMHD_FUDGE_F); build a separate table set for each")
    if os.environ.get("PMHD_XE_BG_OLD", "0") == "0":
        # Compare with the background ACTIVE now (pars._xe_bg_cache), not the file the record names: with the fudge on
        # the active background is a different file, and the named one would match unfudged tables.
        bg = pars._xe_bg_cache
        if hashlib.sha256(bg.read_bytes()).hexdigest() != prov["background_sha256"]:
            raise RuntimeError(f"tables in {d} were built on a different background than {bg}")
    _CHECKED.add(d)


def tables_dir():
    d = Path(os.environ.get("PMHD_TABLES_DIR", str(DEFAULT_TABLES_DIR)))
    check_tables_provenance(d)
    return d
