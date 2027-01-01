"""Registry of all 25 pure synthetic scientific worlds in TinyLab across 6 disciplines."""
from __future__ import annotations

from typing import Any, Callable, Dict, List

from .math.v3d_voxel import generate_v3d_instance, v3d_instruction, render_v3d_scene, verify_v3d
from .math.fld_origami import generate_fld_instance, fld_instruction, render_fld_scene, verify_fld
from .math.gec_linkage import generate_gec_instance, gec_instruction, render_gec_scene, verify_gec
from .math.lpx_polytope import generate_lpx_instance, lpx_instruction, render_lpx_scene, verify_lpx
from .math.net_geodesic import generate_net_instance, net_instruction, render_net_scene, verify_net
from .math.cfx_conics import generate_cfx_instance, cfx_instruction, render_cfx_scene, verify_cfx
from .physics.opt_optics import generate_opt_instance, opt_instruction, render_opt_scene, verify_opt
from .physics.cir_circuit import generate_cir_instance, cir_instruction, render_cir_scene, verify_cir
from .physics.mag_spectrometer import generate_mag_instance, mag_instruction, render_mag_scene, verify_mag
from .physics.wav_wave import generate_wav_instance, wav_instruction, render_wav_scene, verify_wav
from .physics.kin_platoon import generate_kin_instance, kin_instruction, render_kin_scene, verify_kin
from .physics.ind_rails import generate_ind_instance, ind_instruction, render_ind_scene, verify_ind
from .chemistry.tit_titration import generate_tit_instance, tit_instruction, render_tit_scene, verify_tit
from .chemistry.spn_spinel import generate_spn_instance, spn_instruction, render_spn_scene, verify_spn
from .chemistry.brg_redox import generate_brg_instance, brg_instruction, render_brg_scene, verify_brg
from .chemistry.gas_scrubber import generate_gas_instance, gas_instruction, render_gas_scene, verify_gas
from .chemistry.ion_electrodialysis import generate_ion_instance, ion_instruction, render_ion_scene, verify_ion
from .biology.eco_foodweb import generate_eco_instance, eco_instruction, render_eco_scene, verify_eco
from .biology.mic_microscope import generate_mic_instance, mic_instruction, render_mic_scene, verify_mic
from .biology.arc_reflex import generate_arc_instance, arc_instruction, render_arc_scene, verify_arc
from .earth.geo_terrain import generate_geo_instance, geo_instruction, render_geo_scene, verify_geo
from .earth.iso_isobars import generate_iso_instance, iso_instruction, render_iso_scene, verify_iso
from .earth.sol_ephemeris import generate_sol_instance, sol_instruction, render_sol_scene, verify_sol
from .economics.mkt_market import generate_mkt_instance, mkt_instruction, render_mkt_scene, verify_mkt
from .economics.cob_cobweb import generate_cob_instance, cob_instruction, render_cob_scene, verify_cob

SHARED_WORLDS: List[str] = ["V3D", "FLD", "GEC", "OPT", "CIR", "GEO"]
DISTINCT_WORLDS: List[str] = ["LPX", "MAG", "WAV", "TIT", "ECO", "ISO"]
SCREENED_WORLDS: List[str] = ["NET", "KIN", "SPN", "BRG", "GAS", "MIC", "MKT"]
UNSCREENED_WORLDS: List[str] = ["CFX", "IND", "ION", "ARC", "SOL", "COB"]

FAMILIES: List[str] = [
    "V3D", "FLD", "GEC", "LPX", "NET", "CFX",
    "OPT", "CIR", "MAG", "WAV", "KIN", "IND",
    "TIT", "SPN", "BRG", "GAS", "ION",
    "ECO", "MIC", "ARC",
    "GEO", "ISO", "SOL",
    "MKT", "COB",
]

# Backward-compatible cohort aliases
LEGACY_FAMILIES = SHARED_WORLDS
HETEROGENEOUS_FAMILIES = DISTINCT_WORLDS

DISCIPLINE_MAP: Dict[str, str] = {
    "V3D": "A_Math",
    "FLD": "A_Math",
    "GEC": "A_Math",
    "LPX": "A_Math",
    "NET": "A_Math",
    "CFX": "A_Math",
    "OPT": "B_Physics",
    "CIR": "B_Physics",
    "MAG": "B_Physics",
    "WAV": "B_Physics",
    "KIN": "B_Physics",
    "IND": "B_Physics",
    "TIT": "C_Chemistry",
    "SPN": "C_Chemistry",
    "BRG": "C_Chemistry",
    "GAS": "C_Chemistry",
    "ION": "C_Chemistry",
    "ECO": "D_Biology",
    "MIC": "D_Biology",
    "ARC": "D_Biology",
    "GEO": "E_Earth",
    "ISO": "E_Earth",
    "SOL": "E_Earth",
    "MKT": "F_Economics",
    "COB": "F_Economics",
}

COHORT_MAP: Dict[str, str] = {
    "V3D": "shared",
    "FLD": "shared",
    "GEC": "shared",
    "LPX": "distinct",
    "NET": "screened",
    "CFX": "unscreened",
    "OPT": "shared",
    "CIR": "shared",
    "MAG": "distinct",
    "WAV": "distinct",
    "KIN": "screened",
    "IND": "unscreened",
    "TIT": "distinct",
    "SPN": "screened",
    "BRG": "screened",
    "GAS": "screened",
    "ION": "unscreened",
    "ECO": "distinct",
    "MIC": "screened",
    "ARC": "unscreened",
    "GEO": "shared",
    "ISO": "distinct",
    "SOL": "unscreened",
    "MKT": "screened",
    "COB": "unscreened",
}

TITLE_MAP: Dict[str, str] = {
    "V3D": "6-View Voxel CAD",
    "FLD": "Dual-Die Origami",
    "GEC": "Apollonius Linkage",
    "LPX": "Active-Set Polytope",
    "NET": "Cuboid Geodesic Net",
    "CFX": "Confocal Conics",
    "OPT": "5-Beam Optics",
    "CIR": "6-Dial Bridge",
    "MAG": "Lorentz Spectrometer",
    "WAV": "Mechanical Wave PDE",
    "KIN": "Delayed Platoon",
    "IND": "Coupled EM Rails",
    "TIT": "Acid-Base Manifold",
    "SPN": "Spinel Crystal XRD",
    "BRG": "Redox Electron Bridge",
    "GAS": "Suck-Back Scrubber",
    "ION": "Electrodialysis Cell",
    "ECO": "6-Species Food Web",
    "MIC": "Inverted Microscope",
    "ARC": "Neuro-Reflex Arc",
    "GEO": "RF Contour LOS",
    "ISO": "Synoptic Isobars",
    "SOL": "Dual-Site Solar",
    "MKT": "4-Staple Equilibrium",
    "COB": "Agricultural Cobweb",
}

REGISTRY: Dict[str, Dict[str, Callable[..., Any]]] = {
    "V3D": {"generate": generate_v3d_instance, "render": render_v3d_scene, "verify": verify_v3d, "instruction": v3d_instruction},
    "FLD": {"generate": generate_fld_instance, "render": render_fld_scene, "verify": verify_fld, "instruction": fld_instruction},
    "GEC": {"generate": generate_gec_instance, "render": render_gec_scene, "verify": verify_gec, "instruction": gec_instruction},
    "LPX": {"generate": generate_lpx_instance, "render": render_lpx_scene, "verify": verify_lpx, "instruction": lpx_instruction},
    "NET": {"generate": generate_net_instance, "render": render_net_scene, "verify": verify_net, "instruction": net_instruction},
    "CFX": {"generate": generate_cfx_instance, "render": render_cfx_scene, "verify": verify_cfx, "instruction": cfx_instruction},
    "OPT": {"generate": generate_opt_instance, "render": render_opt_scene, "verify": verify_opt, "instruction": opt_instruction},
    "CIR": {"generate": generate_cir_instance, "render": render_cir_scene, "verify": verify_cir, "instruction": cir_instruction},
    "MAG": {"generate": generate_mag_instance, "render": render_mag_scene, "verify": verify_mag, "instruction": mag_instruction},
    "WAV": {"generate": generate_wav_instance, "render": render_wav_scene, "verify": verify_wav, "instruction": wav_instruction},
    "KIN": {"generate": generate_kin_instance, "render": render_kin_scene, "verify": verify_kin, "instruction": kin_instruction},
    "IND": {"generate": generate_ind_instance, "render": render_ind_scene, "verify": verify_ind, "instruction": ind_instruction},
    "TIT": {"generate": generate_tit_instance, "render": render_tit_scene, "verify": verify_tit, "instruction": tit_instruction},
    "SPN": {"generate": generate_spn_instance, "render": render_spn_scene, "verify": verify_spn, "instruction": spn_instruction},
    "BRG": {"generate": generate_brg_instance, "render": render_brg_scene, "verify": verify_brg, "instruction": brg_instruction},
    "GAS": {"generate": generate_gas_instance, "render": render_gas_scene, "verify": verify_gas, "instruction": gas_instruction},
    "ION": {"generate": generate_ion_instance, "render": render_ion_scene, "verify": verify_ion, "instruction": ion_instruction},
    "ECO": {"generate": generate_eco_instance, "render": render_eco_scene, "verify": verify_eco, "instruction": eco_instruction},
    "MIC": {"generate": generate_mic_instance, "render": render_mic_scene, "verify": verify_mic, "instruction": mic_instruction},
    "ARC": {"generate": generate_arc_instance, "render": render_arc_scene, "verify": verify_arc, "instruction": arc_instruction},
    "GEO": {"generate": generate_geo_instance, "render": render_geo_scene, "verify": verify_geo, "instruction": geo_instruction},
    "ISO": {"generate": generate_iso_instance, "render": render_iso_scene, "verify": verify_iso, "instruction": iso_instruction},
    "SOL": {"generate": generate_sol_instance, "render": render_sol_scene, "verify": verify_sol, "instruction": sol_instruction},
    "MKT": {"generate": generate_mkt_instance, "render": render_mkt_scene, "verify": verify_mkt, "instruction": mkt_instruction},
    "COB": {"generate": generate_cob_instance, "render": render_cob_scene, "verify": verify_cob, "instruction": cob_instruction},
}


def generate(world: str, index: int = 101, difficulty: str = "moderate") -> Dict[str, Any]:
    """Generate a deterministic scene for one of the 25 worlds."""
    return REGISTRY[world.upper()]["generate"](index, difficulty=difficulty)


def render(world: str, scene: Dict[str, Any], out_path: Any, submission: Any = None) -> Any:
    """Render a scene (initial state or candidate controls) to PNG."""
    return REGISTRY[world.upper()]["render"](scene, out_path, submission=submission)


def verify(world: str, scene: Dict[str, Any], submission: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate dual repair (T) and preservation (P) verifiers."""
    return REGISTRY[world.upper()]["verify"](scene, submission)


def instruction(world: str, scene: Dict[str, Any]) -> str:
    """Return the task prompt for a scene."""
    return REGISTRY[world.upper()]["instruction"](scene)


__all__ = [
    "COHORT_MAP", "DISCIPLINE_MAP", "DISTINCT_WORLDS", "FAMILIES",
    "HETEROGENEOUS_FAMILIES", "LEGACY_FAMILIES", "REGISTRY",
    "SCREENED_WORLDS", "SHARED_WORLDS", "TITLE_MAP", "UNSCREENED_WORLDS",
    "generate", "instruction", "render", "verify",
]
