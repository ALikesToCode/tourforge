"""Download TSPLIB instances from a pinned mirror and check them.

The files are not redistributed with this package. :func:`fetch` downloads each one from a
GitHub mirror of TSPLIB pinned to a single commit, checks its SHA-256 against the table
below, and caches it locally. The optimal tour lengths are the published TSPLIB values
listed in the same mirror's ``solutions`` file.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

MIRROR = "https://raw.githubusercontent.com/mastqe/tsplib"
MIRROR_COMMIT = "775541365dc3f7f3cd6faa8d0e206036d2c45e0e"

SHA256 = {
    "ulysses16": "46064545dbb24b7f53b9b26802b422a903d92bc51ab835a73ec15733ab3cac46",
    "ulysses22": "5d78d3131b51d4130c28495ecc558da9208fbb9a8f4f7d38535421371ba79898",
    "bays29": "385c381b3bf28ed9f1065cb1672d02d1909b0eb66eab111d7c9887f9a796dc8f",
    "fri26": "80d6b51cf41459ba33ca883324f50b2f0694a4b787f2ae153c9cd97c8d8948c0",
    "dantzig42": "44e695b2084b13fe3efe790c783a4db1745df8947a482b1c8edcda63cb15b29d",
    "att48": "7a7b04423c4463e873ec5d1f0592ad4a5cba168018e3f4edfd7f7e541fde03ac",
    "eil51": "66c05ad077ffd64d5778e358bbd16be049f8c8ae880cbd24f034487331d1ccce",
    "berlin52": "8496a5838133e3c3eb25a9fa8893b1ac302593fc8dc325350643a0cabd8abadc",
    "brazil58": "7bd4c233951e3ddcf08118798d38dd42a8d3eb679988e389bf793b7dba231790",
    "st70": "60c09e8886609bf22d6dc699fe7d7aa1924207d084578aad1a377ec65cf15b1b",
    "eil76": "74a81d109969e0e46ecc62ff9bd051bfce36b508326bfcd22168e58d03af2447",
    "pr76": "5746518c9358041835e887663ad6c8b65432ff4b21eabf69e46417b4324ddcec",
    "gr96": "d03f1f2a5dbddfff39fdfa2fa8982fa01708065dc638446633dd6ca1c5c56979",
    "rat99": "f880e9afe0b655b5b0deae0b8835a5b48622172e28a1c1fc9bf70100cb97b46a",
    "kroA100": "e103100c1cf31dfc06be95a9d04011b5a8753bb65a3339594ca34404e574bdf5",
    "kroC100": "aef750b8051e011df3b0fae21f4d71273cf129bcf7f2a9b697c2406bcaec68d2",
    "rd100": "6f62863c4f5d9fe1d7226077923716b8d0ba76d58bae7eb65fdaff127c5cdf5c",
    "eil101": "537eb4836839ec6e4ff02fb9ca6833fa083a398b5fbb076b05954f0cbb7053c4",
    "lin105": "8d34cafef4279bf6ab077a5c5c75bc4757a509f9cbbfd42f7e3170a5e280e1cb",
    "pr124": "88d68985ef106d22d1f71ed596dbb19d044b4ef6c848015ed42be5f36bb95f45",
    "gr120": "de903724360c2ec745b1ec9119a1bd5679c49abff8ad39ef2e4e75e59e9b5d54",
    "ch130": "b9304715dff0085925598a51f36c24b7cf390cb991bd8262f061dd7497bd8742",
    "ch150": "05abd424f773269b13477d367e534797aac080fb536a28074a72a9c0ba8064f5",
    "si175": "f1c43203b7afa7cac97c67dce9f73b543cc622dbb36b91d0edfa6e5393c4e565",
    "kroA200": "fd1f7640e823286826796bfccd103787c25f0b52e7275fae7eabf286303c0cbe",
    "ts225": "efbb94f391a03df97fc46492e02d8756dc8a8c9fb6a98b4b74fbb6dedbc25913",
    "gil262": "662dac76952a676c709d250b124e689ce6b85782c7c595e8b9666217aaae9b65",
    "a280": "3fb489af4be6d04f2e84e73ec8302c32c65e6d344187b2347685fb311416e7bf",
    "lin318": "0de63cddb2a3ae9b10f3eaee4390ece107e2355445cdb5240db65a90eb1fe5fc",
    "pcb442": "0f58bc2f1aa0023764ebc14b3b0dcb6e765ffe173963fdc1cb8443d969842b51",
    "att532": "ac1707613da7f07e65604dbfb52bdbcfe572747f01e776cc82d39659b52b18fc",
    "rat783": "b9535dc5e44549f613bf6e34ee8667eed6f7a13e6b74c0b0451de95a480cabde",
    "pr1002": "2211b491e3b8c6ad087d58ead2a8480f9b1bb006fc4b9a245fc594cedd2ee8a7",
    "dsj1000": "6fdad6e74c25ed4a4756a561ba941c1c8e7fd77c4a3d0903ed788ec2d4095f61",
    "u1060": "b650149d3662588d39be22024c04b68df2957c0c7ab2a351ef84b30e780505c0",
    "vm1084": "37bdb51ff01b47f7f76189ff366f9ee11ae56799860ca9cf53dbb2175376a34d",
    "pcb1173": "14f0665de450385aa6a59a6f002e8e99103d4550550d38525fa6deb5169d5920",
    "d1291": "e87b34da0fb1176480c0f25bf5e7fde5cfe5b6e2081a20ab93b29906bbe6d17c",
    "nrw1379": "3795847d716a49f196bdb17000eef8982a375c66f9f1b27e905e8bf98aa1c9e8",
    "u1432": "3762b5ec208d8ba303863f6a1a0d2edbb4930edd9e4742b2046df07699199c2f",
    "d1655": "d0467ac6193c1fcc09038c40691f7cc8bd061004a6ebfaf443e2675e9211f384",
    "u2152": "11674ff5e28ab66ca4cf0a379fc2f45c60041c83e09a76fe22dd1d58f8f9c41a",
    "pr2392": "f08186bb906df499bcd6e86455afca29da0d83375e10ed6001872ad6e06334f1",
    "pcb3038": "25081ac540357ec34935a4b366f32e58b0d605565b888f876211769ec972b87a",
    "fnl4461": "bf07fbb812efbb179e573ee419b40979cd7dc56daafce0d4ee4eebcd55804241",
    "rl5915": "f0a3d2f8ea18e53b1428bab2ad5dd976b887101063371aae092a2ead20eaa899",
}

OPTIMA = {
    "a280": 2579,
    "att48": 10628,
    "att532": 27686,
    "bays29": 2020,
    "berlin52": 7542,
    "brazil58": 25395,
    "ch130": 6110,
    "ch150": 6528,
    "d1291": 50801,
    "d1655": 62128,
    "dantzig42": 699,
    "dsj1000": 18660188,
    "eil51": 426,
    "eil76": 538,
    "eil101": 629,
    "fnl4461": 182566,
    "fri26": 937,
    "gil262": 2378,
    "gr96": 55209,
    "gr120": 6942,
    "kroA100": 21282,
    "kroC100": 20749,
    "kroA200": 29368,
    "lin105": 14379,
    "lin318": 42029,
    "nrw1379": 56638,
    "pcb442": 50778,
    "pcb1173": 56892,
    "pcb3038": 137694,
    "pr76": 108159,
    "pr124": 59030,
    "pr1002": 259045,
    "pr2392": 378032,
    "rat99": 1211,
    "rat783": 8806,
    "rd100": 7910,
    "rl5915": 565530,
    "si175": 21407,
    "st70": 675,
    "ts225": 126643,
    "u1060": 224094,
    "u1432": 152970,
    "u2152": 64253,
    "ulysses16": 6859,
    "ulysses22": 7013,
    "vm1084": 239297,
}

SETS = {
    "smoke": ["ulysses22", "bays29", "att48", "eil51", "berlin52", "st70"],
    "classic": [
        "ulysses16",
        "ulysses22",
        "fri26",
        "bays29",
        "dantzig42",
        "att48",
        "eil51",
        "berlin52",
        "brazil58",
        "st70",
        "eil76",
        "pr76",
        "gr96",
        "rat99",
        "kroA100",
        "kroC100",
        "rd100",
        "eil101",
        "lin105",
        "gr120",
        "pr124",
        "ch130",
        "ch150",
        "si175",
        "kroA200",
        "ts225",
        "gil262",
        "a280",
        "lin318",
        "pcb442",
        "att532",
        "rat783",
        "dsj1000",
        "pr1002",
    ],
    "large": [
        "u1060",
        "vm1084",
        "pcb1173",
        "d1291",
        "nrw1379",
        "u1432",
        "d1655",
        "u2152",
        "pr2392",
        "pcb3038",
        "fnl4461",
        "rl5915",
    ],
}


class FetchError(RuntimeError):
    """Raised when an instance cannot be downloaded or fails its checksum."""


def default_cache() -> Path:
    """``$TOURFORGE_CACHE``, else ``$XDG_CACHE_HOME/tourforge``, else ``~/.cache/tourforge``."""
    env = os.environ.get("TOURFORGE_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "tourforge"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(name: str, cache_dir: Path | None = None, *, timeout: float = 60.0) -> Path:
    """Return the path of a checked local copy of TSPLIB instance ``name``."""
    if name not in SHA256:
        known = ", ".join(sorted(SHA256))
        raise FetchError(f"{name!r} is not in the pinned table; known instances: {known}")
    cache = cache_dir or default_cache()
    path = cache / f"{name}.tsp"
    if path.is_file() and _sha256(path.read_bytes()) == SHA256[name]:
        return path
    url = f"{MIRROR}/{MIRROR_COMMIT}/{name}.tsp"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # fixed https URL
            data = resp.read()
    except OSError as exc:
        raise FetchError(f"could not download {url}: {exc}") from exc
    digest = _sha256(data)
    if digest != SHA256[name]:
        raise FetchError(f"{name}: checksum mismatch (got {digest}, expected {SHA256[name]})")
    cache.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path
