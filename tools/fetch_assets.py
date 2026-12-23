"""Download a curated CC0 asset set from Poly Haven into data/assets/ (textures: diffuse + GL normal + roughness, 2k jpg;
HDRIs: 2k .hdr). Standard library only. Re-running skips files that already exist.

    python tools/fetch_assets.py [--res 2k]
"""
import argparse, json, os, sys, urllib.request

UA = {"User-Agent": "cornercue-dataset-tool"}
API = "https://api.polyhaven.com/files/"

# role -> poly haven ids. Chosen after reviewing real residential street imagery: grey, cracked, tar-sealed, patched asphalt;
# weathered grey concrete sidewalk / kerb; lawn strips; mixed siding / brick / stucco houses; asphalt-shingle roofs.
TEXTURES = {
    "asphalt":  ["asphalt_04", "asphalt_02", "aerial_asphalt_01"],
    "concrete": ["rough_concrete", "dirty_concrete", "concrete_floor_02"],
    "grass":    ["grass_ground", "leafy_grass", "sparse_grass"],
    "brick":    ["red_brick_03", "red_bricks_04", "brick_wall_005"],
    "siding":   ["painted_plaster_wall", "plastered_wall_02", "white_stucco", "grey_plaster", "yellow_plaster", "weathered_plank_siding", "wood_planks_grey"],
    "roof":     ["grey_roof_01", "roof_slates_02", "grey_roof_tiles"],
    "bark":     ["bark_brown_01", "bark_brown_02"],
    "tactile":  ["brick_pavement", "red_brick_pavers"],
}
# overcast / flat-light skies (the scene supplies its own ground and buildings; "puresky" variants are sky only)
HDRIS = ["kloofendal_overcast_puresky", "kloofendal_misty_morning_puresky", "overcast_soil_puresky", "mud_road_puresky",
         "kloppenheim_01_puresky", "snow_field_puresky"]
HDRIS_BY_LIGHT = {
    "sunny":  ["kloofendal_48d_partly_cloudy_puresky", "kloofendal_43d_clear_puresky", "farm_field_puresky", "kloppenheim_03_puresky", "qwantani_noon_puresky"],
    "lowsun": ["qwantani_late_afternoon_puresky", "syferfontein_18d_clear_puresky", "syferfontein_6d_clear_puresky", "kloofendal_28d_misty_puresky"],
    "dusk":   ["qwantani_dusk_1_puresky", "qwantani_dusk_2_puresky", "belfast_sunset_puresky", "evening_road_01_puresky"],
    "night":  ["kloppenheim_02_puresky", "qwantani_night_puresky", "kloppenheim_07_puresky"],
}


def get(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, open(dest + ".part", "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    os.replace(dest + ".part", dest)


def files(asset):
    with urllib.request.urlopen(urllib.request.Request(API + asset, headers=UA), timeout=60) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="2k")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "assets"))
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    manifest = {"textures": {}, "hdris": []}
    for role, ids in TEXTURES.items():
        for aid in ids:
            try:
                f = files(aid)
                maps = {"diff": f["Diffuse"][a.res]["jpg"]["url"], "nor": f["nor_gl"][a.res]["jpg"]["url"],
                        "rough": f["Rough"][a.res]["jpg"]["url"]}
                for k, u in maps.items():
                    get(u, os.path.join(out, "tex", role, aid, f"{k}.jpg"))
                manifest["textures"].setdefault(role, []).append(aid)
                print("ok  ", role, aid, flush=True)
            except Exception as e:
                print("FAIL", role, aid, repr(e), file=sys.stderr, flush=True)
    for light, aid in [("overcast", h) for h in HDRIS] + [(k, h) for k, v in HDRIS_BY_LIGHT.items() for h in v]:
        try:
            u = files(aid)["hdri"][a.res]["hdr"]["url"]
            get(u, os.path.join(out, "hdri", f"{aid}.hdr"))
            manifest.setdefault("hdris_by_light", {}).setdefault(light, []).append(aid)
            if light == "overcast":
                manifest["hdris"].append(aid)
            print("ok   hdri", aid, flush=True)
        except Exception as e:
            print("FAIL hdri", aid, repr(e), file=sys.stderr, flush=True)
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    with open(os.path.join(out, "LICENSE.txt"), "w") as fh:
        fh.write("All assets in this folder are CC0 (public domain), from https://polyhaven.com. Not tracked by git.\n")


if __name__ == "__main__":
    main()
