importScripts("https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js");

let pyodide = null;

function send(type, payload = {}) {
  self.postMessage({ type, ...payload });
}

async function initEngine() {
  try {
    send("init_status", { msg: "Loading Pyodide WebAssembly core...", pct: 15 });
    pyodide = await loadPyodide();

    send("init_status", { msg: "Loading Shapely 2.0, PyProj & NumPy...", pct: 55 });
    await pyodide.loadPackage(["micropip", "shapely", "pyproj", "numpy"]);

    send("init_status", { msg: "Installing PyShp (Shapefile reader/writer)...", pct: 85 });
    await pyodide.runPythonAsync(`
import micropip
await micropip.install("pyshp")
    `);

    send("init_ready", { msg: "WebAssembly GIS Engine Ready" });
  } catch (err) {
    send("init_error", { error: err.message || String(err) });
  }
}

initEngine();

const PYTHON_QC_ENGINE = `
import os
import json
import time
import glob
import math
import shutil
import zipfile
import numpy as np
import shapefile
import pyproj
import shapely
from shapely.geometry import shape, mapping, Polygon, MultiPolygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union, transform
from shapely.validation import make_valid, explain_validity
from shapely.strtree import STRtree

def extract_polygonal(geom):
    if geom is None or geom.is_empty:
        return None
    gt = geom.geom_type
    if gt in ("Polygon", "MultiPolygon"):
        return geom
    if hasattr(geom, "geoms"):
        parts = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty]
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else unary_union(parts)
    return None

def safe_orient(poly):
    try:
        # ESRI Shapefile spec: CW exterior, CCW holes
        return orient(poly, sign=-1.0)
    except Exception:
        return poly

def write_shapefile_bundle(records, out_dir, base_name, to_orig, original_wkt):
    os.makedirs(out_dir, exist_ok=True)
    out_base = os.path.join(out_dir, base_name)

    w = shapefile.Writer(out_base, shapeType=shapefile.POLYGON)
    w.field("err_id", "C", size=15)
    w.field("rule", "C", size=28)
    w.field("feat_a_cod", "C", size=40)
    w.field("feat_b_cod", "C", size=40)
    w.field("area_sqm", "N", size=16, decimal=3)
    w.field("perim_m", "N", size=16, decimal=3)
    w.field("compact", "N", size=10, decimal=5)
    w.field("detail", "C", size=80)

    count = 0
    for rec in records:
        geom = rec["geom_metric"]
        polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
        for p in polys:
            if p is None or p.is_empty or p.geom_type != "Polygon":
                continue
            out_p = transform(to_orig, p) if to_orig else p
            out_p = extract_polygonal(out_p)
            if out_p is None:
                continue
            if isinstance(out_p, MultiPolygon):
                sub_polys = list(out_p.geoms)
            else:
                sub_polys = [out_p]
            for sp in sub_polys:
                if sp.is_empty:
                    continue
                count += 1
                w.shape(mapping(safe_orient(sp)))
                w.record(
                    str(rec["err_id"])[:15],
                    str(rec["rule"])[:28],
                    str(rec["feat_a_cod"])[:40],
                    str(rec["feat_b_cod"])[:40],
                    float(rec["area_sqm"]),
                    float(rec["perim_m"]),
                    float(rec["compactness"]),
                    str(rec["detail"])[:80]
                )
    w.close()

    if original_wkt:
        with open(out_base + ".prj", "w", encoding="utf-8") as f:
            f.write(original_wkt)
    with open(out_base + ".cpg", "w", encoding="utf-8") as f:
        f.write("UTF-8")

    return count

def run_topology_qc(zip_path, selected_shp_rel, snap_tol, min_area, pp_thresh, rules_json):
    rules = json.loads(rules_json)
    t_start = time.time()

    def report(step, status, pct, msg, eta=None):
        elapsed = round(time.time() - t_start, 1)
        js_report(step, status, float(pct), str(msg), -1.0 if eta is None else float(max(0.0, eta)), float(elapsed))

    work_dir = "/tmp/topo_qc_v2"
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir)
    os.makedirs(work_dir, exist_ok=True)

    # ================================================================
    # STEP 1: Extract & Filter Archive
    # ================================================================
    report(1, "active", 3, "Extracting ZIP archive and skipping any .lock files...", 20)
    extract_dir = os.path.join(work_dir, "extracted")
    os.makedirs(extract_dir, exist_ok=True)

    skipped_locks = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            low = member.filename.lower()
            if low.endswith(".lock") or low.endswith(".sr.lock") or "__macosx" in low:
                skipped_locks += 1
                continue
            zf.extract(member, extract_dir)

    if skipped_locks > 0:
        report(1, "active", 6, f"Safely skipped {skipped_locks} lock/system file(s) inside ZIP.", 18)

    shp_files = glob.glob(os.path.join(extract_dir, "**", "*.shp"), recursive=True)
    if not shp_files:
        raise FileNotFoundError("No .shp file found inside the uploaded ZIP archive.")

    input_shp = shp_files[0]
    if selected_shp_rel:
        for cand in shp_files:
            if cand.replace("\\\\", "/").endswith(selected_shp_rel.replace("\\\\", "/")):
                input_shp = cand
                break

    base_path = os.path.splitext(input_shp)[0]
    prj_path = base_path + ".prj"
    shp_name = os.path.basename(input_shp)
    report(1, "done", 10, f"Extracted target layer: {shp_name}", 16)

    # ================================================================
    # STEP 2: Read Geometries, Attributes & CRS Reprojection
    # ================================================================
    report(2, "active", 12, "Reading shapefile attributes and projection (.prj)...", 15)

    original_crs = None
    original_wkt = None
    crs_label = "Unknown (Missing .prj — Assumed Planar Meters)"
    if os.path.exists(prj_path):
        with open(prj_path, "r", encoding="utf-8", errors="ignore") as f:
            original_wkt = f.read().strip()
        try:
            original_crs = pyproj.CRS.from_wkt(original_wkt)
            crs_label = f"{original_crs.name} ({'Geographic' if original_crs.is_geographic else 'Projected'})"
        except Exception as e:
            crs_label = f"Unrecognized .prj ({e})"

    sf = shapefile.Reader(input_shp)
    total_shapes = len(sf)
    fields = [f[0] for f in sf.fields[1:]]

    # Resolve ID column (FULL_CODE -> column after ORGI_UNIQUE_ID -> fallback)
    id_col_idx = None
    id_col_name = None
    if "FULL_CODE" in fields:
        id_col_name = "FULL_CODE"
        id_col_idx = fields.index("FULL_CODE")
    elif "ORGI_UNIQUE_ID" in fields:
        idx = fields.index("ORGI_UNIQUE_ID")
        id_col_idx = idx + 1 if idx + 1 < len(fields) else idx
        id_col_name = fields[id_col_idx]
    else:
        for i, c in enumerate(fields):
            if any(term in c.upper() for term in ["CODE", "UNIQUE", "PARCEL", "VILL", "WARD", "NAME", "ID"]):
                id_col_idx = i
                id_col_name = c
                break

    # Dynamic ETA estimator based on feature count
    est_total_sec = max(4.0, (total_shapes / 350.0) + (total_shapes ** 1.15) / 1400.0)
    report(2, "active", 14, f"Found {total_shapes:,} features | ID Field: {id_col_name or 'Row Index'} | CRS: {crs_label}", est_total_sec)

    raw_geoms = []
    feature_codes = []
    step_read_start = time.time()
    report_interval = max(250, total_shapes // 12)

    for idx, sr in enumerate(sf.iterShapeRecords()):
        if idx > 0 and idx % report_interval == 0:
            frac = idx / max(1, total_shapes)
            pct = 14 + frac * 10
            rem = max(2.0, est_total_sec * (1.0 - pct / 100.0))
            report(2, "active", pct, f"Reading geometries: {idx:,} / {total_shapes:,}...", rem)
        try:
            g = shape(sr.shape.__geo_interface__)
        except Exception:
            continue
        if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty:
            raw_geoms.append(g)
            code = str(sr.record[id_col_idx]).strip() if id_col_idx is not None else str(idx)
            feature_codes.append(code if code else f"ROW_{idx}")

    n_feats = len(raw_geoms)
    if n_feats == 0:
        raise ValueError("No valid Polygon or MultiPolygon features were found in this shapefile.")

    # Fast UTM CRS detection using header bbox (0.0001s instead of unary_union!)
    to_metric = None
    to_orig = None
    to_wgs84 = None
    work_crs = original_crs
    bbox = sf.bbox  # [minx, miny, maxx, maxy]
    looks_geographic = (bbox[0] >= -180.5 and bbox[2] <= 180.5 and bbox[1] >= -90.5 and bbox[3] <= 90.5)

    if original_crs and original_crs.is_geographic:
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        utm_zone = int((cx + 180.0) / 6.0) + 1
        epsg_code = (32600 + utm_zone) if cy >= 0 else (32700 + utm_zone)
        metric_crs = pyproj.CRS.from_epsg(epsg_code)
        work_crs = metric_crs
        report(2, "active", 25, f"Reprojecting {n_feats:,} polygons from Geographic CRS to UTM EPSG:{epsg_code}...", est_total_sec * 0.72)
        to_metric = pyproj.Transformer.from_crs(original_crs, metric_crs, always_xy=True).transform
        to_orig = pyproj.Transformer.from_crs(metric_crs, original_crs, always_xy=True).transform
        to_wgs84 = pyproj.Transformer.from_crs(metric_crs, pyproj.CRS.from_epsg(4326), always_xy=True).transform
        raw_geoms = [transform(to_metric, g) for g in raw_geoms]
    elif original_crs is not None:
        try:
            to_wgs84 = pyproj.Transformer.from_crs(original_crs, pyproj.CRS.from_epsg(4326), always_xy=True).transform
        except Exception:
            to_wgs84 = None
    elif looks_geographic:
        # Missing .prj but coordinates are clearly lon/lat degrees
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        utm_zone = int((cx + 180.0) / 6.0) + 1
        epsg_code = (32600 + utm_zone) if cy >= 0 else (32700 + utm_zone)
        wgs84_crs = pyproj.CRS.from_epsg(4326)
        metric_crs = pyproj.CRS.from_epsg(epsg_code)
        crs_label = f"Missing .prj (Auto-detected WGS84 -> UTM EPSG:{epsg_code})"
        to_metric = pyproj.Transformer.from_crs(wgs84_crs, metric_crs, always_xy=True).transform
        to_orig = pyproj.Transformer.from_crs(metric_crs, wgs84_crs, always_xy=True).transform
        to_wgs84 = to_orig
        report(2, "active", 25, f"No .prj found; coordinates look like Lat/Lon. Auto-projecting to UTM EPSG:{epsg_code}...", est_total_sec * 0.72)
        raw_geoms = [transform(to_metric, g) for g in raw_geoms]

    report(2, "done", 28, f"Loaded & prepared {n_feats:,} polygon features.", est_total_sec * 0.7)

    # ================================================================
    # STEP 3 & 4: Validity Check, Invalid Geometries & Precision Snapping
    # ================================================================
    report(3, "active", 30, "Validating topology integrity & applying precision grid snapping...", est_total_sec * 0.65)
    geom_arr = np.array(raw_geoms, dtype=object)

    error_records = []

    def calc_metrics(g):
        area = float(g.area)
        perim = float(g.length)
        pp = (4.0 * math.pi * area) / (perim * perim) if perim > 0 else 0.0
        return area, perim, pp

    def is_visible(g):
        if g is None or g.is_empty:
            return False
        area, perim, pp = calc_metrics(g)
        if area < min_area or perim == 0:
            return False
        return pp >= pp_thresh

    # Check Invalid / Self-Intersecting geometries BEFORE make_valid fixes them
    invalid_count = 0
    if rules.get("invalid", True):
        report(4, "active", 33, "Scanning for self-intersections & invalid rings...", est_total_sec * 0.62)
        valid_mask = shapely.is_valid(geom_arr)
        invalid_indices = np.where(~valid_mask)[0]
        for idx in invalid_indices:
            g_bad = geom_arr[idx]
            reason = explain_validity(g_bad)
            g_fixed = extract_polygonal(make_valid(g_bad))
            if g_fixed is None or g_fixed.is_empty:
                continue
            area, perim, pp = calc_metrics(g_fixed)
            invalid_count += 1
            error_records.append({
                "rule": "Invalid Geometry",
                "feat_a_cod": feature_codes[idx],
                "feat_b_cod": "N/A",
                "geom_metric": g_fixed,
                "area_sqm": round(area, 3),
                "perim_m": round(perim, 3),
                "compactness": round(pp, 5),
                "detail": reason[:80]
            })
        report(4, "done", 38, f"Invalid Geometry check complete: {invalid_count} issue(s) found.", est_total_sec * 0.56)
    else:
        report(4, "done", 38, "Invalid Geometry rule skipped by user.", est_total_sec * 0.56)

    # Vectorized repair & snapping
    geom_arr = shapely.make_valid(geom_arr)
    geom_arr = shapely.set_precision(geom_arr, grid_size=snap_tol)

    cleaned_geoms = []
    cleaned_codes = []
    for i, g in enumerate(geom_arr):
        pg = extract_polygonal(g)
        if pg is not None and not pg.is_empty:
            cleaned_geoms.append(pg)
            cleaned_codes.append(feature_codes[i])

    cleaned_arr = np.array(cleaned_geoms, dtype=object)
    n_clean = len(cleaned_arr)
    report(3, "done", 42, f"Cleaned & snapped {n_clean:,} valid polygons to {snap_tol} m grid.", est_total_sec * 0.52)

    # ================================================================
    # STEP 5: Rule — Must Not Have Gaps (Chunked Vectorized Union)
    # ================================================================
    gap_count = 0
    if rules.get("gaps", True):
        t_gap = time.time()
        report(5, "active", 44, f"Evaluating [Must Not Have Gaps] across {n_clean:,} polygons...", est_total_sec * 0.50)

        # Low quad_segs=4 keeps tiny snap buffers super lightweight and fast
        chunk_size = 400
        num_chunks = max(1, math.ceil(n_clean / chunk_size))
        partial_unions = []

        for c in range(num_chunks):
            s = c * chunk_size
            e = min(n_clean, s + chunk_size)
            sub_buf = shapely.buffer(cleaned_arr[s:e], snap_tol, quad_segs=4)
            partial_unions.append(shapely.union_all(sub_buf))

            frac = (c + 1) / num_chunks
            pct = 44 + frac * 16
            elapsed_g = time.time() - t_gap
            eta_g = (elapsed_g / max(0.05, frac)) * (1.0 - frac) + est_total_sec * 0.30
            report(5, "active", pct, f"Dissolving boundary chunks: {c + 1}/{num_chunks}...", eta_g)

        report(5, "active", 61, "Merging dissolved chunks & extracting interior gap rings...", est_total_sec * 0.28)
        merged_union = shapely.union_all(partial_unions)
        buffered_union = merged_union.buffer(-snap_tol, quad_segs=4)

        holes = []
        if isinstance(buffered_union, Polygon):
            holes.extend([Polygon(ring) for ring in buffered_union.interiors])
        elif isinstance(buffered_union, MultiPolygon):
            for poly in buffered_union.geoms:
                holes.extend([Polygon(ring) for ring in poly.interiors])

        for hole in holes:
            if is_visible(hole):
                gap_count += 1
                area, perim, pp = calc_metrics(hole)
                error_records.append({
                    "rule": "Must Not Have Gaps",
                    "feat_a_cod": f"GAP_{gap_count:04d}",
                    "feat_b_cod": "N/A",
                    "geom_metric": hole,
                    "area_sqm": round(area, 3),
                    "perim_m": round(perim, 3),
                    "compactness": round(pp, 5),
                    "detail": "Interior void / gap between polygons"
                })

        report(5, "done", 65, f"Gap check complete: {gap_count} visible gap(s) detected.", est_total_sec * 0.25)
    else:
        report(5, "done", 65, "Gap rule skipped by user.", est_total_sec * 0.25)

    # ================================================================
    # STEP 6: Rule — Must Not Overlap & Duplicate Geometries
    # ================================================================
    overlap_count = 0
    dup_count = 0
    check_overlaps = rules.get("overlaps", True)
    check_dups = rules.get("duplicates", True)

    if check_overlaps or check_dups:
        t_ov = time.time()
        report(6, "active", 67, "Building R-Tree spatial index for overlap & duplicate detection...", est_total_sec * 0.22)
        tree = STRtree(cleaned_arr)
        pairs = tree.query(cleaned_arr, predicate="intersects")
        left_idx = pairs[0]
        right_idx = pairs[1]
        mask = left_idx < right_idx
        left_idx = left_idx[mask]
        right_idx = right_idx[mask]

        total_pairs = len(left_idx)
        report(6, "active", 70, f"Testing {total_pairs:,} candidate intersecting polygon pairs...", max(2.0, total_pairs / 600.0))

        areas_all = shapely.area(cleaned_arr)
        pair_chunk = 350
        for s in range(0, total_pairs, pair_chunk):
            e = min(total_pairs, s + pair_chunk)
            la = left_idx[s:e]
            rb = right_idx[s:e]
            inters = shapely.intersection(cleaned_arr[la], cleaned_arr[rb])

            for k, inter in enumerate(inters):
                pg = extract_polygonal(inter)
                if pg is None or not is_visible(pg):
                    continue
                ia = int(la[k])
                ib = int(rb[k])
                area, perim, pp = calc_metrics(pg)

                area_a = float(areas_all[ia])
                area_b = float(areas_all[ib])
                min_ab = min(area_a, area_b)
                max_ab = max(area_a, area_b)

                is_dup = (min_ab > 0 and (area / min_ab) >= 0.985 and (min_ab / max_ab) >= 0.985)

                if is_dup and check_dups:
                    dup_count += 1
                    error_records.append({
                        "rule": "Duplicate Geometry",
                        "feat_a_cod": cleaned_codes[ia],
                        "feat_b_cod": cleaned_codes[ib],
                        "geom_metric": pg,
                        "area_sqm": round(area, 3),
                        "perim_m": round(perim, 3),
                        "compactness": round(pp, 5),
                        "detail": "Stacked / identical duplicate polygon"
                    })
                elif check_overlaps:
                    overlap_count += 1
                    pct_a = round((area / area_a) * 100, 1) if area_a > 0 else 0
                    error_records.append({
                        "rule": "Must Not Overlap",
                        "feat_a_cod": cleaned_codes[ia],
                        "feat_b_cod": cleaned_codes[ib],
                        "geom_metric": pg,
                        "area_sqm": round(area, 3),
                        "perim_m": round(perim, 3),
                        "compactness": round(pp, 5),
                        "detail": f"Overlap ({pct_a}% of {cleaned_codes[ia]})"
                    })

            if total_pairs > 0:
                frac = e / total_pairs
                pct = 70 + frac * 18
                elapsed_ov = time.time() - t_ov
                eta_ov = (elapsed_ov / max(0.05, frac)) * (1.0 - frac) + 1.5
                report(6, "active", pct, f"Checked {e:,}/{total_pairs:,} pairs | Overlaps: {overlap_count}, Duplicates: {dup_count}", eta_ov)

        report(6, "done", 89, f"Overlap & Duplicate scan complete: {overlap_count} overlap(s), {dup_count} duplicate(s).", 2.0)
    else:
        report(6, "done", 89, "Overlap & Duplicate rules skipped by user.", 1.5)

    # ================================================================
    # STEP 7: Package All Export Formats (ZIP, Folder, GeoJSON, Table)
    # ================================================================
    report(7, "active", 91, "Assigning Error IDs, projecting coordinates & packaging export bundles...", 1.5)

    # Assign final err_id and compute WGS84 centroids + GeoJSON features
    table_rows = []
    geojson_features = []
    map_features = []

    for i, rec in enumerate(error_records):
        rec["err_id"] = f"ERR_{i+1:05d}"
        g_m = rec["geom_metric"]

        lat_val = None
        lon_val = None
        g_wgs = None
        if to_wgs84 is not None:
            try:
                g_wgs = transform(to_wgs84, g_m)
                c = g_wgs.representative_point()
                lon_val = round(float(c.x), 6)
                lat_val = round(float(c.y), 6)
            except Exception:
                g_wgs = None

        row = {
            "err_id": rec["err_id"],
            "rule": rec["rule"],
            "feat_a_cod": rec["feat_a_cod"],
            "feat_b_cod": rec["feat_b_cod"],
            "area_sqm": rec["area_sqm"],
            "perim_m": rec["perim_m"],
            "compactness": rec["compactness"],
            "detail": rec["detail"],
            "lat": lat_val,
            "lon": lon_val
        }
        table_rows.append(row)

        if g_wgs is not None and not g_wgs.is_empty:
            feat_obj = {
                "type": "Feature",
                "properties": row,
                "geometry": mapping(g_wgs)
            }
            geojson_features.append(feat_obj)
            # Keep map fast by capping preview at 4000 features if huge
            if len(map_features) < 4000:
                map_features.append(feat_obj)

    bundle_paths = {
        "all_zip": None,
        "overlaps_zip": None,
        "gaps_zip": None,
        "folder_files": []
    }

    if len(error_records) > 0:
        # 1. Full Topology Shapefile Bundle
        all_dir = os.path.join(work_dir, "all_errors")
        write_shapefile_bundle(error_records, all_dir, "Arc_Topology_Errors", to_orig, original_wkt)
        all_zip_base = os.path.join(work_dir, "topology_errors")
        shutil.make_archive(all_zip_base, "zip", all_dir)
        bundle_paths["all_zip"] = all_zip_base + ".zip"

        # List individual files for Direct Folder Save
        for fn in sorted(os.listdir(all_dir)):
            bundle_paths["folder_files"].append({
                "name": fn,
                "path": os.path.join(all_dir, fn)
            })

        # 2. Overlaps-Only Bundle
        ov_recs = [r for r in error_records if r["rule"] in ("Must Not Overlap", "Duplicate Geometry")]
        if ov_recs:
            ov_dir = os.path.join(work_dir, "overlaps_only")
            write_shapefile_bundle(ov_recs, ov_dir, "Topology_Overlaps", to_orig, original_wkt)
            ov_zip_base = os.path.join(work_dir, "overlaps_only")
            shutil.make_archive(ov_zip_base, "zip", ov_dir)
            bundle_paths["overlaps_zip"] = ov_zip_base + ".zip"

        # 3. Gaps-Only Bundle
        gap_recs = [r for r in error_records if r["rule"] == "Must Not Have Gaps"]
        if gap_recs:
            gap_dir = os.path.join(work_dir, "gaps_only")
            write_shapefile_bundle(gap_recs, gap_dir, "Topology_Gaps", to_orig, original_wkt)
            gap_zip_base = os.path.join(work_dir, "gaps_only")
            shutil.make_archive(gap_zip_base, "zip", gap_dir)
            bundle_paths["gaps_zip"] = gap_zip_base + ".zip"

    total_time = round(time.time() - t_start, 2)
    report(7, "done", 100, f"Completed in {total_time}s! Total errors detected: {len(error_records):,}.", 0)

    summary = {
        "input_shp": shp_name,
        "total_features": n_feats,
        "id_field": id_col_name or "Row Index",
        "crs_label": crs_label,
        "snap_tol": snap_tol,
        "min_area": min_area,
        "pp_thresh": pp_thresh,
        "elapsed_sec": total_time,
        "total_errors": len(error_records),
        "counts": {
            "overlaps": overlap_count,
            "gaps": gap_count,
            "invalid": invalid_count,
            "duplicates": dup_count
        },
        "areas_sqm": {
            "overlaps": round(sum(r["area_sqm"] for r in error_records if r["rule"] == "Must Not Overlap"), 3),
            "gaps": round(sum(r["area_sqm"] for r in error_records if r["rule"] == "Must Not Have Gaps"), 3),
            "invalid": round(sum(r["area_sqm"] for r in error_records if r["rule"] == "Invalid Geometry"), 3),
            "duplicates": round(sum(r["area_sqm"] for r in error_records if r["rule"] == "Duplicate Geometry"), 3)
        },
        "has_map": len(map_features) > 0,
        "map_truncated": len(geojson_features) > len(map_features)
    }

    return json.dumps({
        "summary": summary,
        "rows": table_rows,
        "geojson": {"type": "FeatureCollection", "features": geojson_features},
        "map_geojson": {"type": "FeatureCollection", "features": map_features},
        "bundles": bundle_paths
    })
`;

self.onmessage = async (event) => {
  const data = event.data;
  if (data.type !== "run") return;

  if (!pyodide) {
    send("run_error", { error: "GIS Engine is still initializing. Please wait a moment." });
    return;
  }

  try {
    const uint8 = new Uint8Array(data.zipBuffer);
    pyodide.FS.writeFile("/tmp/input.zip", uint8);

    pyodide.globals.set("js_report", (step, status, pct, msg, eta, elapsed) => {
      send("progress", { step, status, pct, msg, eta, elapsed });
    });

    await pyodide.runPythonAsync(PYTHON_QC_ENGINE);

    pyodide.globals.set("p_shp", data.selectedShp || "");
    pyodide.globals.set("p_snap", Number(data.snapTol));
    pyodide.globals.set("p_area", Number(data.minArea));
    pyodide.globals.set("p_pp", Number(data.ppThresh));
    pyodide.globals.set("p_rules", JSON.stringify(data.rules));

    const resultJson = await pyodide.runPythonAsync(
      `run_topology_qc("/tmp/input.zip", p_shp, p_snap, p_area, p_pp, p_rules)`
    );

    const parsed = JSON.parse(resultJson);
    const filesOut = {
      allZip: null,
      overlapsZip: null,
      gapsZip: null,
      folderFiles: []
    };

    if (parsed.bundles.all_zip) {
      filesOut.allZip = pyodide.FS.readFile(parsed.bundles.all_zip).slice();
    }
    if (parsed.bundles.overlaps_zip) {
      filesOut.overlapsZip = pyodide.FS.readFile(parsed.bundles.overlaps_zip).slice();
    }
    if (parsed.bundles.gaps_zip) {
      filesOut.gapsZip = pyodide.FS.readFile(parsed.bundles.gaps_zip).slice();
    }
    for (const f of parsed.bundles.folder_files) {
      filesOut.folderFiles.push({
        name: f.name,
        bytes: pyodide.FS.readFile(f.path).slice()
      });
    }

    send("run_complete", {
      summary: parsed.summary,
      rows: parsed.rows,
      geojson: parsed.geojson,
      mapGeojson: parsed.map_geojson,
      files: filesOut
    });
  } catch (err) {
    send("run_error", { error: err.message || String(err) });
  }
};
