#!/usr/bin/env python3

import os
import sys
import logging
import argparse
import traceback
import threading
import earthaccess
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from urllib.parse import urlparse
import rasterio as rio
from rasterio.session import AWSSession
from maap.maap import MAAP
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed


# =============================================================================
# CONFIG
# =============================================================================

L8_NAME_TO_INDEX = {
    "Blue": "B02", 
    "Green": "B03", 
    "Red": "B04",
    "NIR_Narrow": "B05", 
    "SWIR1": "B06", 
    "SWIR2": "B07", 
    "Fmask": "Fmask",
}

S2_NAME_TO_INDEX = {
    "Blue": "B02", 
    "Green": "B03", 
    "Red": "B04",
    "NIR_Narrow": "B8A", 
    "SWIR1": "B11", 
    "SWIR2": "B12", 
    "Fmask": "Fmask",
}

COMMON_BANDS = ["Blue", "Green", "Red", "NIR_Narrow", "SWIR1", "SWIR2", "Fmask"]

REQUIRED_HLS_BANDS = {
    "L30": {"B02", "B03", "B04", "B05", "B06", "B07", "Fmask"},
    "S30": {"B02", "B03", "B04", "B8A", "B11", "B12", "Fmask"},
}

QA_BIT = {
    "cloud": 1,           
    "adj_cloud": 2, 
    "cloud shadow": 3,
    "snowice": 4, 
    "water": 5
}

QA_FILL = 255
SR_SCALE = 0.0001
IMAGE_SIZE = (3660, 3660)

GDAL_CONFIG = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".TIF,.tif,.vrt",
    "VSI_CACHE": "TRUE",
    "GDAL_HTTP_MERGE_CONSECUTIVE_READS": "YES",
    "GDAL_HTTP_MULTIPLEX": "YES",    
    "GDAL_HTTP_VERSION": "2",       
    "GDAL_HTTP_MAX_RETRY": "3",     
    "GDAL_HTTP_RETRY_DELAY": "1",
    "AWS_REQUEST_PAYER": "requester", 
    "AWS_REGION": "us-west-2",   
}
os.environ.update(GDAL_CONFIG)

# =============================================================================
# LOGGING
# =============================================================================

logger = logging.getLogger("hls_pipeline")
logger.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

# =============================================================================
# AWS / MAAP SETUP
# =============================================================================
class S3CredentialManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._creds = None
        self._expiration = None
        self._maap = MAAP(maap_host="api.maap-project.org")

    def get_credentials(self):
        with self._lock:
            now = datetime.now(timezone.utc)
            
            # If creds are valid for at least 10 more minutes, reuse them
            if self._creds and self._expiration and now < (self._expiration - timedelta(minutes=10)):
                return self._creds
            
            logger.info("Fetching fresh Earthdata S3 credentials...")
            self._creds = self._maap.aws.earthdata_s3_credentials(
                'https://data.lpdaac.earthdatacloud.nasa.gov/s3credentials'
            )
            
            try:
                exp_str = self._creds.get('expiration')
                if exp_str:
                    self._expiration = datetime.fromisoformat(exp_str.replace(' ', 'T'))
                else:
                    raise ValueError("No expiration key found in credentials.")
            except Exception as e:
                tb_str = traceback.format_exc()
                logger.warning(f"Could not parse token expiration ({e}). Forcing refresh in 50 min.")
                self._expiration = now + timedelta(minutes=50)
                
            return self._creds

            
# def get_earthdata_credentials():
#     logger.info("Logging into Earthdata...")
#     maap = MAAP(maap_host="api.maap-project.org")
#     credentials = maap.aws.earthdata_s3_credentials(
#         'https://data.lpdaac.earthdatacloud.nasa.gov/s3credentials'
#     )
#     return credentials
    

def is_required_hls_tif(url: str) -> bool:
    base = os.path.basename(urlparse(url).path)
    if not base.startswith("HLS.") or not base.lower().endswith(".tif"):
        return False
    parts = base.split(".")
    if len(parts) < 8:
        return False
    product, band = parts[1], parts[-2]
    return product in REQUIRED_HLS_BANDS and band in REQUIRED_HLS_BANDS[product]

def get_required_hls_s3_links(granule):
    try:
        links = granule.data_links(access="direct")
    except Exception:
        links = []

    required = []
    for link in links:
        if isinstance(link, str) and link.startswith("s3://") and is_required_hls_tif(link):
            required.append(link)
    return sorted(set(required))

def search_hls_granules(mgrs_tile, start_date, end_date):
    logger.info(f"Searching for HLS scenes for {mgrs_tile} from {start_date} to {end_date}")
    results = earthaccess.search_data(
        short_name=["HLSL30", "HLSS30"],
        temporal=(start_date, end_date),
        granule_name=f"*T{mgrs_tile}*",
    )

    if len(results) == 0:
        raise RuntimeError(f"No HLS granule found for {mgrs_tile} {start_date}:{end_date}")

    logger.info(f"Found {len(results)} HLS granules")
    
    scenes = defaultdict(list)
    for granule in results:
        s3_links = get_required_hls_s3_links(granule)
        if not s3_links:
            continue
        scene_id = ".".join(os.path.basename(s3_links[0]).split(".")[:6])
        scenes[scene_id].extend(s3_links)
        
    return scenes

# =============================================================================
# PROCESS HLS
# =============================================================================
def save_geotiff(filename, data, profile, nodata=None):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    out_profile = profile.copy()

    for key in ["blockxsize", "blockysize", "tiled", "interleave", "photometric"]:
        out_profile.pop(key, None)

    predictor = 3 if np.issubdtype(data.dtype, np.floating) else 2

    out_profile.update({
        "driver": "COG",
        "dtype": data.dtype,
        "count": 1,
        "nodata": nodata,
        "compress": "LZW",
        "predictor": predictor,
        "blocksize": 512, 
        "overview_resampling": (
            "nearest" if nodata is not None else "average"
        ), 
    })

    with rio.open(filename, "w", **out_profile) as dst:
        dst.write(data, 1)

def read_single_band(band_url, s3_creds):
    """Helper for reading bands concurrently with thread-local credentials"""
    aws_session = AWSSession(
        aws_access_key_id=s3_creds['accessKeyId'],
        aws_secret_access_key=s3_creds['secretAccessKey'],
        aws_session_token=s3_creds.get('sessionToken')
    )
    
    with rio.Env(session=aws_session, **GDAL_CONFIG):
        with rio.open(band_url) as src:
            return src.read(1), src.profile

def process_and_save_scene(scene_id, scene_files, out_dir, cred_manager): #s3_creds):
    try:
        logger.info(f"Processing scene: {scene_id}")
        
        sat_type = scene_id.split('.')[1]
        name_to_index = L8_NAME_TO_INDEX if sat_type == "L30" else S2_NAME_TO_INDEX
        index_to_name = {v: k for k, v in name_to_index.items()}

        band_map = {}
        for f in scene_files:
            band_id = os.path.basename(f).split('.')[-2]
            if band_id in index_to_name:
                band_map[index_to_name[band_id]] = f

        if any(b not in band_map for b in COMMON_BANDS):
            missing = [b for b in COMMON_BANDS if b not in band_map]
            return f"SKIP  {scene_id} — missing band files: {missing}", None, None, None

        # logger.info(f"[{scene_id}] Streaming from S3 Links: {list(band_map.values())}")
         
        bands_data = {}
        profile = None
        
        s3_creds = cred_manager.get_credentials()
        # aws_session = AWSSession(
        #     aws_access_key_id=s3_creds['accessKeyId'],
        #     aws_secret_access_key=s3_creds['secretAccessKey'],
        #     aws_session_token=s3_creds.get('sessionToken')
        # )
        fmask, profile = read_single_band(band_map["Fmask"], s3_creds)

        # 3. Read spectral bands concurrently (pass s3_creds to the futures)
        spectral_bands = COMMON_BANDS[:-1]
        with ThreadPoolExecutor(max_workers=len(spectral_bands)) as band_exec:
            futures = {
                band_exec.submit(read_single_band, band_map[b_name], s3_creds): b_name
                for b_name in spectral_bands
            }
            for fut in as_completed(futures):
                b_name = futures[fut]
                bands_data[b_name], _ = fut.result()
                
        # Build quality mask
        bad_pixel_mask = (fmask & (1 << QA_BIT["cloud"])) > 0
        bad_pixel_mask |= (fmask & (1 << QA_BIT["adj_cloud"])) > 0
        bad_pixel_mask |= (fmask & (1 << QA_BIT["cloud shadow"])) > 0
        bad_pixel_mask |= (fmask & (1 << QA_BIT["water"])) > 0
        bad_pixel_mask |= (fmask & (1 << QA_BIT["snowice"])) > 0
        bad_pixel_mask |= (fmask == QA_FILL)

        for data in bands_data.values():
            bad_pixel_mask |= data < 0

        pre_mask_arr = (fmask != QA_FILL).astype(np.uint8)
        post_mask_arr = (~bad_pixel_mask).astype(np.uint8)

        # Calculate SVIs
        red = bands_data["Red"].astype(np.float32) * SR_SCALE
        nir = bands_data["NIR_Narrow"].astype(np.float32) * SR_SCALE
        # green = bands_data["Green"].astype(np.float32) * SR_SCALE
        swir1 = bands_data["SWIR1"].astype(np.float32) * SR_SCALE

        with np.errstate(divide='ignore', invalid='ignore'):
            evi2 = 2.5 * (nir - red) / (nir + 2.4 * red + 1.0)
            ndfsi = (nir - swir1) / (nir + swir1) # Wang et al., 2015: https://doi.org/10.3390/rs71215882 (swir1 == swir2 in eq 1)
            
        evi2[bad_pixel_mask] = np.nan
        ndfsi[bad_pixel_mask] = np.nan

        # Save the final SVI COGs
        parts = scene_id.split(".")
        tile_id = parts[2]
        date_julian = parts[3][:7]
        version = ".".join(parts[4:6]).removeprefix("v")
        scene_date = datetime.strptime(date_julian, "%Y%j")
        scene_year_dir = os.path.join(out_dir, str(scene_date.year))
        
        os.makedirs(scene_year_dir, exist_ok=True)
        out_name_base = f"HLS.{sat_type}.{tile_id}.{date_julian}.{version}."
        out_path = os.path.join(scene_year_dir, out_name_base)

        save_geotiff(f"{out_path}EVI2.tif", evi2.astype(np.float32), profile, nodata=np.nan)
        save_geotiff(f"{out_path}NDFSI.tif", ndfsi.astype(np.float32), profile, nodata=np.nan)
        
        return f"OK    {scene_id}", pre_mask_arr, post_mask_arr, profile

    except Exception as e:
        tb_str = traceback.format_exc()
        formatted_links = "\n  ".join(scene_files)
        error_msg = f"ERROR {scene_id} — {e}\n{tb_str}\n  Failed S3 Links:\n  {formatted_links}"
        
        print(error_msg, file=sys.stderr)
        
        return error_msg, None, None, None


# =============================================================================
# MAIN
# =============================================================================

def process_hls_tile(mgrs_tile, start_date, end_date, output_dir, n_workers=1, limit=None):
    try:
        # s3_creds = get_earthdata_credentials()
        cred_manager = S3CredentialManager()

        # 1. Search and get direct S3 links
        scenes = search_hls_granules(mgrs_tile, start_date, end_date)
        if limit is not None and limit > 0:
            print(f"\nDEBUG MODE: Limiting execution to {limit} scenes out of {len(scenes)} total.")
            scenes = dict(list(scenes.items())[:limit])
            
        print(f"\nProcessing {len(scenes)} scenes directly from S3 using {n_workers} workers...")
        pre_accum = defaultdict(lambda: np.zeros(IMAGE_SIZE, dtype=np.uint16))
        post_accum = defaultdict(lambda: np.zeros(IMAGE_SIZE, dtype=np.uint16))

        reference_profile = None 

        SCENE_TIMEOUT_SECONDS = 10 * 60
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            future_to_scene = {
                executor.submit(process_and_save_scene, sid, sfiles, output_dir, cred_manager): sid
                for sid, sfiles in scenes.items()
            }
            n_done = n_ok = n_skip_err = 0
            
            for future in as_completed(future_to_scene):
                scene_id = future_to_scene[future]
                n_done += 1
                try:
                    status, pre_arr, post_arr, profile = future.result(timeout=SCENE_TIMEOUT_SECONDS)
                    if status.startswith("OK"):
                        n_ok += 1
                        if reference_profile is None:
                            reference_profile = profile
                            
                        if pre_arr is not None and post_arr is not None:
                            date_julian = scene_id.split(".")[3][:7]
                            scene_date = datetime.strptime(date_julian, "%Y%j")
                            pre_accum[scene_date.year] += pre_arr
                            post_accum[scene_date.year] += post_arr
                    else:
                        n_skip_err += 1
                    print(f"[{n_done}/{len(scenes)}] {status}")
                    
                except Exception as e:
                    n_skip_err += 1
                    tb_str = traceback.format_exc()
                    err_msg = f"[{n_done}/{len(scenes)}] FUTURE/TIMEOUT ERROR processing {scene_id}: {e}\n{tb_str}"
                    print(err_msg, file=sys.stderr)

        # --- SAVE ANNUAL STATISTICS ---
        if reference_profile is not None:
            print("\nSaving annual quality statistics...")
            for year, pre in sorted(pre_accum.items()):
                post = post_accum[year]
                qa_dir = os.path.join(output_dir, "annual_stats")
                
                with np.errstate(divide="ignore", invalid="ignore"):
                    viable_pct = np.where(pre > 0, np.round((post / pre) * 100), 0).astype(np.uint8)

                save_geotiff(os.path.join(qa_dir, f"HLS.T{mgrs_tile}.{year}.PreMaskCount.tif"), pre, reference_profile, 65535)
                save_geotiff(os.path.join(qa_dir, f"HLS.T{mgrs_tile}.{year}.PostMaskCount.tif"), post, reference_profile, 65535)
                save_geotiff(os.path.join(qa_dir, f"HLS.T{mgrs_tile}.{year}.ViablePct.tif"), viable_pct, reference_profile, 255)
                print(f"  - Saved stats for {year}. Mean viable pixels: {viable_pct[pre > 0].mean():.1f}%")

        print(f"\nDone — {len(scenes)} scenes processed: {n_ok} saved, {n_skip_err} skipped/failed.")
        logger.info("PROCESSING COMPLETE")

    except Exception as e:
        tb_str = traceback.format_exc()
        logger.error(f"PIPELINE CRITICAL FAILURE:\n{tb_str}")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process HLS data to EVI2 via direct S3 Streaming.")
    parser.add_argument("--mgrs_tile", required=True, help="MGRS tile ID (e.g., 18SUJ).")
    parser.add_argument("--start_date", required=True, help="Start date in YYYY-MM-DD format.")
    parser.add_argument("--end_date", required=True, help="End date in YYYY-MM-DD format.")
    parser.add_argument("--output_dir", required=True, help="Directory to save the final outputs.")
    parser.add_argument("--n_workers", default=1, type=int, help="Number of parallel workers.")
    parser.add_argument("--limit", default=None, type=int, help="Limit number of scenes to process (for debugging).")

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info(f"START S3 STREAMING {args.mgrs_tile} {args.start_date}:{args.end_date}")
    logger.info("=" * 60)

    process_hls_tile(
        mgrs_tile=args.mgrs_tile,
        start_date=args.start_date,
        end_date=args.end_date,
        output_dir=f"{args.output_dir}/{args.mgrs_tile}",
        n_workers=args.n_workers,
        limit=args.limit
    )