"""
src/build_label_map.py
CESNET-TLS22 servis haritasini okur veya indirir.
183 sinif indeksinin tamamini kapsayan artifacts/label_map.json dosyasini olusturur.
"""

import os
import sys
import json
import yaml
import urllib.request
import pandas as pd


def build_label_map(config_path: str = "config.yaml") -> None:
    """
    artifacts/label_map.json haritasini olusturur.
    """
    os.makedirs("artifacts", exist_ok=True)

    # 1. Konfigürasyonu ve meta veriyi oku
    dataset_dir = "data/CESNET-TLS22"
    processed_dir = "results/processed"

    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
            dataset_dir = config.get("data", {}).get("dataset_dir", dataset_dir)
            processed_dir = config.get("preprocessing", {}).get("processed_dir", processed_dir)

    meta_path = os.path.join(processed_dir, "meta.json")
    if not os.path.exists(meta_path):
        print(f"Hata: {meta_path} bulunamadi!")
        return

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # 2. servicemap.csv dosyasini arastir
    servicemap_path = None
    search_dirs = [dataset_dir, "data", ".", sys.prefix]

    for d in search_dirs:
        if os.path.exists(d):
            for root, _, files in os.walk(d):
                if "servicemap.csv" in files:
                    servicemap_path = os.path.join(root, "servicemap.csv")
                    break
        if servicemap_path:
            break

    # 3. Yerelde bulunamazsa Zenodo deposundan otomatik indir
    if not servicemap_path or not os.path.exists(servicemap_path):
        target_csv = os.path.join(dataset_dir, "servicemap.csv")
        url = "https://zenodo.org/records/10610895/files/servicemap.csv?download=1"
        print(f"Servis haritasi yerelde bulunamadi. Indiriliyor: {url}")
        try:
            os.makedirs(os.path.dirname(target_csv), exist_ok=True)
            urllib.request.urlretrieve(url, target_csv)
            servicemap_path = target_csv
            print(f"Servis haritasi basariyla indirildi: {servicemap_path}")
        except Exception as e:
            print(f"Servis haritasi indirilemedi ({e}). Varsayilan isimler kullanilacak.")

    code_to_meta = {}
    if servicemap_path and os.path.exists(servicemap_path):
        print(f"Servis haritasi okunuyor: {servicemap_path}")
        df_map = pd.read_csv(servicemap_path)

        app_col = next((c for c in df_map.columns if c.lower() in ["app", "app_code", "service_code"]), df_map.columns[0])
        name_col = next((c for c in df_map.columns if c.lower() in ["app_name", "service_name", "name", "app"]), None)
        cat_col = next((c for c in df_map.columns if c.lower() in ["category", "category_name", "group"]), None)

        for _, row in df_map.iterrows():
            try:
                raw_app = row[app_col]
                if pd.isna(raw_app):
                    continue
                app_code = int(float(raw_app))
                service_name = str(row[name_col]) if name_col and not pd.isna(row[name_col]) else f"Service_{app_code}"
                category_name = str(row[cat_col]) if cat_col and not pd.isna(row[cat_col]) else "Unknown"

                code_to_meta[app_code] = {
                    "app_code": app_code,
                    "service_name": service_name,
                    "category_name": category_name,
                }
            except Exception:
                continue

    # 4. meta.json icindeki 183 sinif indeksini haritala
    categories = meta["categories"]  # 183 sinif kodu
    label_map = {}

    for idx, raw_code in enumerate(categories):
        app_code = int(float(raw_code))
        info = code_to_meta.get(
            app_code,
            {
                "app_code": app_code,
                "service_name": f"Service_{app_code}",
                "category_name": "Unknown",
            },
        )
        label_map[str(idx)] = info

    out_path = "artifacts/label_map.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)

    print(f"✅ {out_path} basariyla olusturuldu! Toplam {len(label_map)} sinif haritalandi.")


if __name__ == "__main__":
    build_label_map()