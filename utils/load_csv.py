import os
import re
import time
import io
import requests
import pandas as pd
from typing import Optional, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

# -----------------------
# CONFIG BÁSICA
# -----------------------
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/122 Safari/537.36",
    "Accept": "text/csv,application/csv,text/plain,*/*",
    "Accept-Language": "pt-BR,pt;q=0.9,en;q=0.8",
    "Connection": "keep-alive",
}

DEFAULT_PATH_DATASETS = "antt_datasets_fato.csv"

BASE_DIR = "data"
DOWNLOAD_CSV_DIR = os.path.join(BASE_DIR, "download_csv")
EXTRACTION_CSV_DIR = os.path.join(BASE_DIR, "extraction_csv")


# -----------------------
# DIRS
# -----------------------
def ensure_dirs_csv(id_recurso: str) -> Dict[str, str]:
    recurso_download_dir = os.path.join(DOWNLOAD_CSV_DIR, str(id_recurso))
    recurso_extraction_dir = os.path.join(EXTRACTION_CSV_DIR, str(id_recurso))

    os.makedirs(recurso_download_dir, exist_ok=True)
    os.makedirs(recurso_extraction_dir, exist_ok=True)

    return {
        "recurso_download_dir": recurso_download_dir,
        "recurso_extraction_dir": recurso_extraction_dir,
    }


# -----------------------
# HTTP RETRY (thread-safe)
# -----------------------
def _get_bytes_retry_threadsafe(
    url: str,
    headers: dict,
    max_retries: int = 5,
    backoff: float = 1.5,
    timeout: int = 120,
) -> Optional[Tuple[bytes, str]]:
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)

            if 500 <= r.status_code < 600:
                raise requests.HTTPError(f"{r.status_code} Server Error", response=r)

            r.raise_for_status()
            return r.content, (r.headers.get("content-type") or "").lower()

        except Exception:
            time.sleep(backoff ** attempt)

    return None


# -----------------------
# CSV decode + read (robusto)
# -----------------------
def read_csv_bytes_robusto(b: bytes) -> Tuple[pd.DataFrame, str, str]:
    encodings = ["utf-8-sig", "cp1252", "latin1"]
    last_err = None

    for enc in encodings:
        try:
            text = b.decode(enc)
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
            return df, enc, "auto"
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(f"Falha ao ler CSV bytes. Último erro: {last_err}")


# -----------------------
# Download por recurso (CSV) - PARALELO
# -----------------------
def download_csvs_do_recurso_parallel(
    id_recurso: str,
    df_datasets: pd.DataFrame,
    recurso_download_dir: str,
    max_workers: int = 12,
    sleep_each: float = 0.0,
    max_retries: int = 5,
    backoff: float = 1.5,
) -> pd.DataFrame:
    """
    Baixa todos CSVs do id_recurso em paralelo:
      data/download_csv/<id_recurso>/<id_dataset>.csv

    Não baixa se o arquivo já existe e tem tamanho > 0.
    Retorna df_csv (linhas do df_datasets filtradas pra CSV) com colunas de auditoria.
    """

    df = df_datasets.copy()
    df["format"] = df["format"].astype(str).str.lower().str.strip()

    if "dataset_link" not in df.columns:
        raise ValueError("df_datasets não tem a coluna dataset_link (rode a etapa de links).")

    df_csv = df[
        (df["id_recurso"].astype(str) == str(id_recurso)) &
        (df["format"] == "csv") &
        (df["dataset_link"].astype(str).str.strip() != "")
    ].copy()

    if df_csv.empty:
        print(f"[INFO] Nenhum CSV encontrado para id_recurso={id_recurso}")
        return df_csv

    # auditoria
    if "csv_atypical_flags" not in df_csv.columns:
        df_csv["csv_atypical_flags"] = ""
    if "csv_content_type" not in df_csv.columns:
        df_csv["csv_content_type"] = ""
    if "csv_bytes" not in df_csv.columns:
        df_csv["csv_bytes"] = pd.NA

    # prepara tasks (pula existentes)
    tasks = []
    for row in df_csv.itertuples(index=False):
        id_dataset = getattr(row, "id_dataset", None)
        dataset_name = getattr(row, "dataset_name", "")
        dataset_link = getattr(row, "dataset_link", "")

        if not id_dataset:
            id_dataset = re.sub(r"[^a-zA-Z0-9]+", "_", dataset_name)[:80] or "dataset_sem_id"

        out_path = os.path.join(recurso_download_dir, f"{id_dataset}.csv")
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            continue

        tasks.append((str(id_dataset), dataset_name, dataset_link, out_path))

    total = len(df_csv)
    to_download = len(tasks)
    print(f"[DOWNLOAD_CSV] recurso {id_recurso}: total={total} | baixar={to_download} | threads={max_workers}")

    def _worker(t):
        id_dataset, dataset_name, dataset_link, out_path = t

        resp = _get_bytes_retry_threadsafe(
            dataset_link,
            headers=HEADERS,
            max_retries=max_retries,
            backoff=backoff,
            timeout=120,
        )

        if resp is None:
            return id_dataset, "download_failed", "", None

        b, ct = resp

        flags = []
        if "html" in (ct or ""):
            flags.append("content_type_html")

        with open(out_path, "wb") as f:
            f.write(b)

        if sleep_each:
            time.sleep(sleep_each)

        return id_dataset, ("|".join(flags)), ct, len(b)

    futures = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for t in tasks:
            futures.append(ex.submit(_worker, t))

        done = 0
        for fut in as_completed(futures):
            done += 1
            id_dataset, flags, ct, nbytes = fut.result()

            m = df_csv["id_dataset"].astype(str) == str(id_dataset)

            if flags:
                df_csv.loc[m, "csv_atypical_flags"] = flags
            if ct:
                df_csv.loc[m, "csv_content_type"] = ct
            if nbytes is not None:
                df_csv.loc[m, "csv_bytes"] = nbytes

            if done % 10 == 0 or done == to_download:
                print(f"  progresso: {done}/{to_download}")

    return df_csv


# -----------------------
# Build dataframe por recurso (concat/union)
# -----------------------
def build_dataframe_recurso_from_downloaded_csvs(
    id_recurso: str,
    df_csv: pd.DataFrame,
    recurso_download_dir: str
) -> pd.DataFrame:
    """
    Lê todos os <id_dataset>.csv baixados e concatena com union de colunas.
    Adiciona colunas de rastreio: id_recurso, id_dataset, dataset_name, dataset_link.
    """
    dfs = []

    info_map = {
        str(r.id_dataset): {
            "dataset_name": str(r.dataset_name),
            "dataset_link": str(r.dataset_link),
            "csv_atypical_flags": getattr(r, "csv_atypical_flags", ""),
        }
        for r in df_csv.itertuples()
    }

    ids = df_csv["id_dataset"].astype(str).tolist()
    total = len(ids)

    for i, id_dataset in enumerate(ids, 1):
        csv_path = os.path.join(recurso_download_dir, f"{id_dataset}.csv")
        if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
            print(f"  [WARN] arquivo ausente/vazio: {csv_path}")
            continue

        try:
            b = open(csv_path, "rb").read()
            df_part, enc_used, sep_used = read_csv_bytes_robusto(b)

            info = info_map.get(id_dataset, {})

            # ---- METADADOS (colunas imputadas) ----
            df_part.insert(0, "id_recurso", id_recurso)
            df_part.insert(1, "id_dataset", id_dataset)
            df_part.insert(2, "dataset_name", info.get("dataset_name", ""))
            df_part.insert(3, "dataset_link", info.get("dataset_link", ""))
            df_part.insert(4, "csv_encoding_used", enc_used)
            df_part.insert(5, "csv_sep_used", sep_used)
            df_part.insert(6, "csv_atypical_flags", info.get("csv_atypical_flags", ""))

            dfs.append(df_part)

        except Exception as e:
            print(f"  [ERRO CSV] ({i}/{total}) {id_dataset} -> {e}")
            continue

    if not dfs:
        return pd.DataFrame()

    return pd.concat(dfs, ignore_index=True, sort=False)


def salvar_extraction_csv_por_recurso(id_recurso: str, df_out: pd.DataFrame, recurso_extraction_dir: str) -> str:
    out_path = os.path.join(recurso_extraction_dir, f"{id_recurso}.csv")
    df_out.to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path


# -----------------------
# ORQUESTRADOR (principal)
# -----------------------
def processar_recurso_csv_minimo(
    id_recurso: str,
    path_datasets: str = DEFAULT_PATH_DATASETS,
    max_workers: int = 12,
) -> pd.DataFrame:
    """
    1) Lê antt_datasets_fato.csv
    2) Filtra CSVs do id_recurso (precisa dataset_link preenchido)
    3) Baixa CSVs em data/download_csv/<id_recurso>/<id_dataset>.csv (só se não existir) - paralelo
    4) Lê e concatena com union (colunas diferentes -> NaN)
    5) Salva em data/extraction_csv/<id_recurso>/<id_recurso>.csv
    """
    dirs = ensure_dirs_csv(id_recurso)
    df_datasets = pd.read_csv(path_datasets)

    df_csv = download_csvs_do_recurso_parallel(
        id_recurso=id_recurso,
        df_datasets=df_datasets,
        recurso_download_dir=dirs["recurso_download_dir"],
        max_workers=max_workers,
    )

    if df_csv.empty:
        print("[INFO] Nada para processar (sem CSV).")
        return pd.DataFrame()

    df_out = build_dataframe_recurso_from_downloaded_csvs(
        id_recurso=id_recurso,
        df_csv=df_csv,
        recurso_download_dir=dirs["recurso_download_dir"],
    )

    if df_out.empty:
        print("[WARN] Nenhum CSV foi lido/concatenado com sucesso.")
        return df_out

    out_csv = salvar_extraction_csv_por_recurso(
        id_recurso=id_recurso,
        df_out=df_out,
        recurso_extraction_dir=dirs["recurso_extraction_dir"],
    )

    print(f"[OK] Extraction CSV salvo em: {out_csv}")
    print(f"[OK] Linhas: {len(df_out)} | Colunas: {len(df_out.columns)}")

    return df_out