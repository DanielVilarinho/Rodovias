import os
import re
import json
import time
import requests
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
import unicodedata

# -----------------------
# CONFIG BÁSICA
# -----------------------
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/122 Safari/537.36",
    "Accept": "application/json,text/plain,*/*",
    "Accept-Language": "pt-BR,pt;q=0.9,en;q=0.8",
    "Connection": "keep-alive",
}

session = requests.Session()
session.headers.update(HEADERS)

DEFAULT_PATH_DATASETS = "antt_datasets_fato.csv"
DEFAULT_PATH_DIC = "antt_dicionarios_campos.csv"


# -----------------------
# DIRS / PATHS
# -----------------------
def ensure_project_dirs(base_dir: str = "data") -> Dict[str, str]:
    data_dir = base_dir
    download_dir = os.path.join(base_dir, "download")
    extraction_dir = os.path.join(base_dir, "extraction")

    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(download_dir, exist_ok=True)
    os.makedirs(extraction_dir, exist_ok=True)

    return {
        "data_dir": data_dir,
        "download_dir": download_dir,
        "extraction_dir": extraction_dir,
    }


def ensure_recurso_dirs(id_recurso: str, base_dir: str = "data") -> Dict[str, str]:
    dirs = ensure_project_dirs(base_dir)
    recurso_download_dir = os.path.join(dirs["download_dir"], str(id_recurso))
    recurso_extraction_dir = os.path.join(dirs["extraction_dir"], str(id_recurso))

    os.makedirs(recurso_download_dir, exist_ok=True)
    os.makedirs(recurso_extraction_dir, exist_ok=True)

    return {
        **dirs,
        "recurso_download_dir": recurso_download_dir,
        "recurso_extraction_dir": recurso_extraction_dir,
    }


# -----------------------
# NORMALIZAÇÃO + MATCH POR TOKENS (SOLUÇÃO 1 + FUZZY CONSERVADOR)
# -----------------------
def norm_key(s: Any) -> str:
    """
    Normalização forte para match:
    - remove acento
    - lower
    - remove tudo que não é alfanumérico
    """
    s = str(s or "")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def split_tokens(s: Any) -> List[str]:
    """
    Quebra em tokens usando:
      - snake_case / kebab-case / espaços
      - camelCase
    Remove stopwords simples (de/da/do/das/dos/e/a/o).
    """
    s = str(s or "").strip()

    # separa camelCase: "tipoDePista" -> "tipo De Pista"
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)

    # separadores comuns
    s = re.sub(r"[_\-\./]+", " ", s)

    # remove acentos
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))

    s = s.lower()
    tokens = [t for t in re.split(r"\s+", s) if t]

    STOP = {"de", "da", "do", "das", "dos", "e", "a", "o"}
    tokens = [t for t in tokens if t not in STOP]

    return tokens


def token_set(s: Any) -> set:
    return set(split_tokens(s))


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def build_norm_maps(campos: List[str], keys_exemplo: List[str]) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """
    Retorna:
      - campo_to_norm: {campo_original: norm}
      - norm_to_campo: {norm: campo_original}  (só quando norm é único entre os campos)
      - norm_to_key:   {norm: key_original_do_json} (só quando norm é único entre as keys)
    """
    campo_to_norm: Dict[str, str] = {c: norm_key(c) for c in campos}

    tmp: Dict[str, List[str]] = {}
    for c, n in campo_to_norm.items():
        tmp.setdefault(n, []).append(c)
    norm_to_campo: Dict[str, str] = {n: cs[0] for n, cs in tmp.items() if len(cs) == 1}

    key_to_norm = {k: norm_key(k) for k in keys_exemplo}
    tmp2: Dict[str, List[str]] = {}
    for k, n in key_to_norm.items():
        tmp2.setdefault(n, []).append(k)
    norm_to_key: Dict[str, str] = {n: ks[0] for n, ks in tmp2.items() if len(ks) == 1}

    return campo_to_norm, norm_to_campo, norm_to_key


# -----------------------
# JSON PARSE ROBUSTO
# -----------------------
def _parse_jsons_em_sequencia(text: str) -> List[Any]:
    text = (text or "").lstrip()
    dec = json.JSONDecoder()
    objs: List[Any] = []

    i = 0
    n = len(text)

    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break

        obj, j = dec.raw_decode(text, i)
        objs.append(obj)
        i = j

    return objs


def _first_list_anywhere(x: Any) -> Optional[List[Any]]:
    if isinstance(x, list):
        return x
    if isinstance(x, dict):
        for v in x.values():
            r = _first_list_anywhere(v)
            if isinstance(r, list):
                return r
    return None


def _choose_best_payload(objs: List[Any]) -> Any:
    if not objs:
        return None

    best = None
    best_score = -1

    for o in objs:
        lst = _first_list_anywhere(o)
        if isinstance(lst, list):
            bonus = 1000000 if (len(lst) == 0 or isinstance(lst[0], dict)) else 0
            score = bonus + len(lst)
            if score > best_score:
                best = o
                best_score = score

    if best is not None:
        return best

    for o in objs:
        if isinstance(o, list):
            return o

    return objs[-1]


def parse_json_tolerante(text: str) -> Tuple[Any, int, str]:
    text = (text or "").lstrip()

    try:
        payload = json.loads(text)
        return payload, 1, "ok"
    except json.JSONDecodeError:
        objs = _parse_jsons_em_sequencia(text)
        payload = _choose_best_payload(objs)
        if len(objs) > 1:
            return payload, len(objs), "concat_jsons"
        return payload, len(objs), "parsed_with_fallback"


def get_json_from_url_retry(
    url: str,
    max_retries: int = 5,
    backoff: float = 1.5,
    timeout: int = 120
) -> Optional[Tuple[Any, int, str, str]]:

    last_exc = None
    for attempt in range(1, max_retries + 1):
        try:
            r = session.get(url, timeout=timeout)

            if 500 <= r.status_code < 600:
                raise requests.HTTPError(f"{r.status_code} Server Error", response=r)

            r.raise_for_status()

            content_type = (r.headers.get("content-type") or "").lower()
            html_like = ("html" in content_type)

            payload, n_objs, parse_status = parse_json_tolerante(r.text)

            flags = []
            if html_like:
                flags.append("content_type_html")
            if parse_status == "concat_jsons":
                flags.append("concat_jsons")
            elif parse_status != "ok":
                flags.append("parse_fallback")

            atypical_flags = "|".join(flags) if flags else ""

            return payload, n_objs, parse_status, atypical_flags

        except Exception as e:
            last_exc = e
            wait = backoff ** attempt
            print(f"  [WARN] GET JSON falhou ({attempt}/{max_retries}) -> {url} | {e} | retry em {wait:.1f}s")
            time.sleep(wait)

    print(f"  [ERRO] GET JSON falhou definitivo: {url} | último erro: {last_exc}")
    return None


def read_json_file_tolerante(path: str) -> Tuple[Any, int, str]:
    with open(path, "r", encoding="utf-8") as f:
        payload, n_objs, status = parse_json_tolerante(f.read())
        return payload, n_objs, status


def choose_records_list(payload: Any) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(payload, dict) or not payload:
        return None

    for key in ["records", "result", "data", "items", "quantidade-possiveis-infratores"]:
        v = payload.get(key)
        if key == "result" and isinstance(v, dict):
            lst = _first_list_anywhere(v)
            if isinstance(lst, list) and (len(lst) == 0 or isinstance(lst[0], dict)):
                return lst

        if isinstance(v, list) and (len(v) == 0 or isinstance(v[0], dict)):
            return v

    for _, v in payload.items():
        if isinstance(v, list) and (len(v) == 0 or isinstance(v[0], dict)):
            return v

    lst = _first_list_anywhere(payload)
    if isinstance(lst, list):
        dicts = [x for x in lst if isinstance(x, dict)]
        if dicts:
            return dicts
        if len(lst) == 0:
            return lst

    for _, v in payload.items():
        if isinstance(v, list):
            dicts = [x for x in v if isinstance(x, dict)]
            if dicts:
                return dicts

    return None


# -----------------------
# DICIONÁRIO -> COLUNAS
# -----------------------
def get_campos_por_recurso(df_dic: pd.DataFrame, id_recurso: str) -> List[str]:
    df_f = df_dic[df_dic["id_recurso"] == id_recurso].copy()

    if df_f.empty:
        return []

    campos = (
        df_f["Campo"]
        .astype(str)
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .drop_duplicates()
        .tolist()
    )

    return campos


# -----------------------
# DOWNLOAD POR RECURSO
# -----------------------
def download_jsons_do_recurso(
    id_recurso: str,
    df_datasets: pd.DataFrame,
    recurso_download_dir: str,
    sleep_each: float = 0.2
) -> pd.DataFrame:

    df = df_datasets.copy()
    df["format"] = df["format"].astype(str).str.lower().str.strip()

    if "dataset_link" not in df.columns:
        raise ValueError("df_datasets não tem a coluna dataset_link.")

    if "json_objects_count" not in df.columns:
        df["json_objects_count"] = pd.NA
    if "json_parse_status" not in df.columns:
        df["json_parse_status"] = ""
    if "json_atypical_flags" not in df.columns:
        df["json_atypical_flags"] = ""

    df_json = df[
        (df["id_recurso"] == id_recurso) &
        (df["format"] == "json") &
        (df["dataset_link"].astype(str).str.strip() != "")
    ].copy()

    if df_json.empty:
        print(f"[INFO] Nenhum JSON encontrado para id_recurso={id_recurso}")
        return df_json

    total = len(df_json)
    print(f"[DOWNLOAD] JSONs do recurso {id_recurso}: {total}")

    for i, row in enumerate(df_json.itertuples(index=False), 1):

        id_dataset = getattr(row, "id_dataset", None)
        dataset_name = getattr(row, "dataset_name", "")
        dataset_link = getattr(row, "dataset_link", "")

        if not id_dataset:
            id_dataset = re.sub(r"[^a-zA-Z0-9]+", "_", dataset_name)[:80] or f"dataset_{i}"

        out_path = os.path.join(recurso_download_dir, f"{id_dataset}.json")

        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            print(f"  [{i}/{total}] (skip) já existe: {out_path}")
            try:
                payload, n_objs, parse_status = read_json_file_tolerante(out_path)
                df_json.loc[df_json["id_dataset"].astype(str) == str(id_dataset), "json_objects_count"] = n_objs
                df_json.loc[df_json["id_dataset"].astype(str) == str(id_dataset), "json_parse_status"] = parse_status
                if parse_status != "ok":
                    df_json.loc[df_json["id_dataset"].astype(str) == str(id_dataset), "json_atypical_flags"] = (
                        "local_parse_non_ok"
                    )
            except Exception:
                pass
            continue

        print(f"  [{i}/{total}] baixando: {dataset_name}")

        parsed = get_json_from_url_retry(dataset_link)

        if parsed is None:
            print(f"    [WARN] falhou download: {dataset_link}")
            df_json.loc[df_json["id_dataset"].astype(str) == str(id_dataset), "json_atypical_flags"] = "download_failed"
            continue

        payload, n_objs, parse_status, atypical_flags = parsed
        df_json.loc[df_json["id_dataset"].astype(str) == str(id_dataset), "json_objects_count"] = n_objs
        df_json.loc[df_json["id_dataset"].astype(str) == str(id_dataset), "json_parse_status"] = parse_status
        df_json.loc[df_json["id_dataset"].astype(str) == str(id_dataset), "json_atypical_flags"] = atypical_flags

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

        time.sleep(sleep_each)

    return df_json


# -----------------------
# EXTRAÇÃO / CONCAT
# -----------------------
def build_dataframe_recurso_from_downloaded_json(
    id_recurso: str,
    df_json: pd.DataFrame,
    campos: List[str],
    recurso_download_dir: str,
) -> pd.DataFrame:
    """
    Match em 3 camadas (não quebra o que já funcionava):
      1) exato por lower (igual ao seu original)
      2) normalização forte 1:1 (sem colisões entre campos e sem colisões entre keys)
      3) fuzzy por tokens (conservador, só se 1 e 2 falharem) para casos tipo_de_pista vs tipo_pista
         - marca json_atypical_flags com "fuzzy_field_match"
    """
    all_rows = []

    info_map = {
        str(r.id_dataset): {
            "dataset_name": str(r.dataset_name),
            "dataset_link": str(r.dataset_link) if "dataset_link" in df_json.columns else None,
            "json_objects_count": getattr(r, "json_objects_count", None),
            "json_parse_status": getattr(r, "json_parse_status", ""),
            "json_atypical_flags": getattr(r, "json_atypical_flags", ""),
        }
        for r in df_json.itertuples()
    }

    ids = df_json["id_dataset"].astype(str).tolist()

    for id_dataset in ids:

        json_path = os.path.join(recurso_download_dir, f"{id_dataset}.json")

        if not os.path.exists(json_path) or os.path.getsize(json_path) == 0:
            continue

        payload, n_objs_file, parse_status_file = read_json_file_tolerante(json_path)
        records = choose_records_list(payload)

        if records is None:
            print(f"  [WARN] Não achei lista de registros em {json_path}")
            continue

        info = info_map.get(id_dataset, {})
        dataset_name = info.get("dataset_name", "")
        dataset_link = info.get("dataset_link", None)

        json_objects_count = info.get("json_objects_count", None)
        if json_objects_count is None or (isinstance(json_objects_count, float) and pd.isna(json_objects_count)):
            json_objects_count = n_objs_file

        json_parse_status = info.get("json_parse_status", "") or parse_status_file
        json_atypical_flags_base = info.get("json_atypical_flags", "") or ""
        if (json_parse_status and json_parse_status != "ok") and not json_atypical_flags_base:
            json_atypical_flags_base = "parse_non_ok"

        # keys do primeiro registro dict (amostra)
        sample_keys = []
        for rec in records:
            if isinstance(rec, dict):
                sample_keys = list(rec.keys())
                break

        # mapas 1:1 de normalização (evita colisão)
        campo_to_norm, norm_to_campo, norm_to_key = build_norm_maps(campos, sample_keys)

        # tokens pré-calculados (para fuzzy)
        campo_tokens = {c: token_set(c) for c in campos}
        key_tokens = {k: token_set(k) for k in sample_keys}

        # match exato por lower (comportamento original)
        campos_lower = [(c, str(c).lower()) for c in campos]

        for rec in records:
            if not isinstance(rec, dict):
                continue

            out = {
                "id_recurso": id_recurso,
                "id_dataset": id_dataset,
                "dataset_name": dataset_name,
                "dataset_link": dataset_link,
                "json_objects_count": json_objects_count,
                "json_parse_status": json_parse_status,
                "json_atypical_flags": json_atypical_flags_base,
            }

            rec_lower = {str(k).lower(): v for k, v in rec.items()}

            # rec_norm só guarda norms que são únicos nas keys (norm_to_key)
            rec_norm: Dict[str, Any] = {}
            for k in rec.keys():
                nk = norm_key(k)
                if norm_to_key.get(nk) == k:
                    rec_norm[nk] = rec.get(k)

            for c_original, c_low in campos_lower:
                # 1) exato (original)
                val = rec_lower.get(c_low, None)

                # 2) normalização forte 1:1
                if val is None:
                    n = campo_to_norm.get(c_original, "")
                    if n and (norm_to_campo.get(n) == c_original) and (n in rec_norm):
                        val = rec_norm.get(n, None)

                # 3) fuzzy por tokens (conservador)
                if val is None:
                    ct = campo_tokens.get(c_original, set())
                    if ct:
                        best_key = None
                        best_score = 0.0
                        second_best = 0.0

                        for k in sample_keys:
                            kt = key_tokens.get(k, set())
                            if not kt:
                                continue

                            score = jaccard(ct, kt)

                            # bônus leve se um conjunto é subconjunto do outro
                            if ct.issubset(kt) or kt.issubset(ct):
                                score += 0.15

                            if score > best_score:
                                second_best = best_score
                                best_score = score
                                best_key = k
                            elif score > second_best:
                                second_best = score

                        # aceita só se for bem parecido e único
                        if best_key is not None and best_score >= 0.80 and (best_score - second_best) >= 0.10:
                            val = rec.get(best_key, None)

                            # marca caso atípico
                            if isinstance(out.get("json_atypical_flags"), str):
                                if out["json_atypical_flags"].strip():
                                    out["json_atypical_flags"] += "|fuzzy_field_match"
                                else:
                                    out["json_atypical_flags"] = "fuzzy_field_match"

                out[c_original] = val

            all_rows.append(out)

    return pd.DataFrame(all_rows)


def salvar_extraction_csv_por_recurso(
    id_recurso: str,
    df_out: pd.DataFrame,
    recurso_extraction_dir: str
) -> str:
    out_path = os.path.join(recurso_extraction_dir, f"{id_recurso}.csv")
    df_out.to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path


# -----------------------
# ORQUESTRADOR
# -----------------------
def processar_recurso_json_minimo(
    id_recurso: str,
    path_datasets: str = DEFAULT_PATH_DATASETS,
    path_dicionarios: str = DEFAULT_PATH_DIC,
    base_dir: str = "data",
) -> pd.DataFrame:

    dirs = ensure_recurso_dirs(id_recurso, base_dir=base_dir)

    df_datasets = pd.read_csv(path_datasets)
    df_dic = pd.read_csv(path_dicionarios)

    campos = get_campos_por_recurso(df_dic, id_recurso)

    if not campos:
        print(f"[WARN] Sem dicionário para id_recurso={id_recurso}")

    df_json = download_jsons_do_recurso(
        id_recurso=id_recurso,
        df_datasets=df_datasets,
        recurso_download_dir=dirs["recurso_download_dir"],
    )

    if df_json.empty:
        print("[INFO] Nada para processar (sem JSON).")
        return pd.DataFrame()

    df_out = build_dataframe_recurso_from_downloaded_json(
        id_recurso=id_recurso,
        df_json=df_json,
        campos=campos,
        recurso_download_dir=dirs["recurso_download_dir"],
    )

    out_csv = salvar_extraction_csv_por_recurso(
        id_recurso=id_recurso,
        df_out=df_out,
        recurso_extraction_dir=dirs["recurso_extraction_dir"],
    )

    print(f"[OK] Extraction CSV salvo em: {out_csv}")
    print(f"[OK] Linhas: {len(df_out)} | Colunas: {len(df_out.columns)}")

    return df_out