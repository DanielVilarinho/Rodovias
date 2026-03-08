"""
Scraping ANTT (Rodovias) - pipeline completo (local)

ETAPAS
1) df_recursos (dimensão): lista datasets do grupo /group/rodovias?page=1..3
2) df_datasets (fato): para cada recurso_url, lista resources (ul.resource-list)
   - agora tem PK id_dataset (hash do dataset_url)
   - mantém FK id_recurso para ligar na dimensão df_recursos
   - mantém resource_id (data-id do CKAN) sem confundir com id_dataset
3) atualizar dataset_link (incremental): para cada dataset_url, pega a URL final (a.resource-url-analytics)
4) df_dicionarios (metadados): para PDFs (dicionário de dados), extrai tabela Campo|Tipo|Formato|Descrição via Camelot

REEXECUÇÃO INTELIGENTE
- Se o CSV de uma etapa já existir, o script carrega e pula a etapa (a menos que você force).
"""

import os
import re
import time
import hashlib
import tempfile
import requests
import pandas as pd
from bs4 import BeautifulSoup
from urllib.parse import urljoin

# =========================
# CONFIG
# =========================
BASE = "https://dados.antt.gov.br"
PAGES = [1, 2, 3]

OUT_REC = "antt_recursos_dim.csv"
OUT_FATO = "antt_datasets_fato.csv"
OUT_DIC = "antt_dicionarios_campos.csv"

# Flags para forçar reprocessamento
FORCE_REC = False
FORCE_FATO = False
FORCE_LINKS = False
FORCE_DIC = False

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/122 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "pt-BR,pt;q=0.9,en;q=0.8",
    "Connection": "keep-alive",
}

session = requests.Session()
session.headers.update(HEADERS)

# =========================
# RETRY HELPERS
# =========================
def _get_soup(url: str, max_retries: int = 5, backoff: float = 1.5) -> BeautifulSoup | None:
    last_exc = None
    for attempt in range(1, max_retries + 1):
        try:
            r = session.get(url, timeout=60)

            # retry em 5xx
            if 500 <= r.status_code < 600:
                raise requests.HTTPError(f"{r.status_code} Server Error", response=r)

            r.raise_for_status()
            return BeautifulSoup(r.text, "html.parser")

        except Exception as e:
            last_exc = e
            wait = backoff ** attempt
            print(f"  [WARN] Falha ({attempt}/{max_retries}) em {url} -> {e}. Retry em {wait:.1f}s")
            time.sleep(wait)

    print(f"  [ERRO] Não consegui acessar {url} após {max_retries} tentativas. Último erro: {last_exc}")
    return None


def _get_bytes_retry(url: str, max_retries: int = 5, backoff: float = 1.5) -> bytes | None:
    last_exc = None
    for attempt in range(1, max_retries + 1):
        try:
            r = session.get(url, timeout=120)

            # retry em 5xx
            if 500 <= r.status_code < 600:
                raise requests.HTTPError(f"{r.status_code} Server Error", response=r)

            r.raise_for_status()
            return r.content

        except Exception as e:
            last_exc = e
            wait = backoff ** attempt
            print(f"  [WARN] Download falhou ({attempt}/{max_retries}) -> {url} | {e} | retry em {wait:.1f}s")
            time.sleep(wait)

    print(f"  [ERRO] Download falhou definitivo: {url} | último erro: {last_exc}")
    return None


# =========================
# IDS / UTILS
# =========================
def _make_id_recurso(resource_page_url: str) -> str:
    return hashlib.md5(resource_page_url.encode("utf-8")).hexdigest()

def _make_id_dataset(dataset_url: str) -> str:
    return hashlib.md5(dataset_url.encode("utf-8")).hexdigest()


# =========================
# ETAPA 1: df_recursos (dimensão)
# =========================
def scrape_df_recursos() -> pd.DataFrame:
    rows = []
    seen = set()

    for page in PAGES:
        url = f"{BASE}/group/rodovias?page={page}"
        print(f"[recursos] Página {page}: {url}")

        soup = _get_soup(url)
        if soup is None:
            continue

        items = soup.select("div.module-content ul.dataset-list li.dataset-item")
        print(f"  itens: {len(items)}")

        for item in items:
            a = item.select_one("h3.dataset-heading a")
            if not a:
                continue

            href = (a.get("href") or "").strip()
            recurso_url = urljoin(BASE, href) if href else ""
            if not recurso_url or recurso_url in seen:
                continue

            name = a.get_text(strip=True)

            desc_el = item.select_one("div.dataset-content > div")
            description = desc_el.get_text(strip=True) if desc_el else ""

            formats = {
                (x.get("data-format", "") or "").strip().lower()
                for x in item.select("ul.dataset-resources a[data-format]")
            }
            formats.discard("")

            id_recurso = _make_id_recurso(recurso_url)

            rows.append({
                "id_recurso": id_recurso,
                "recurso_name": name,
                "recurso_description": description,
                "recurso_url": recurso_url,
                "has_pdf": "pdf" in formats,
                "has_csv": "csv" in formats,
                "has_json": "json" in formats,
            })

            seen.add(recurso_url)

        time.sleep(0.8)

    return pd.DataFrame(rows)


# =========================
# ETAPA 2: df_datasets (fato)
# =========================
def scrape_df_datasets(df_recursos: pd.DataFrame) -> pd.DataFrame:
    fact_rows = []

    for i, row in df_recursos.iterrows():
        id_recurso = row["id_recurso"]
        recurso_url = row["recurso_url"]

        print(f"[datasets] ({i+1}/{len(df_recursos)}) recurso: {recurso_url}")

        soup = _get_soup(recurso_url)
        if soup is None:
            continue

        resource_items = soup.select("ul.resource-list li.resource-item")
        print(f"  resource-items: {len(resource_items)}")

        for li in resource_items:
            resource_id = li.get("data-id")

            a = li.select_one("a.heading")
            if not a:
                continue

            dataset_name = ((a.get("title") or "") or a.get_text(" ", strip=True)).strip()

            href = (a.get("href") or "").strip()
            dataset_url = urljoin(BASE, href) if href else ""

            if not dataset_url:
                continue

            id_dataset = _make_id_dataset(dataset_url)

            span = li.select_one("a.heading span.format-label")
            fmt = ""
            if span:
                fmt = (span.get("data-format") or span.get_text(strip=True) or "").strip().lower()

            desc_el = li.select_one("p.description")
            description = desc_el.get_text(" ", strip=True) if desc_el else ""

            fact_rows.append({
                "id_dataset": id_dataset,      # PK fato
                "id_recurso": id_recurso,      # FK dimensão
                "resource_id": resource_id,    # ID CKAN do resource-item
                "dataset_name": dataset_name.replace("\n", " ").strip(),
                "dataset_url": dataset_url,
                "format": fmt,
                "description": description,
            })

        time.sleep(0.6)

    return pd.DataFrame(fact_rows)


# =========================
# ETAPA 3: atualizar dataset_link (incremental)
# =========================
def atualizar_dataset_links(
    df_datasets: pd.DataFrame,
    max_retries: int = 5,
    backoff: float = 1.5,
    sleep_each: float = 0.25
) -> pd.DataFrame:
    if "dataset_link" not in df_datasets.columns:
        df_datasets["dataset_link"] = ""

    total = len(df_datasets)

    for i, row in df_datasets.iterrows():
        # já tem link
        if isinstance(row.get("dataset_link"), str) and row["dataset_link"].strip():
            continue

        dataset_url = row.get("dataset_url")
        if not isinstance(dataset_url, str) or not dataset_url.strip():
            continue

        print(f"[links] ({i+1}/{total}) Buscando link final: {dataset_url}")

        soup = _get_soup(dataset_url, max_retries=max_retries, backoff=backoff)
        if soup is None:
            continue

        a = soup.select_one("a.resource-url-analytics[href]")
        if a:
            df_datasets.at[i, "dataset_link"] = (a.get("href") or "").strip()

        time.sleep(sleep_each)

    return df_datasets


# =========================
# ETAPA 4: extrair dicionário de dados (PDF -> tabela)
#   - cache local: data/dict/<id_recurso>/<id_dataset>.pdf
#   - baixa somente se o PDF não existir
#   - no final concatena tudo e gera OUT_DIC
# =========================
import pdfplumber

DICT_BASE_DIR = os.path.join("data", "dict")

def _ensure_dict_dirs(id_recurso: str) -> str:
    d = os.path.join(DICT_BASE_DIR, str(id_recurso))
    os.makedirs(d, exist_ok=True)
    return d

def _get_pdf_cache_path(id_recurso: str, id_dataset: str) -> str:
    d = _ensure_dict_dirs(id_recurso)
    return os.path.join(d, f"{id_dataset}.pdf")

def _download_pdf_if_missing(id_recurso: str, id_dataset: str, url_pdf: str,
                             max_retries: int = 5, backoff: float = 1.5) -> str | None:
    pdf_path = _get_pdf_cache_path(id_recurso, id_dataset)

    if os.path.exists(pdf_path) and os.path.getsize(pdf_path) > 0:
        return pdf_path

    pdf_bytes = _get_bytes_retry(url_pdf, max_retries=max_retries, backoff=backoff)
    if not pdf_bytes:
        return None

    with open(pdf_path, "wb") as f:
        f.write(pdf_bytes)

    return pdf_path


def extrair_dicionario_pdf(pdf_path: str) -> pd.DataFrame:
    """
    Versão melhorada:
    - suporta Campo com espaço (ex.: "km_m inicial", "km_m final")
    - cabeçalho só na 1ª página e continuação sem cabeçalho
    - descrições quebradas em múltiplas linhas
    - normaliza Campo com espaços -> underscore (snake_case)
    """

    # ---------------- EXTRAÇÃO TEXTO ----------------
    lines = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            txt = page.extract_text() or ""
            lines.extend([l.strip() for l in txt.splitlines() if l.strip()])

    # ---------------- ACHAR INÍCIO (CABEÇALHO) ----------------
    start_idx = None
    for i, l in enumerate(lines):
        if re.search(r"\bCampo\b.*\bTipo\b.*\bFormato\b.*\bDescrição\b", l, flags=re.IGNORECASE):
            start_idx = i + 1
            break
    if start_idx is None:
        raise ValueError("Não achei o cabeçalho 'Campo Tipo Formato Descrição' no PDF.")

    # ---------------- PARSER ----------------
    TIPOS_VALIDOS = {
        "texto",
        "numérico",
        "numerico",
        "data",
        "texto/numérico",
        "texto/numerico",
    }

    def _find_tipo_index(parts: list[str]) -> int | None:
        for idx, p in enumerate(parts):
            if p.lower() in TIPOS_VALIDOS:
                return idx
        return None

    rows = []
    current = None

    for l in lines[start_idx:]:
        low = l.lower().strip()

        # ignora “títulos” comuns
        if low.startswith("dicionário de dados") or low.startswith("dicionario de dados"):
            continue

        parts = l.split()
        tipo_idx = _find_tipo_index(parts)

        # começa um novo registro se achou um tipo válido em algum lugar da linha
        if tipo_idx is not None and tipo_idx > 0:
            if current:
                rows.append(current)

            campo_raw = " ".join(parts[:tipo_idx]).strip()
            tipo = parts[tipo_idx].strip()
            rest = parts[tipo_idx + 1 :]

            # normaliza Campo: espaços -> underscore
            campo = re.sub(r"\s+", "_", campo_raw)

            formato = ""
            descricao = ""

            if rest:
                cand = rest[0]

                # Heurística formato
                is_formato = bool(re.search(r"[0-9/.,:-]", cand)) or (len(cand) <= 12 and cand.isupper())

                if is_formato:
                    formato = cand
                    descricao = " ".join(rest[1:]).strip()
                else:
                    descricao = " ".join(rest).strip()

            current = {"Campo": campo, "Tipo": tipo, "Formato": formato, "Descrição": descricao}

        else:
            # continuação (quebra de linha do PDF)
            if current:
                extra = l.strip()
                if extra:
                    current["Descrição"] = (current["Descrição"] + " " + extra).strip()

    if current:
        rows.append(current)

    df = pd.DataFrame(rows)

    # ---------------- LIMPEZA FINAL ----------------
    if df.empty:
        return df

    for c in ["Campo", "Tipo", "Formato", "Descrição"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip()

    df = df.replace(to_replace=r"^\s*$", value=None, regex=True).dropna(how="all").reset_index(drop=True)

    if "Campo" in df.columns:
        df = df.drop_duplicates(subset=["Campo"], keep="first").reset_index(drop=True)

    return df


def extrair_dicionario_vinculado(row: pd.Series, max_retries: int = 5, backoff: float = 1.5) -> pd.DataFrame:
    dataset_link = row.get("dataset_link")
    if not isinstance(dataset_link, str) or not dataset_link.strip():
        return pd.DataFrame()

    if str(row.get("format", "")).lower() != "pdf":
        return pd.DataFrame()

    id_recurso = row.get("id_recurso")
    id_dataset = row.get("id_dataset")

    if not isinstance(id_recurso, str) or not id_recurso.strip():
        return pd.DataFrame()
    if not isinstance(id_dataset, str) or not id_dataset.strip():
        return pd.DataFrame()

    try:
        pdf_path = _download_pdf_if_missing(
            id_recurso=id_recurso,
            id_dataset=id_dataset,
            url_pdf=dataset_link,
            max_retries=max_retries,
            backoff=backoff
        )

        if not pdf_path:
            return pd.DataFrame()

        df_dic = extrair_dicionario_pdf(pdf_path)

        # chaves
        df_dic["id_dataset"] = row.get("id_dataset")   # FK para fato
        df_dic["id_recurso"] = row.get("id_recurso")   # FK para dimensão
        df_dic["resource_id"] = row.get("resource_id") # ID CKAN
        df_dic["dataset_name"] = row.get("dataset_name")
        df_dic["dataset_link"] = dataset_link

        return df_dic

    except Exception as e:
        print(f"[ERRO PDF] {row.get('dataset_name')} -> {e}")
        return pd.DataFrame()


def processar_todos_dicionarios(
    df_datasets: pd.DataFrame,
    max_retries: int = 5,
    backoff: float = 1.5,
    sleep_each: float = 0.25
) -> pd.DataFrame:
    dfs = []

    df_pdf = df_datasets[df_datasets["format"].astype(str).str.lower() == "pdf"].copy()
    total = len(df_pdf)
    print(f"[dicionarios] Total de PDFs a processar: {total}")

    for i, (_, row) in enumerate(df_pdf.iterrows(), 1):
        print(f"[dicionarios] ({i}/{total}) Processando {row.get('dataset_name')}")
        df_dic = extrair_dicionario_vinculado(row, max_retries=max_retries, backoff=backoff)
        if not df_dic.empty:
            dfs.append(df_dic)
        time.sleep(sleep_each)

    if dfs:
        return pd.concat(dfs, ignore_index=True)

    return pd.DataFrame()
