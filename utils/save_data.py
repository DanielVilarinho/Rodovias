import os
import re
import io
import csv
import time
import pandas as pd
import numpy as np
from datetime import datetime

import psycopg2
from psycopg2 import sql


# =========================
# CONFIG
# =========================
PATH_DIM = "antt_recursos_dim.csv"
MAX_FILE_MB = 40.0
SCHEMA = "public"
TABLE_PREFIX = "antt_"  # prefixo para tabelas

# conexão Postgres (Supabase)
DB_HOST = "aws-1-us-east-2.pooler.supabase.com"
DB_PORT = int(6543)
DB_NAME = "postgres"
DB_USER = "postgres.phlqofourdnxehnuvwum"
DB_PASSWORD = "tMJ1JgKyGUN5Up7w"


# =========================
# LOG
# =========================
def log(msg: str):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"{ts} | {msg}")


# =========================
# HELPERS
# =========================
def infer_id_recurso_from_path(path_csv: str) -> str:
    """
    Esperado:
      data/extraction_csv/<id_recurso>/<id_recurso>.csv
    """
    path_csv = os.path.normpath(path_csv)
    base = os.path.splitext(os.path.basename(path_csv))[0]
    parent = os.path.basename(os.path.dirname(path_csv))

    hex32 = re.compile(r"^[a-f0-9]{32}$", re.IGNORECASE)

    if hex32.match(base):
        return base.lower()
    if hex32.match(parent):
        return parent.lower()

    raise ValueError(f"Não consegui inferir id_recurso pelo path: {path_csv}")


def sanitize_table_name(name: str, prefix: str = TABLE_PREFIX) -> str:
    s = (name or "").strip().lower()
    s = re.sub(r"[^a-z0-9_]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if not s:
        s = "tabela"
    if not re.match(r"^[a-z_]", s):
        s = "_" + s
    return (prefix + s)[:63]


def sanitize_column_name(name: str) -> str:
    s = str(name or "").strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^A-Za-z0-9_]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if not s:
        s = "col"
    if not re.match(r"^[A-Za-z_]", s):
        s = "_" + s
    return s[:63]


def make_unique_columns(cols):
    """
    Evita colisões após sanitização (case-insensitive).
    Ex.: Municipio vs municipio -> Municipio, municipio_1 (ou similar)
    """
    seen = {}
    out = []
    mapping = {}

    for c in cols:
        base = sanitize_column_name(c)
        key = base.lower()
        if key not in seen:
            seen[key] = 0
            new = base
        else:
            seen[key] += 1
            new = f"{base}_{seen[key]}"
        out.append(new)
        mapping[c] = new

    return out, mapping


def read_csv_path_robusto(path_csv: str) -> tuple[pd.DataFrame, str, str]:
    """
    Lê CSV do disco tentando encodings comuns e sep auto.
    """
    b = open(path_csv, "rb").read()
    last_err = None
    for enc in ["utf-8-sig", "cp1252", "latin1"]:
        try:
            text = b.decode(enc)
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
            return df, enc, "auto"
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Falha ao ler CSV '{path_csv}'. Último erro: {last_err}")


def map_dtype_to_pg(series: pd.Series) -> str:
    dt = series.dtype
    if pd.api.types.is_integer_dtype(dt):
        return "bigint"
    if pd.api.types.is_float_dtype(dt):
        return "double precision"
    if pd.api.types.is_bool_dtype(dt):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(dt):
        return "timestamptz"
    return "text"


def clean_df_for_copy(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df = df.where(pd.notnull(df), None)
    return df


def connect_db():
    if not (DB_HOST and DB_PASSWORD):
        raise RuntimeError("Defina SUPABASE_DB_HOST e SUPABASE_DB_PASSWORD nas variáveis de ambiente.")
    return psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
        connect_timeout=20,
    )


def drop_table_if_exists(cur, schema: str, table: str):
    cur.execute(
        sql.SQL('DROP TABLE IF EXISTS {}.{};').format(
            sql.Identifier(schema),
            sql.Identifier(table)
        )
    )


def create_table_from_df(cur, schema: str, table: str, df: pd.DataFrame):
    cols_sql = []
    for c in df.columns:
        pg_type = map_dtype_to_pg(df[c])
        cols_sql.append(sql.SQL("{} {} NULL").format(sql.Identifier(c), sql.SQL(pg_type)))

    query = sql.SQL("CREATE TABLE {}.{} ({});").format(
        sql.Identifier(schema),
        sql.Identifier(table),
        sql.SQL(", ").join(cols_sql)
    )
    cur.execute(query)


def copy_df_to_table(cur, schema: str, table: str, df: pd.DataFrame):
    """
    COPY via CSV em memória (rápido).
    """
    buf = io.StringIO()
    writer = csv.writer(buf, quoting=csv.QUOTE_MINIMAL)

    writer.writerow(df.columns.tolist())
    for row in df.itertuples(index=False, name=None):
        writer.writerow(row)

    buf.seek(0)

    copy_sql = sql.SQL("COPY {}.{} ({}) FROM STDIN WITH (FORMAT CSV, HEADER TRUE)").format(
        sql.Identifier(schema),
        sql.Identifier(table),
        sql.SQL(", ").join(map(sql.Identifier, df.columns))
    )
    cur.copy_expert(copy_sql.as_string(cur.connection), buf)


# =========================
# ORQUESTRADOR (1 arquivo)
# =========================
def upload_csv_recreate_table(
    path_csv: str,
    force_recreate: bool = True,
    is_extraction: bool = True,
    max_file_mb: float = MAX_FILE_MB,
    path_dim: str = PATH_DIM,
):
    """
    - is_extraction=True (default):
        * infere id_recurso pelo path
        * pega recurso_name via dimensão
        * tabela = sanitize(recurso_name) com prefixo TABLE_PREFIX
    - is_extraction=False:
        * NÃO usa id_recurso/dimensão
        * tabela = sanitize(nome do arquivo) com prefixo TABLE_PREFIX
    Em ambos: DROP (se force_recreate) -> CREATE -> COPY
    """
    if not os.path.exists(path_csv):
        raise FileNotFoundError(path_csv)

    size_bytes = os.path.getsize(path_csv)
    size_mb = size_bytes / (1024 * 1024)

    # resolve table_name e contexto de log
    if is_extraction:
        id_recurso = infer_id_recurso_from_path(path_csv)

        df_dim = pd.read_csv(path_dim, dtype=str)[["id_recurso", "recurso_name"]].drop_duplicates()
        recurso_name = df_dim.loc[df_dim["id_recurso"] == id_recurso, "recurso_name"].head(1)
        recurso_name = recurso_name.iloc[0] if len(recurso_name) else f"recurso_{id_recurso}"

        table = sanitize_table_name(recurso_name)
        ctx = f"[{recurso_name} | {id_recurso} | {table}] "
    else:
        base = os.path.splitext(os.path.basename(path_csv))[0]
        table = sanitize_table_name(base)
        ctx = f"[{base} | {table}] "

    log(f"{ctx}Arquivo: {path_csv}")
    log(f"{ctx}Tamanho: {size_mb:.2f} MB")

    if size_mb >= max_file_mb:
        log(f"{ctx}⏭️ SKIP: arquivo >= {max_file_mb} MB (limite).")
        return

    # lê csv
    df, enc_used, sep_used = read_csv_path_robusto(path_csv)
    log(f"{ctx}Leitura OK | encoding={enc_used} | sep={sep_used} | linhas={len(df)} | cols={len(df.columns)}")

    # sanitiza colunas e evita colisões
    new_cols, mapping = make_unique_columns(df.columns.tolist())
    changed = [(k, v) for k, v in mapping.items() if str(k) != str(v)]
    if changed:
        log(f"{ctx}⚠️ Colunas renomeadas (sanitização/colisão). Exemplo:")
        for a, b in changed[:10]:
            log(f"{ctx}  - {a} -> {b}")
        if len(changed) > 10:
            log(f"{ctx}  ... +{len(changed)-10} mudanças")

    df.columns = new_cols
    df = clean_df_for_copy(df)

    # conecta e faz DROP/CREATE/COPY
    conn = connect_db()
    try:
        conn.autocommit = False
        cur = conn.cursor()

        if force_recreate:
            log(f"{ctx}🧨 DROP TABLE IF EXISTS {SCHEMA}.{table}")
            drop_table_if_exists(cur, SCHEMA, table)

        log(f"{ctx}🧱 CREATE TABLE {SCHEMA}.{table}")
        create_table_from_df(cur, SCHEMA, table, df)

        log(f"{ctx}⬆️ COPY dados para {SCHEMA}.{table}")
        copy_df_to_table(cur, SCHEMA, table, df)

        conn.commit()
        log(f"{ctx}✅ Finalizado. Inseridos: {len(df)}")

    except Exception as e:
        conn.rollback()
        log(f"{ctx}❌ ERRO: {e}")
        raise
    finally:
        conn.close()


# EXEMPLOS:
# upload_csv_recreate_table(r"data\extraction_csv\<id_recurso>\<id_recurso>.csv", is_extraction=True, force_recreate=True)
# upload_csv_recreate_table(r"C:\dados\qualquer.csv", is_extraction=False, force_recreate=True)