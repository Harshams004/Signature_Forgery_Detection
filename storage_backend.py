import mimetypes
import os
import sqlite3
import tempfile

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:
    psycopg = None
    dict_row = None

try:
    from vercel.blob import sync as vercel_blob
except ImportError:
    vercel_blob = None


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
LOCAL_SQLITE_PATH = os.path.join(BASE_DIR, "signature_verify.db")
TMP_CACHE_ROOT = os.path.join(tempfile.gettempdir(), "signverify_cache")


def get_database_url():
    """Returns configured Postgres connection URL if present."""
    return (
        os.environ.get("DATABASE_URL")
        or os.environ.get("POSTGRES_URL")
        or os.environ.get("DATABASE_URL_POOLED")
        or ""
    ).strip()


def is_postgres():
    """Returns True when a Postgres DATABASE_URL is configured."""
    url = get_database_url()
    return url.startswith("postgres://") or url.startswith("postgresql://")


def is_vercel_runtime():
    """Returns True when running inside Vercel Functions."""
    return bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))


def use_blob_storage():
    """Returns True when Vercel Blob credentials are configured."""
    has_blob_env = bool(os.environ.get("BLOB_READ_WRITE_TOKEN") or os.environ.get("BLOB_STORE_ID"))
    return has_blob_env and vercel_blob is not None


def get_blob_access():
    """Returns configured Vercel Blob access mode ('private' or 'public')."""
    mode = os.environ.get("BLOB_ACCESS", "private").strip().lower()
    return mode if mode in ("private", "public") else "private"


def get_db_connection():
    """Opens a Postgres connection when configured, otherwise SQLite."""
    if is_postgres():
        if psycopg is None:
            raise RuntimeError("psycopg is required when DATABASE_URL is configured.")
        return psycopg.connect(get_database_url(), row_factory=dict_row)

    db_path = LOCAL_SQLITE_PATH
    if is_vercel_runtime():
        db_path = os.path.join(tempfile.gettempdir(), "signature_verify.db")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _translate_sql(sql):
    """Converts SQLite '?' placeholders to Postgres '%s' when using Postgres."""
    if is_postgres():
        return sql.replace("?", "%s")
    return sql


def db_fetchone(conn, sql, params=()):
    """Executes a SELECT query and returns a single dict-like row or None."""
    cur = conn.cursor()
    cur.execute(_translate_sql(sql), params)
    return cur.fetchone()


def db_fetchall(conn, sql, params=()):
    """Executes a SELECT query and returns all rows."""
    cur = conn.cursor()
    cur.execute(_translate_sql(sql), params)
    return cur.fetchall()


def db_execute(conn, sql, params=()):
    """Executes a non-returning SQL statement."""
    cur = conn.cursor()
    cur.execute(_translate_sql(sql), params)
    return cur


def db_insert(conn, sql, params=()):
    """Executes an INSERT statement and returns the newly generated integer id."""
    cur = conn.cursor()
    if is_postgres():
        pg_sql = _translate_sql(sql).rstrip().rstrip(";") + " RETURNING id"
        cur.execute(pg_sql, params)
        row = cur.fetchone()
        return row["id"] if row else None

    cur.execute(sql, params)
    return cur.lastrowid


def initialize_database():
    """Creates application tables idempotently on Postgres or SQLite."""
    conn = get_db_connection()
    cur = conn.cursor()

    if is_postgres():
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                phone TEXT NOT NULL,
                password TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS signatures (
                id SERIAL PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id),
                signature_number INTEGER NOT NULL,
                file_path TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS verifications (
                id SERIAL PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id),
                filename TEXT NOT NULL,
                result_status TEXT NOT NULL,
                confidence_score DOUBLE PRECISION NOT NULL,
                similarity_score DOUBLE PRECISION DEFAULT 0.0,
                ssim_score DOUBLE PRECISION DEFAULT 0.0,
                orb_score DOUBLE PRECISION DEFAULT 0.0,
                consistency_score DOUBLE PRECISION DEFAULT 0.0,
                threshold_score DOUBLE PRECISION DEFAULT 0.0,
                best_match_idx INTEGER DEFAULT 1,
                match_image_path TEXT,
                query_image_path TEXT,
                verified_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
    else:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                phone TEXT NOT NULL,
                password TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS signatures (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                signature_number INTEGER NOT NULL,
                file_path TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS verifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                result_status TEXT NOT NULL,
                confidence_score REAL NOT NULL,
                similarity_score REAL DEFAULT 0.0,
                ssim_score REAL DEFAULT 0.0,
                orb_score REAL DEFAULT 0.0,
                consistency_score REAL DEFAULT 0.0,
                threshold_score REAL DEFAULT 0.0,
                best_match_idx INTEGER DEFAULT 1,
                match_image_path TEXT,
                query_image_path TEXT,
                verified_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)
        existing_cols = [row[1] for row in cur.execute("PRAGMA table_info(verifications)").fetchall()]
        new_cols = {
            "similarity_score": "REAL DEFAULT 0.0",
            "ssim_score": "REAL DEFAULT 0.0",
            "orb_score": "REAL DEFAULT 0.0",
            "consistency_score": "REAL DEFAULT 0.0",
            "threshold_score": "REAL DEFAULT 0.0",
            "best_match_idx": "INTEGER DEFAULT 1",
            "query_image_path": "TEXT",
        }
        for col_name, col_type in new_cols.items():
            if col_name not in existing_cols:
                cur.execute(f"ALTER TABLE verifications ADD COLUMN {col_name} {col_type}")

    conn.commit()
    conn.close()


def _normalize_rel_path(path_str):
    """Normalizes a stored upload path to a forward-slash relative path under uploads/."""
    clean = path_str.replace("\\", "/").lstrip("/")
    if clean.startswith("uploads/"):
        clean = clean[len("uploads/"):]
    return clean


def save_upload_bytes(rel_path, data_bytes):
    """
    Persists bytes at logical path 'uploads/<rel_path>'.
    Uploads to Vercel Blob when configured, or writes to local disk.
    Returns the stored logical path 'uploads/<rel_path>'.
    """
    rel_clean = _normalize_rel_path(rel_path)
    logical_path = f"uploads/{rel_clean}"

    if use_blob_storage():
        content_type, _ = mimetypes.guess_type(rel_clean)
        vercel_blob.put_blob(
            logical_path,
            data_bytes,
            access=get_blob_access(),
            content_type=content_type or "image/png",
            allow_overwrite=True,
        )
        # Also cache in /tmp for immediate same-request processing
        tmp_path = os.path.join(TMP_CACHE_ROOT, rel_clean.replace("/", os.sep))
        os.makedirs(os.path.dirname(tmp_path), exist_ok=True)
        with open(tmp_path, "wb") as f:
            f.write(data_bytes)
        return logical_path

    local_root = TMP_CACHE_ROOT if is_vercel_runtime() else LOCAL_UPLOAD_FOLDER
    dest_path = os.path.join(local_root, rel_clean.replace("/", os.sep))
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    with open(dest_path, "wb") as f:
        f.write(data_bytes)
    return logical_path


def get_temp_work_path(rel_path):
    """Returns a writable local temporary path for intermediate processing."""
    rel_clean = _normalize_rel_path(rel_path)
    if not use_blob_storage() and not is_vercel_runtime():
        dest = os.path.join(LOCAL_UPLOAD_FOLDER, rel_clean.replace("/", os.sep))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        return dest
    dest = os.path.join(TMP_CACHE_ROOT, rel_clean.replace("/", os.sep))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    return dest


def ensure_local_file(stored_path):
    """
    Resolves a stored path (e.g. 'uploads/...' or '/uploads/...') to a readable
    local file path, downloading from Vercel Blob to /tmp if necessary.
    """
    if not stored_path:
        return None

    rel_clean = _normalize_rel_path(stored_path)

    # Check local workspace uploads first
    workspace_path = os.path.join(LOCAL_UPLOAD_FOLDER, rel_clean.replace("/", os.sep))
    if os.path.exists(workspace_path):
        return workspace_path

    # Check /tmp cache
    tmp_path = os.path.join(TMP_CACHE_ROOT, rel_clean.replace("/", os.sep))
    if os.path.exists(tmp_path):
        return tmp_path

    # Fetch from Vercel Blob
    if use_blob_storage():
        try:
            result = vercel_blob.get_blob(f"uploads/{rel_clean}", access=get_blob_access())
            os.makedirs(os.path.dirname(tmp_path), exist_ok=True)
            with open(tmp_path, "wb") as f:
                f.write(result.body)
            return tmp_path
        except Exception:
            return None

    return None


def read_upload_bytes(rel_path):
    """
    Reads upload bytes and MIME type from local storage or Vercel Blob.
    Returns (bytes, mimetype) or (None, None).
    """
    rel_clean = _normalize_rel_path(rel_path)
    guessed_type, _ = mimetypes.guess_type(rel_clean)
    mime = guessed_type or "image/png"

    local_path = ensure_local_file(rel_clean)
    if local_path and os.path.exists(local_path):
        with open(local_path, "rb") as f:
            return f.read(), mime

    return None, None
