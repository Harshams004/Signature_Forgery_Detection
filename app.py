from flask import (
    Flask,
    render_template,
    request,
    session,
    redirect,
    send_from_directory,
    jsonify,
    send_file
)

import os
import sqlite3

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)


# =========================================================
# FLASK APPLICATION
# =========================================================

app = Flask(__name__)

app.secret_key = "signature_verify_secret_key"
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True


# =========================================================
# CONFIGURATION
# =========================================================

UPLOAD_FOLDER = "uploads"
DATABASE = "signature_verify.db"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# =========================================================
# DATABASE CONNECTION
# =========================================================

def get_db_connection():

    connection = sqlite3.connect(DATABASE)

    connection.row_factory = sqlite3.Row

    return connection


# =========================================================
# INITIALIZE DATABASE
# =========================================================

def initialize_database():

    connection = get_db_connection()

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            name TEXT NOT NULL,

            email TEXT UNIQUE NOT NULL,

            phone TEXT NOT NULL,

            password TEXT NOT NULL,

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP

        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS signatures (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            user_id INTEGER NOT NULL,

            signature_number INTEGER NOT NULL,

            file_path TEXT NOT NULL,

            FOREIGN KEY (user_id)
            REFERENCES users(id)

        )
    """)

    cursor.execute("""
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

            FOREIGN KEY (user_id)
            REFERENCES users(id)

        )
    """)

    # Safe migration for pre-existing sqlite databases
    existing_cols = [row[1] for row in cursor.execute("PRAGMA table_info(verifications)").fetchall()]
    new_cols = {
        "similarity_score": "REAL DEFAULT 0.0",
        "ssim_score": "REAL DEFAULT 0.0",
        "orb_score": "REAL DEFAULT 0.0",
        "consistency_score": "REAL DEFAULT 0.0",
        "threshold_score": "REAL DEFAULT 0.0",
        "best_match_idx": "INTEGER DEFAULT 1",
        "query_image_path": "TEXT"
    }
    for col_name, col_type in new_cols.items():
        if col_name not in existing_cols:
            cursor.execute(f"ALTER TABLE verifications ADD COLUMN {col_name} {col_type}")

    connection.commit()

    connection.close()


initialize_database()


# =========================================================
# HOME
# =========================================================

@app.route("/")
def home():

    return render_template("index.html")


# =========================================================
# REGISTER
# =========================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get("name")
        email = request.form.get("email")
        phone = request.form.get("phone")
        password = request.form.get("password")

        signatures = [
            request.files.get("signature1"),
            request.files.get("signature2"),
            request.files.get("signature3"),
            request.files.get("signature4"),
            request.files.get("signature5")
        ]

        # Check user details
        if not name or not email or not phone or not password:

            return """
            <h2>Registration Failed</h2>
            <p>Please fill in all user details.</p>
            <a href="/register">Go Back</a>
            """

        # Enforce @gmail.com domain
        email_str = email.strip().lower()
        if not email_str.endswith("@gmail.com") or len(email_str.split("@")[0]) == 0:
            return """
            <h2>Registration Failed</h2>
            <p>Only email addresses with the @gmail.com domain are accepted.</p>
            <a href="/register">Go Back</a>
            """

        # Check signatures
        for signature in signatures:

            if signature is None or signature.filename == "":

                return """
                <h2>Registration Failed</h2>
                <p>Please upload all 5 genuine signatures.</p>
                <a href="/register">Go Back</a>
                """

        connection = get_db_connection()

        cursor = connection.cursor()

        # Check if email already exists
        existing_user = cursor.execute(
            """
            SELECT id
            FROM users
            WHERE email = ?
            """,
            (email,)
        ).fetchone()

        if existing_user:

            connection.close()

            return """
            <h2>Registration Failed</h2>
            <p>An account with this email already exists.</p>
            <a href="/login">Go to Login</a>
            """

        # Hash password
        hashed_password = generate_password_hash(password)

        # Insert user
        cursor.execute(
            """
            INSERT INTO users
            (
                name,
                email,
                phone,
                password
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                name,
                email,
                phone,
                hashed_password
            )
        )

        user_id = cursor.lastrowid

        # Create user folder
        safe_email = (
            email
            .replace("@", "_")
            .replace(".", "_")
        )

        user_folder = os.path.join(
            app.config["UPLOAD_FOLDER"],
            safe_email
        )

        os.makedirs(
            user_folder,
            exist_ok=True
        )

        # Save five signatures
        for i, signature in enumerate(
            signatures,
            start=1
        ):

            filename = f"signature_{i}.png"

            file_path = os.path.join(
                user_folder,
                filename
            )

            signature.save(file_path)

            cursor.execute(
                """
                INSERT INTO signatures
                (
                    user_id,
                    signature_number,
                    file_path
                )
                VALUES (?, ?, ?)
                """,
                (
                    user_id,
                    i,
                    file_path
                )
            )

        connection.commit()

        connection.close()

        print("========================================")
        print("Registration successful!")
        print("User ID:", user_id)
        print("Name:", name)
        print("Email:", email)
        print("Phone:", phone)
        print("Five signatures saved.")
        print("========================================")

        # IMPORTANT:
        # Show registration_success.html
        return render_template(
            "registration_success.html",
            name=name,
            email=email,
            phone=phone
        )

    return render_template("register.html")


# =========================================================
# LOGIN
# =========================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get("email")
        password = request.form.get("password")

        # Empty fields
        if not email or not password:

            return """
            <h2>Login Failed</h2>

            <p>
            Please enter your email and password.
            </p>

            <a href="/login">
            Try Again
            </a>
            """

        # Enforce @gmail.com domain
        email_str = email.strip().lower()
        if not email_str.endswith("@gmail.com") or len(email_str.split("@")[0]) == 0:
            return """
            <h2>Login Failed</h2>

            <p>
            Only email addresses with the @gmail.com domain are accepted.
            </p>

            <a href="/login">
            Try Again
            </a>
            """

        # Connect database
        connection = get_db_connection()

        # Find user
        user = connection.execute(
            """
            SELECT *
            FROM users
            WHERE email = ?
            """,
            (email,)
        ).fetchone()

        connection.close()

        # User doesn't exist
        if user is None:

            return """
            <h2>Login Failed</h2>

            <p>
            Email address is not registered.
            </p>

            <a href="/login">
            Try Again
            </a>
            """

        # Check password
        if not check_password_hash(
            user["password"],
            password
        ):

            return """
            <h2>Login Failed</h2>

            <p>
            Incorrect password.
            </p>

            <a href="/login">
            Try Again
            </a>
            """

        # =================================================
        # LOGIN SUCCESS
        # =================================================

        session["user_id"] = user["id"]

        session["user_email"] = user["email"]

        session["user_name"] = user["name"]


        print("========================================")
        print("LOGIN SUCCESSFUL")
        print("User ID:", user["id"])
        print("Name:", user["name"])
        print("Email:", user["email"])
        print("========================================")


        # IMPORTANT:
        # Show the HTML Login Successful page
        return render_template(
            "login_success.html",
            name=user["name"],
            email=user["email"]
        )


    # GET request
    return render_template("login.html")


# =========================================================
# SERVE UPLOADED SIGNATURE IMAGES
# =========================================================

@app.route("/uploads/<path:filename>")
def uploaded_file(filename):

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


# =========================================================
# DASHBOARD
# =========================================================

@app.route("/dashboard")
@app.route("/dashboard_fixed")
def dashboard():

    # User must be logged in
    if "user_id" not in session:

        return redirect("/login")


    # IMPORTANT:
    # Render the actual dashboard
    return render_template(
        "dashboard_fixed.html",
        name=session["user_name"],
        email=session["user_email"]
    )


# =========================================================
# LOGOUT
# =========================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect("/")


# =========================================================
# VERIFY SIGNATURE
# =========================================================

@app.route("/verify", methods=["POST"])
def verify():

    if "user_id" not in session:

        return jsonify({"status": "error", "message": "Unauthorized"}), 401

    file = request.files.get("new-signature")

    if not file or file.filename == "":

        return jsonify({"status": "error", "message": "No file uploaded"}), 400

    user_id = session["user_id"]
    email = session["user_email"]
    safe_email = (
        email
        .replace("@", "_")
        .replace(".", "_")
    )

    # Create verification folder for user
    user_verification_folder = os.path.join(
        app.config["UPLOAD_FOLDER"],
        safe_email,
        "verifications"
    )

    os.makedirs(
        user_verification_folder,
        exist_ok=True
    )

    # Save query file with timestamp
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ext = os.path.splitext(file.filename)[1]
    if not ext:
        ext = ".png"

    query_filename = f"query_{timestamp}{ext}"
    query_path = os.path.join(
        user_verification_folder,
        query_filename
    )

    file.save(query_path)

    # Load references
    connection = get_db_connection()
    cursor = connection.cursor()

    refs = cursor.execute(
        """
        SELECT file_path
        FROM signatures
        WHERE user_id = ?
        ORDER BY signature_number ASC
        """,
        (user_id,)
    ).fetchall()

    if len(refs) < 5:

        connection.close()

        return jsonify({
            "status": "error",
            "message": "Reference signatures not found. Please re-register."
        }), 400

    ref_paths = [row["file_path"] for row in refs]

    # Matching comparison output image
    match_filename = f"match_{timestamp}.png"
    match_path = os.path.join(
        user_verification_folder,
        match_filename
    )

    import signature_verifier

    try:

        result = signature_verifier.verify_signature(
            query_path,
            ref_paths,
            output_match_path=match_path
        )

    except Exception as e:

        connection.close()

        return jsonify({
            "status": "error",
            "message": f"Verification failed: {str(e)}"
        }), 500

    web_query_path = f"/uploads/{safe_email}/verifications/{query_filename}"
    web_match_path = f"/uploads/{safe_email}/verifications/{match_filename}"

    # Insert log with full metric breakdown
    cursor.execute(
        """
        INSERT INTO verifications (
            user_id,
            filename,
            result_status,
            confidence_score,
            similarity_score,
            ssim_score,
            orb_score,
            consistency_score,
            threshold_score,
            best_match_idx,
            match_image_path,
            query_image_path
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            file.filename,
            result["status"],
            result["confidence"],
            result["similarity"],
            result["ssim_score"],
            result["orb_score"],
            result["consistency"],
            result["threshold"],
            result["best_reference_number"],
            web_match_path,
            web_query_path
        )
    )

    verification_id = cursor.lastrowid

    connection.commit()
    connection.close()

    return jsonify({
        "status": "success",
        "verification_id": verification_id,
        "result": result["status"],
        "confidence": result["confidence"],
        "similarity": result["similarity"],
        "ssim": result["ssim_score"],
        "orb": result["orb_score"],
        "consistency": result["consistency"],
        "threshold": result["threshold"],
        "best_match_idx": result["best_reference_number"],
        "query_image": web_query_path,
        "match_image": web_match_path
    })


# =========================================================
# DOWNLOAD PDF REPORT
# =========================================================

@app.route("/download_report/<int:verification_id>")
def download_report(verification_id):
    if "user_id" not in session:
        return redirect("/login")

    user_id = session["user_id"]
    connection = get_db_connection()
    cursor = connection.cursor()

    row = cursor.execute(
        """
        SELECT v.*, u.name as user_name, u.email as user_email
        FROM verifications v
        JOIN users u ON v.user_id = u.id
        WHERE v.id = ? AND v.user_id = ?
        """,
        (verification_id, user_id)
    ).fetchone()

    connection.close()

    if not row:
        return "Verification record not found or access denied", 404

    row_dict = dict(row)

    # Resolve physical paths for images
    def get_abs_path(web_path):
        if not web_path:
            return None
        clean_path = web_path.lstrip("/").replace("/", os.sep)
        abs_p = os.path.join(app.root_path, clean_path)
        return abs_p if os.path.exists(abs_p) else None

    match_abs = get_abs_path(row_dict.get("match_image_path"))
    query_abs = get_abs_path(row_dict.get("query_image_path"))

    from pdf_generator import generate_verification_pdf
    from flask import send_file

    pdf_data = {
        "user_name": row_dict.get("user_name", "N/A"),
        "user_email": row_dict.get("user_email", "N/A"),
        "verification_id": row_dict.get("id"),
        "timestamp": str(row_dict.get("verified_at", "")),
        "filename": row_dict.get("filename", "N/A"),
        "result": row_dict.get("result_status", "Genuine"),
        "confidence": float(row_dict.get("confidence_score") or 0.0),
        "similarity": float(row_dict.get("similarity_score") or row_dict.get("confidence_score") or 0.0),
        "ssim": float(row_dict.get("ssim_score") or 0.0),
        "orb": float(row_dict.get("orb_score") or 0.0),
        "consistency": float(row_dict.get("consistency_score") or 0.0),
        "threshold": float(row_dict.get("threshold_score") or 65.0),
        "best_match_idx": int(row_dict.get("best_match_idx") or 1),
        "query_image_path": query_abs,
        "match_image_path": match_abs
    }

    pdf_buffer = generate_verification_pdf(pdf_data)

    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name=f"Signature_Verification_Report_{verification_id}.pdf",
        mimetype="application/pdf"
    )


@app.route("/download_latest_report")
def download_latest_report():
    if "user_id" not in session:
        return redirect("/login")

    user_id = session["user_id"]
    connection = get_db_connection()
    cursor = connection.cursor()

    row = cursor.execute(
        """
        SELECT id FROM verifications
        WHERE user_id = ?
        ORDER BY verified_at DESC
        LIMIT 1
        """,
        (user_id,)
    ).fetchone()
    connection.close()

    if not row:
        return "No verification history found for report generation", 404

    return redirect(f"/download_report/{row['id']}")


# =========================================================
# GET VERIFICATION HISTORY
# =========================================================

@app.route("/api/verifications")
def api_verifications():

    if "user_id" not in session:

        return jsonify({"status": "error", "message": "Unauthorized"}), 401

    user_id = session["user_id"]
    connection = get_db_connection()
    cursor = connection.cursor()

    verifications = cursor.execute(
        """
        SELECT id, filename, result_status, confidence_score, match_image_path, verified_at
        FROM verifications
        WHERE user_id = ?
        ORDER BY verified_at DESC
        """,
        (user_id,)
    ).fetchall()

    connection.close()

    records = []
    for row in verifications:

        records.append({
            "id": row["id"],
            "filename": row["filename"],
            "status": row["result_status"],
            "confidence": row["confidence_score"],
            "match_image": row["match_image_path"],
            "verified_at": row["verified_at"]
        })

    return jsonify({"status": "success", "verifications": records})


# =========================================================
# GLOBAL ERROR HANDLERS (ENFORCE JSON RESPONSES FOR API)
# =========================================================

@app.errorhandler(500)
def handle_500_error(e):
    if request.path.startswith("/verify") or request.path.startswith("/api/"):
        return jsonify({"status": "error", "message": f"Server Error: {str(e)}"}), 500
    return f"<h2>500 Internal Server Error</h2><p>{str(e)}</p>", 500

@app.errorhandler(404)
def handle_404_error(e):
    if request.path.startswith("/verify") or request.path.startswith("/api/"):
        return jsonify({"status": "error", "message": "Endpoint not found"}), 404
    return "<h2>404 Not Found</h2>", 404



# =========================================================
# RUN MULTI-USER PRODUCTION SERVER
# =========================================================

if __name__ == "__main__":
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        local_ip = s.getsockname()[0]
        s.close()
    except Exception:
        local_ip = "127.0.0.1"

    port = 5000
    print("=" * 72)
    print(" SIGNVERIFY AI - PRODUCTION MULTI-USER WEB SERVER")
    print("=" * 72)
    print(" Server running on multi-threaded Waitress WSGI engine.")
    print(" Multiple users on any browser/device can access simultaneously!")
    print("-" * 72)
    print(" ACCESS LINKS:")
    print(f"  Local Machine : http://127.0.0.1:{port}")
    print(f"  Wi-Fi / LAN   : http://{local_ip}:{port}")
    print("=" * 72)

    try:
        from waitress import serve
        serve(app, host="0.0.0.0", port=port, threads=16)
    except ImportError:
        app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
