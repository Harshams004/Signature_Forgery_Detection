import os
import sqlite3
from pdf_generator import generate_verification_pdf

def generate_latest_or_sample_pdf():
    db_path = "signature_verify.db"
    output_pdf = "Signature_Forgery_Detection_Report.pdf"

    if os.path.exists(db_path):
        try:
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            row = cursor.execute("""
                SELECT v.*, u.name as user_name, u.email as user_email
                FROM verifications v
                JOIN users u ON v.user_id = u.id
                ORDER BY v.verified_at DESC
                LIMIT 1
            """).fetchone()

            conn.close()

            if row:
                row_dict = dict(row)
                def get_abs_path(web_path):
                    if not web_path:
                        return None
                    clean_path = web_path.lstrip("/").replace("/", os.sep)
                    abs_p = os.path.join(os.getcwd(), clean_path)
                    return abs_p if os.path.exists(abs_p) else None

                match_abs = get_abs_path(row_dict.get("match_image_path"))
                query_abs = get_abs_path(row_dict.get("query_image_path"))

                pdf_data = {
                    "user_name": row_dict.get("user_name", "Registered User"),
                    "user_email": row_dict.get("user_email", "user@example.com"),
                    "verification_id": row_dict.get("id"),
                    "timestamp": str(row_dict.get("verified_at", "")),
                    "filename": row_dict.get("filename", "signature_scan.png"),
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

                generate_verification_pdf(pdf_data, output_pdf)
                print(f"[SUCCESS] Report generated successfully from database verification record as '{output_pdf}'!")
                return
        except Exception as e:
            print(f"Note: Reading DB record failed ({str(e)}), generating default sample report...")

    # Fallback default sample report
    sample_data = {
        "user_name": "Demo User",
        "user_email": "demo@signverify.ai",
        "verification_id": 1001,
        "timestamp": "2026-08-19 19:50:00",
        "filename": "query_signature.png",
        "result": "Genuine",
        "confidence": 95.40,
        "similarity": 89.60,
        "ssim": 91.50,
        "orb": 87.70,
        "consistency": 83.20,
        "threshold": 68.50,
        "best_match_idx": 3
    }
    generate_verification_pdf(sample_data, output_pdf)
    print(f"[SUCCESS] Sample report generated successfully as '{output_pdf}'!")

if __name__ == "__main__":
    generate_latest_or_sample_pdf()
