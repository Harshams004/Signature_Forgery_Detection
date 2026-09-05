import os
import io
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, HRFlowable, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

def generate_verification_pdf(data, output_path=None):
    """
    Generates a professional forensic PDF verification report.
    
    Parameters:
        data (dict): Dictionary containing:
            - user_name (str)
            - user_email (str)
            - verification_id (int/str)
            - timestamp (str)
            - filename (str)
            - result (str) -> "Genuine" or "Forged"
            - confidence (float)
            - similarity (float)
            - ssim (float)
            - orb (float)
            - consistency (float)
            - threshold (float)
            - best_match_idx (int)
            - query_image_path (str, optional)
            - match_image_path (str, optional)
        output_path (str or BytesIO, optional): File path or BytesIO buffer to write PDF to.
        
    Returns:
        BytesIO or output_path
    """
    if output_path is None:
        buffer = io.BytesIO()
        doc_target = buffer
    else:
        doc_target = output_path

    doc = SimpleDocTemplate(
        doc_target,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    # Custom styles
    primary_color = colors.HexColor("#0b1f3a")
    secondary_color = colors.HexColor("#0875c9")
    dark_text = colors.HexColor("#172033")
    muted_text = colors.HexColor("#718096")
    light_bg = colors.HexColor("#f8fafc")
    border_color = colors.HexColor("#e2eaf2")

    is_genuine = data.get("result", "Genuine").lower() == "genuine"
    status_bg = colors.HexColor("#d4edda") if is_genuine else colors.HexColor("#f8d7da")
    status_text_color = colors.HexColor("#155724") if is_genuine else colors.HexColor("#721c24")
    status_border = colors.HexColor("#c3e6cb") if is_genuine else colors.HexColor("#f5c6cb")

    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=primary_color,
        spaceAfter=4
    )

    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=muted_text
    )

    section_heading = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=16,
        textColor=primary_color,
        spaceBefore=10,
        spaceAfter=6
    )

    label_style = ParagraphStyle(
        'LabelStyle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=12,
        textColor=dark_text
    )

    value_style = ParagraphStyle(
        'ValueStyle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=12,
        textColor=dark_text
    )

    status_badge_style = ParagraphStyle(
        'StatusBadge',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=16,
        leading=20,
        textColor=status_text_color,
        alignment=1 # Centered
    )

    conf_score_style = ParagraphStyle(
        'ConfScore',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=22,
        leading=26,
        textColor=secondary_color,
        alignment=1
    )

    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=11,
        textColor=colors.white
    )

    table_cell_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=12,
        textColor=dark_text
    )

    table_cell_bold = ParagraphStyle(
        'TableCellBold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=12,
        textColor=secondary_color
    )

    disclaimer_style = ParagraphStyle(
        'Disclaimer',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8,
        leading=11,
        textColor=muted_text,
        alignment=1
    )

    elements = []

    # 1. Header Banner
    header_data = [
        [
            Paragraph("<b>SIGNVERIFY AI</b><br/><font size=8 color='#0875c9'>Biometric Signature Verification System</font>", title_style),
            Paragraph(f"<b>REPORT # SV-{data.get('verification_id', '0000')}</b><br/>Generated: {data.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}", ParagraphStyle('HeadRight', parent=subtitle_style, alignment=2))
        ]
    ]
    header_table = Table(header_data, colWidths=[3.5*inch, 3.9*inch])
    header_table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
    ]))
    elements.append(header_table)
    elements.append(HRFlowable(width="100%", thickness=2, color=secondary_color, spaceBefore=8, spaceAfter=14))

    # 2. Subject & User Details Box
    user_info_data = [
        [Paragraph("User Name:", label_style), Paragraph(str(data.get('user_name', 'N/A')), value_style),
         Paragraph("Target File:", label_style), Paragraph(str(data.get('filename', 'N/A')), value_style)],
        [Paragraph("Account Email:", label_style), Paragraph(str(data.get('user_email', 'N/A')), value_style),
         Paragraph("Verification Date:", label_style), Paragraph(str(data.get('timestamp', 'N/A')), value_style)]
    ]
    user_info_table = Table(user_info_data, colWidths=[1.1*inch, 2.5*inch, 1.2*inch, 2.6*inch])
    user_info_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), light_bg),
        ('BOX', (0,0), (-1,-1), 1, border_color),
        ('INNERGRID', (0,0), (-1,-1), 0.5, border_color),
        ('PADDING', (0,0), (-1,-1), 6),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    elements.append(user_info_table)
    elements.append(Spacer(1, 14))

    # 3. Final Verification Result Summary Card
    result_text = "✓ GENUINE SIGNATURE" if is_genuine else "✗ FORGED / SUSPICIOUS SIGNATURE"
    confidence_val = f"{data.get('confidence', 0.0):.2f}%"
    ref_match_str = f"Closest Reference Match: Signature #{data.get('best_match_idx', 1)}"

    summary_card_data = [
        [
            Paragraph(f"<b>{result_text}</b><br/><font size=8 color='#4a5568'>{ref_match_str}</font>", status_badge_style),
            Paragraph(f"<b>{confidence_val}</b><br/><font size=8 color='#718096'>OVERALL CONFIDENCE</font>", conf_score_style)
        ]
    ]
    summary_card_table = Table(summary_card_data, colWidths=[4.8*inch, 2.6*inch])
    summary_card_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), status_bg),
        ('BOX', (0,0), (-1,-1), 1.5, status_border),
        ('PADDING', (0,0), (-1,-1), 12),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
    ]))
    elements.append(summary_card_table)
    elements.append(Spacer(1, 14))

    # 4. Detailed Algorithmic Metrics Breakdown
    elements.append(Paragraph("Detailed Algorithmic Analysis Metrics", section_heading))
    
    metrics_table_data = [
        [
            Paragraph("Verification Metric", table_header_style),
            Paragraph("Calculated Value", table_header_style),
            Paragraph("Baseline Threshold / Context", table_header_style),
            Paragraph("Assessment", table_header_style)
        ],
        [
            Paragraph("<b>Overall Confidence Score</b>", table_cell_style),
            Paragraph(f"<b>{data.get('confidence', 0.0):.2f}%</b>", table_cell_bold),
            Paragraph("Adaptive Normalized Score", table_cell_style),
            Paragraph("PASS" if is_genuine else "FAIL", table_cell_bold if is_genuine else table_cell_style)
        ],
        [
            Paragraph("<b>Combined Pair Similarity</b>", table_cell_style),
            Paragraph(f"<b>{data.get('similarity', 0.0):.2f}%</b>", table_cell_bold),
            Paragraph(f"Threshold: {data.get('threshold', 0.0):.2f}%", table_cell_style),
            Paragraph("Above Threshold" if data.get('similarity', 0.0) >= data.get('threshold', 0.0) else "Below Threshold", table_cell_style)
        ],
        [
            Paragraph("<b>Structural Similarity Index (SSIM)</b>", table_cell_style),
            Paragraph(f"{data.get('ssim', 0.0):.2f}%", table_cell_style),
            Paragraph("Global stroke structure alignment", table_cell_style),
            Paragraph("Evaluated", table_cell_style)
        ],
        [
            Paragraph("<b>ORB Feature Keypoint Match</b>", table_cell_style),
            Paragraph(f"{data.get('orb', 0.0):.2f}%", table_cell_style),
            Paragraph("Local corner & junction features ratio", table_cell_style),
            Paragraph("Evaluated", table_cell_style)
        ],
        [
            Paragraph("<b>Reference Signature Consistency</b>", table_cell_style),
            Paragraph(f"{data.get('consistency', 0.0):.2f}%", table_cell_style),
            Paragraph("Intra-user reference agreement", table_cell_style),
            Paragraph("Calibrated", table_cell_style)
        ],
        [
            Paragraph("<b>Adaptive Decision Threshold</b>", table_cell_style),
            Paragraph(f"{data.get('threshold', 0.0):.2f}%", table_cell_style),
            Paragraph("Dynamically set by consistency", table_cell_style),
            Paragraph("Applied", table_cell_style)
        ]
    ]

    metrics_table = Table(metrics_table_data, colWidths=[2.4*inch, 1.3*inch, 2.3*inch, 1.4*inch])
    metrics_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), primary_color),
        ('ALIGN', (0,0), (-1,0), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('GRID', (0,0), (-1,-1), 0.5, border_color),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, light_bg]),
        ('PADDING', (0,0), (-1,-1), 5),
    ]))
    elements.append(metrics_table)
    elements.append(Spacer(1, 14))

    # 5. Visual Forensic Evidence Section
    match_img_path = data.get("match_image_path")
    if match_img_path and os.path.exists(match_img_path):
        elements.append(Paragraph("Forensic Keypoint Matching Visual Map", section_heading))
        elements.append(Paragraph("The visual map below illustrates interest keypoint correspondences between the uploaded query signature (left) and the user's registered reference signature (right). Green vector lines denote matching feature descriptors extracted via ORB algorithm.", value_style))
        elements.append(Spacer(1, 6))

        try:
            # Resize image to fit nicely within document page width (max 7.4 inches wide)
            img_width = 7.4 * inch
            img_height = 2.2 * inch
            img_flowable = Image(match_img_path, width=img_width, height=img_height)
            
            img_table = Table([[img_flowable]], colWidths=[7.4*inch])
            img_table.setStyle(TableStyle([
                ('BOX', (0,0), (-1,-1), 1, border_color),
                ('BACKGROUND', (0,0), (-1,-1), light_bg),
                ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('PADDING', (0,0), (-1,-1), 4),
            ]))
            elements.append(img_table)
        except Exception as img_err:
            elements.append(Paragraph(f"<i>Image visualization unavailable: {str(img_err)}</i>", value_style))

        elements.append(Spacer(1, 14))

    # 6. Audit Sign-off & Footer
    elements.append(HRFlowable(width="100%", thickness=1, color=border_color, spaceBefore=8, spaceAfter=8))
    elements.append(Paragraph("<b>Security Notice:</b> This automated forensic report is generated by SignVerify AI combining Structural Similarity Indexing (SSIM) and Oriented FAST and Rotated BRIEF (ORB) feature extraction algorithms. Confidentially generated for authorized workspace user.", disclaimer_style))

    doc.build(elements)

    if output_path is None:
        buffer.seek(0)
        return buffer
    return output_path

if __name__ == "__main__":
    # Test generation
    sample_data = {
        "user_name": "Test User",
        "user_email": "test@example.com",
        "verification_id": 101,
        "timestamp": "2026-08-19 19:50:00",
        "filename": "sample_signature.png",
        "result": "Genuine",
        "confidence": 95.20,
        "similarity": 89.50,
        "ssim": 91.20,
        "orb": 87.80,
        "consistency": 82.50,
        "threshold": 69.80,
        "best_match_idx": 1
    }
    generate_verification_pdf(sample_data, "sample_report.pdf")
    print("Sample PDF generated successfully as sample_report.pdf")
