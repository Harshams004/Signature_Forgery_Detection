import os
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

def preprocess_signature(image_path, target_size=(300, 150)):
    """
    Reads an image, converts to grayscale, binarizes it, crops to the signature
    bounding box, and resizes/pads to the target size to maintain aspect ratio.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Signature file not found: {image_path}")

    # Read image in grayscale
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Failed to read image at: {image_path}")

    # Detect if background is light or dark by checking border pixels
    h, w = gray.shape
    border_pixels = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    mean_border = np.mean(border_pixels)

    # Clean signature via Otsu binarization
    # We want signature stroke in white (255) and background in black (0)
    if mean_border > 127:
        # Light background -> Invert
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        # Dark background -> Keep as is
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Crop to bounding box of the signature (non-zero pixels)
    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, w_box, h_box = cv2.boundingRect(coords)
        # Add padding to cropping if possible
        pad = 5
        y1 = max(0, y - pad)
        y2 = min(h, y + h_box + pad)
        x1 = max(0, x - pad)
        x2 = min(w, x + w_box + pad)
        cropped = thresh[y1:y2, x1:x2]
    else:
        cropped = thresh

    # Resize while maintaining aspect ratio, then pad to target_size
    target_w, target_h = target_size
    h_crop, w_crop = cropped.shape
    if w_crop == 0 or h_crop == 0:
        return np.zeros((target_h, target_w), dtype=np.uint8)

    # Calculate scale factor
    scale = min(target_w / w_crop, target_h / h_crop)
    new_w = int(w_crop * scale)
    new_h = int(h_crop * scale)
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Pad to center
    padded = np.zeros((target_h, target_w), dtype=np.uint8)
    dy = (target_h - new_h) // 2
    dx = (target_w - new_w) // 2
    padded[dy:dy+new_h, dx:dx+new_w] = resized

    return padded

def compute_pair_similarity(img1, img2):
    """
    Computes a combined similarity score between two preprocessed signature images.
    Returns:
        similarity_score (float): between 0.0 and 1.0
        ssim_score (float)
        orb_score (float)
        kp1, des1, kp2, des2, matches (for visualization purposes)
    """
    # 1. Structural Similarity (SSIM)
    # Since images are preprocessed and aligned, SSIM is very effective
    ssim_val = ssim(img1, img2)
    # Map from [-1, 1] to [0, 1]
    ssim_score = (ssim_val + 1) / 2.0

    # 2. ORB Feature Matching
    orb = cv2.ORB_create(nfeatures=500)
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    orb_score = 0.0
    good_matches = []
    if des1 is not None and des2 is not None and len(des1) > 0 and len(des2) > 0:
        # Match using Brute Force Hamming distance
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)
        
        # Filter matches based on distance threshold
        # ORB descriptors are binary, typical Hamming distance threshold is 45-50
        good_matches = [m for m in matches if m.distance < 50]
        good_matches = sorted(good_matches, key=lambda x: x.distance)

        # Match score is the ratio of good matches to the minimum total features detected
        min_features = max(min(len(kp1), len(kp2)), 1)
        orb_score = len(good_matches) / min_features
        orb_score = min(orb_score, 1.0)

    # 3. Combine scores
    # Weights can be adjusted: SSIM focuses on global structure, ORB focuses on local junctions/corners
    similarity = 0.5 * ssim_score + 0.5 * orb_score
    return similarity, ssim_score, orb_score, kp1, des1, kp2, des2, good_matches

def verify_signature(query_path, reference_paths, output_match_path=None):
    """
    Verifies a query signature against a list of 5 reference signatures.
    Returns a dictionary with result details.
    """
    # Preprocess query image
    query_pre = preprocess_signature(query_path)

    # Preprocess reference images
    ref_pres = []
    for ref_path in reference_paths:
        ref_pres.append(preprocess_signature(ref_path))

    # 1. Compute Pairwise Consistency between reference signatures
    ref_sims = []
    for i in range(len(ref_pres)):
        for j in range(i + 1, len(ref_pres)):
            sim, _, _, _, _, _, _, _ = compute_pair_similarity(ref_pres[i], ref_pres[j])
            ref_sims.append(sim)
    
    consistency = float(np.mean(ref_sims)) if ref_sims else 0.8
    # Adaptive threshold based on consistency
    # Highly consistent signatures require higher match score
    # highly variable signatures permit slightly lower match score
    threshold = max(0.60, min(consistency * 0.85, 0.80))

    # 2. Compute similarity of query against each reference signature
    similarities = []
    all_details = []
    for idx, ref_pre in enumerate(ref_pres):
        sim, s_score, o_score, kp1, des1, kp2, des2, matches = compute_pair_similarity(query_pre, ref_pre)
        similarities.append(sim)
        all_details.append({
            "index": idx,
            "path": reference_paths[idx],
            "similarity": sim,
            "ssim": s_score,
            "orb": o_score,
            "kp1": kp1,
            "kp2": kp2,
            "matches": matches,
            "ref_pre": ref_pre
        })

    # Get closest matching reference signature
    best_idx = int(np.argmax(similarities))
    best_match = all_details[best_idx]
    max_sim = float(similarities[best_idx])

    # 3. Save matching visualization if requested
    if output_match_path and len(best_match["matches"]) > 0:
        # Load original images for visualization (color)
        query_orig = cv2.imread(query_path)
        ref_orig = cv2.imread(best_match["path"])

        # Draw matches
        img_matches = cv2.drawMatches(
            query_orig, best_match["kp1"],
            ref_orig, best_match["kp2"],
            best_match["matches"][:25], None, # Top 25 matches
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            matchColor=(46, 204, 113),  # Green matching lines
            singlePointColor=(231, 76, 60) # Red keypoints
        )
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_match_path), exist_ok=True)
        cv2.imwrite(output_match_path, img_matches)
    elif output_match_path:
        # Fallback: create side by side original images
        query_orig = cv2.imread(query_path)
        ref_orig = cv2.imread(best_match["path"])
        h1, w1 = query_orig.shape[:2]
        h2, w2 = ref_orig.shape[:2]
        # Resize ref to query height
        ref_resized = cv2.resize(ref_orig, (int(w2 * h1 / h2), h1))
        combined = np.hstack((query_orig, ref_resized))
        os.makedirs(os.path.dirname(output_match_path), exist_ok=True)
        cv2.imwrite(output_match_path, combined)

    # 4. Classification
    is_genuine = max_sim >= threshold
    status = "Genuine" if is_genuine else "Forged"

    # Confidence score maps max_similarity to a percentage
    # Normalizing it relative to threshold
    if is_genuine:
        # Genuine score range from 70% to 100% depending on max_sim
        confidence = 70.0 + (max_sim - threshold) / (1.0 - threshold) * 30.0
    else:
        # Forged score ranges from 0% to 70%
        confidence = (max_sim / threshold) * 70.0
    
    confidence = min(max(confidence, 0.0), 100.0)

    return {
        "status": status,
        "confidence": round(confidence, 2),
        "similarity": round(max_sim * 100, 2),
        "ssim_score": round(best_match["ssim"] * 100, 2),
        "orb_score": round(best_match["orb"] * 100, 2),
        "consistency": round(consistency * 100, 2),
        "threshold": round(threshold * 100, 2),
        "best_reference_number": best_idx + 1
    }
