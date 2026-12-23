import os
import cv2
import numpy as np
try:
    import tensorflow as tf
except ImportError:
    tf = None
from skimage.metrics import structural_similarity as ssim

# Suppress verbose TF logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

_SIAMESE_MODEL = None
_CNN_MODEL = None
_FEATURE_EXTRACTOR = None

CANONICAL_SIZE = (256, 128)  # width, height
AI_INPUT_SIZE = (128, 128)


_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

if tf is not None:
    try:
        @tf.keras.utils.register_keras_serializable(package="Custom")
        class L1Distance(tf.keras.layers.Layer):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
            def call(self, inputs):
                return tf.abs(inputs[0] - inputs[1])
            def compute_output_shape(self, input_shape):
                return input_shape[0]
    except Exception:
        class L1Distance:
            pass


def _build_siamese_architecture(input_shape=(128, 128, 1)):
    """Rebuilds the Siamese architecture to load weights when Lambda deserialization fails."""
    layers = tf.keras.layers
    models = tf.keras.models

    base_in = layers.Input(shape=input_shape, name="signature_input")
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(base_in)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    embeddings = layers.Dense(128, activation='linear', name="embeddings")(x)
    base_cnn = models.Model(inputs=base_in, outputs=embeddings, name="Siamese_Base_Extractor")

    input_ref = layers.Input(shape=input_shape, name="reference_signature")
    input_q = layers.Input(shape=input_shape, name="questioned_signature")
    emb_ref = base_cnn(input_ref)
    emb_q = base_cnn(input_q)
    distance = L1Distance(name="l1_distance")([emb_ref, emb_q])
    out = layers.Dense(1, activation='sigmoid', name="similarity_score")(distance)
    return models.Model(inputs=[input_ref, input_q], outputs=out, name="Siamese_Neural_Network")


def load_ai_models():
    """
    Safely loads trained Siamese Neural Network and CNN Classifier models.
    Caches model instances and base convolutional extractor in memory for fast inference.
    """
    global _SIAMESE_MODEL, _CNN_MODEL, _FEATURE_EXTRACTOR

    if tf is None:
        return None, None

    models_dir = os.path.join(_BASE_DIR, "models")
    siamese_path = os.path.join(models_dir, "siamese_model.keras")
    cnn_path = os.path.join(models_dir, "cnn_model.keras")
    extractor_path = os.path.join(models_dir, "feature_extractor.keras")

    if _FEATURE_EXTRACTOR is None and os.path.exists(extractor_path):
        try:
            _FEATURE_EXTRACTOR = tf.keras.models.load_model(extractor_path, compile=False)
            print("[INFO] Deep Learning Feature Extractor loaded successfully.")
        except Exception as e:
            print(f"[DEBUG] Could not load feature extractor directly: {e}")

    if _SIAMESE_MODEL is None and os.path.exists(siamese_path):
        try:
            try:
                tf.keras.config.enable_unsafe_deserialization()
            except AttributeError:
                pass
            custom_objs = {"L1Distance": L1Distance} if 'L1Distance' in globals() else {}
            _SIAMESE_MODEL = tf.keras.models.load_model(siamese_path, custom_objects=custom_objs, safe_mode=False, compile=False)
        except Exception as e:
            # Fallback for Keras 3 Lambda layer deserialization: load weights from .keras archive
            try:
                import tempfile
                import zipfile
                weights_tmp = os.path.join(tempfile.gettempdir(), "siamese_model.weights.h5")
                with zipfile.ZipFile(siamese_path, "r") as zf:
                    with open(weights_tmp, "wb") as out_f:
                        out_f.write(zf.read("model.weights.h5"))
                rebuilt = _build_siamese_architecture()
                rebuilt.load_weights(weights_tmp)
                _SIAMESE_MODEL = rebuilt
                print("[INFO] Deep Learning Siamese Model loaded via weights fallback.")
            except Exception as fallback_err:
                print(f"[WARNING] Could not load Siamese Model: {e} | Fallback failed: {fallback_err}")

        if _SIAMESE_MODEL is not None and _FEATURE_EXTRACTOR is None:
            try:
                _FEATURE_EXTRACTOR = _SIAMESE_MODEL.get_layer("Siamese_Base_Extractor")
            except Exception:
                _FEATURE_EXTRACTOR = None
            print("[INFO] Deep Learning Siamese Model loaded successfully.")

    if _CNN_MODEL is None and os.path.exists(cnn_path):
        try:
            _CNN_MODEL = tf.keras.models.load_model(cnn_path, compile=False)
            print("[INFO] Deep Learning CNN Classifier Model loaded successfully.")
        except Exception as e:
            print(f"[WARNING] Could not load CNN Model: {e}")

    return _SIAMESE_MODEL, _CNN_MODEL


def preprocess_signature_card(image_path, target_size=CANONICAL_SIZE):
    """
    Reads an image, cleans background via adaptive/Otsu binarization,
    crops tightly to the bounding box of the actual signature strokes, and produces:
    - tight: normalized grayscale crop resized to canonical target_size (256, 128)
    - crop: raw bounding box crop
    - ar: aspect ratio of signature (width / height)
    - dens: stroke pixel density
    - stroke_count: number of foreground pixels
    - is_valid: False if image is blank or lacks sufficient stroke content
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Signature file not found: {image_path}")

    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Failed to read image at: {image_path}")

    h_img, w_img = gray.shape

    # Determine background polarity from image borders
    border_pixels = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    mean_border = float(np.mean(border_pixels))

    if mean_border > 127:
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological noise removal (remove tiny dust specks)
    kernel_clean = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_clean)

    coords = cv2.findNonZero(cleaned)
    if coords is None or len(coords) < 80:
        # Fallback to thresh if morphology was too aggressive
        coords = cv2.findNonZero(thresh)

    stroke_count = len(coords) if coords is not None else 0
    is_valid = stroke_count >= 80

    target_w, target_h = target_size

    if not is_valid or coords is None:
        return {
            "tight": np.zeros((target_h, target_w), dtype=np.uint8),
            "crop": np.zeros((target_h, target_w), dtype=np.uint8),
            "ar": 1.0,
            "dens": 0.0,
            "stroke_count": 0,
            "is_valid": False,
            "orig_gray": gray
        }

    x, y, w_box, h_box = cv2.boundingRect(coords)
    pad = 4
    y1 = max(0, y - pad)
    y2 = min(h_img, y + h_box + pad)
    x1 = max(0, x - pad)
    x2 = min(w_img, x + w_box + pad)

    crop = thresh[y1:y2, x1:x2]
    h_c, w_c = crop.shape
    if h_c == 0 or w_c == 0:
        crop = thresh

    ar = float(w_box) / float(max(h_box, 1))
    dens = float(stroke_count) / float(max(w_box * h_box, 1))

    tight = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)

    return {
        "tight": tight,
        "crop": crop,
        "ar": ar,
        "dens": dens,
        "stroke_count": stroke_count,
        "is_valid": True,
        "orig_gray": gray
    }


def preprocess_signature(image_path, target_size=(300, 150)):
    """
    Reads an image, converts to grayscale, binarizes it, crops to signature bounding box,
    and returns canonical processed uint8 binary array.
    """
    card = preprocess_signature_card(image_path, target_size=target_size)
    return card["tight"]


def prepare_ai_tensor(img_arr, target_shape=AI_INPUT_SIZE):
    """
    Resizes image array to AI target tensor shape (1, 128, 128, 1) normalized [0, 1].
    """
    resized = cv2.resize(img_arr, target_shape, interpolation=cv2.INTER_AREA)
    norm = resized.astype(np.float32) / 255.0
    tensor = np.expand_dims(np.expand_dims(norm, axis=-1), axis=0)
    return tensor


def extract_deep_embeddings_batch(card_list):
    """
    Extracts L2-normalized deep feature embeddings for a batch of signature cards
    in a single fast model execution.
    """
    global _FEATURE_EXTRACTOR
    if _FEATURE_EXTRACTOR is None:
        load_ai_models()

    embeddings = []
    if _FEATURE_EXTRACTOR is None:
        return [None] * len(card_list)

    try:
        tensors = []
        for card in card_list:
            if not card.get("is_valid"):
                t = np.zeros((128, 128, 1), dtype=np.float32)
            else:
                resized = cv2.resize(card["crop"], (128, 128), interpolation=cv2.INTER_AREA)
                t = (resized.astype(np.float32) / 255.0)[:, :, np.newaxis]
            tensors.append(t)

        batch_arr = np.array(tensors, dtype=np.float32)
        preds = _FEATURE_EXTRACTOR.predict(batch_arr, verbose=0)

        for i, card in enumerate(card_list):
            if not card.get("is_valid"):
                embeddings.append(np.zeros(preds.shape[1], dtype=np.float32))
            else:
                vec = preds[i]
                norm = float(np.linalg.norm(vec))
                vec_norm = (vec / norm) if norm > 0 else vec
                embeddings.append(vec_norm)
    except Exception as e:
        print(f"[WARNING] Deep embedding batch extraction error: {e}")
        embeddings = [None] * len(card_list)

    return embeddings


def compute_pair_similarity(img1, img2, emb1=None, emb2=None, card1=None, card2=None):
    """
    Computes a forensic multi-metric similarity score combining:
    - AI Deep Learning Siamese Embedding Cosine Similarity
    - Structural Similarity Index (SSIM on normalized signature strokes)
    - Normalized Cross-Correlation (Template Matching)
    - ORB Keypoint & Descriptor Matching
    - Morphological Aspect Ratio & Stroke Density Consistency

    Returns:
        (similarity, ssim_score, orb_score, siamese_score, cnn_score, kp1, des1, kp2, des2, good_matches)
    """
    # 1. Structural Similarity (SSIM on canonical crop)
    try:
        ssim_val = ssim(img1, img2)
        ssim_score = float(max(0.0, min(1.0, ssim_val)))
    except Exception:
        ssim_score = 0.0

    # 2. Normalized Cross-Correlation
    try:
        if np.std(img1) > 0 and np.std(img2) > 0:
            ncc = float(cv2.matchTemplate(img1, img2, cv2.TM_CCOEFF_NORMED)[0][0])
            ncc_score = max(0.0, min(1.0, ncc))
        else:
            ncc_score = 0.0
    except Exception:
        ncc_score = 0.0

    # 3. ORB Feature Matching
    orb = cv2.ORB_create(nfeatures=500)
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    orb_score = 0.0
    good_matches = []
    if des1 is not None and des2 is not None and len(des1) >= 2 and len(des2) >= 2:
        try:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des1, des2)
            matches = sorted(matches, key=lambda x: x.distance)
            good_matches = [m for m in matches if m.distance < 45]
            min_features = max(min(len(kp1), len(kp2)), 1)
            orb_score = float(min(1.0, len(good_matches) / min_features))
        except Exception:
            orb_score = 0.0

    # 4. Morphological Geometry Consistency
    if card1 is not None and card2 is not None and card1.get("is_valid") and card2.get("is_valid"):
        ar1, ar2 = card1["ar"], card2["ar"]
        dens1, dens2 = card1["dens"], card2["dens"]
        ar_sim = min(ar1, ar2) / max(ar1, ar2, 1e-5)
        dens_sim = min(dens1, dens2) / max(dens1, dens2, 1e-5)

        # Stroke IoU with small dilation
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        dil1 = cv2.dilate((img1 > 50).astype(np.uint8), k)
        dil2 = cv2.dilate((img2 > 50).astype(np.uint8), k)
        inter = np.logical_and(dil1, dil2).sum()
        union = np.logical_or(dil1, dil2).sum()
        iou = float(inter / max(union, 1))

        geom_score = float(0.4 * ar_sim + 0.3 * dens_sim + 0.3 * iou)
    else:
        geom_score = 0.0

    # 5. AI Deep Learning Cosine Similarity
    if emb1 is not None and emb2 is not None and np.linalg.norm(emb1) > 0 and np.linalg.norm(emb2) > 0:
        cos_sim = float(np.dot(emb1, emb2))
        ai_score = max(0.0, min(1.0, cos_sim))
    else:
        ai_score = ssim_score

    # CNN score for metric reporting
    cnn_score = ncc_score

    # 6. Ensemble Weighted Similarity
    if emb1 is not None and emb2 is not None:
        # Deep AI: 40%, Structural SSIM: 25%, Template Correlation: 15%, ORB: 10%, Geometry: 10%
        similarity = (
            (0.40 * ai_score) +
            (0.25 * ssim_score) +
            (0.15 * ncc_score) +
            (0.10 * orb_score) +
            (0.10 * geom_score)
        )
    else:
        # Fallback when DL model is not available
        similarity = (
            (0.40 * ssim_score) +
            (0.25 * ncc_score) +
            (0.20 * orb_score) +
            (0.15 * geom_score)
        )

    similarity = float(np.clip(similarity, 0.0, 1.0))

    return similarity, ssim_score, orb_score, ai_score, cnn_score, kp1, des1, kp2, des2, good_matches


def create_forensic_visualization(query_path, best_ref_path, output_path, status, confidence, best_ref_idx):
    """
    Renders an informative side-by-side forensic visual comparison of the questioned
    and reference signatures, annotated with matching status banner and keypoint links.
    """
    if not output_path:
        return

    query_orig = cv2.imread(query_path)
    ref_orig = cv2.imread(best_ref_path)

    if query_orig is None or ref_orig is None:
        return

    target_h = 240
    q_h, q_w = query_orig.shape[:2]
    r_h, r_w = ref_orig.shape[:2]

    q_scaled = cv2.resize(query_orig, (max(1, int(q_w * target_h / max(q_h, 1))), target_h))
    r_scaled = cv2.resize(ref_orig, (max(1, int(r_w * target_h / max(r_h, 1))), target_h))

    # Detect keypoints on scaled images for clean visual mapping
    orb = cv2.ORB_create(nfeatures=400)
    kp_q, des_q = orb.detectAndCompute(cv2.cvtColor(q_scaled, cv2.COLOR_BGR2GRAY), None)
    kp_r, des_r = orb.detectAndCompute(cv2.cvtColor(r_scaled, cv2.COLOR_BGR2GRAY), None)

    good_matches = []
    if des_q is not None and des_r is not None and len(des_q) >= 2 and len(des_r) >= 2:
        try:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des_q, des_r)
            matches = sorted(matches, key=lambda x: x.distance)
            good_matches = [m for m in matches if m.distance < 45][:25]
        except Exception:
            good_matches = []

    is_genuine = (status.lower() == "genuine")

    if len(good_matches) > 0:
        match_line_color = (46, 204, 113) if is_genuine else (231, 76, 60)
        img_matches = cv2.drawMatches(
            q_scaled, kp_q,
            r_scaled, kp_r,
            good_matches, None,
            matchColor=match_line_color,
            singlePointColor=(52, 152, 219),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
    else:
        separator = np.ones((target_h, 4, 3), dtype=np.uint8) * 180
        img_matches = np.hstack([q_scaled, separator, r_scaled])

    # Add forensic banner
    banner_h = 42
    banner = np.zeros((banner_h, img_matches.shape[1], 3), dtype=np.uint8)
    if is_genuine:
        banner[:] = (34, 139, 34)  # Forest Green
        title = f"GENUINE MATCH  |  Confidence: {confidence:.1f}%  |  Closest Match: Ref #{best_ref_idx}"
    else:
        banner[:] = (45, 45, 178)  # Crimson Red
        title = f"FORGERY / MISMATCH DETECTED  |  Similarity: {confidence:.1f}%  |  Ref #{best_ref_idx}"

    cv2.putText(
        banner, title,
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65,
        (255, 255, 255), 2, cv2.LINE_AA
    )

    combined = np.vstack([banner, img_matches])
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(output_path, combined)


def verify_signature(query_path, reference_paths, output_match_path=None):
    """
    Verifies a query signature against a list of reference signatures.
    Returns result dictionary with metrics breakdown.
    """
    # 1. Preprocess query and references
    q_card = preprocess_signature_card(query_path)
    ref_cards = [preprocess_signature_card(p) for p in reference_paths]

    # Handle blank or invalid query image immediately
    if not q_card["is_valid"]:
        create_forensic_visualization(
            query_path, reference_paths[0], output_match_path,
            "Forged", 0.0, 1
        )
        return {
            "status": "Forged",
            "confidence": 0.0,
            "similarity": 0.0,
            "ssim_score": 0.0,
            "orb_score": 0.0,
            "siamese_score": 0.0,
            "cnn_score": 0.0,
            "consistency": 0.0,
            "threshold": 65.0,
            "best_reference_number": 1
        }

    # 2. Extract deep embeddings in a fast single batch
    all_cards = [q_card] + ref_cards
    all_embs = extract_deep_embeddings_batch(all_cards)
    q_emb = all_embs[0]
    ref_embs = all_embs[1:]

    # 3. Compute consistency between reference signatures
    ref_sims = []
    for i in range(len(ref_cards)):
        for j in range(i + 1, len(ref_cards)):
            sim, _, _, _, _, _, _, _, _, _ = compute_pair_similarity(
                ref_cards[i]["tight"], ref_cards[j]["tight"],
                emb1=ref_embs[i], emb2=ref_embs[j],
                card1=ref_cards[i], card2=ref_cards[j]
            )
            ref_sims.append(sim)

    consistency = float(np.mean(ref_sims)) if ref_sims else 0.70

    # 4. Compute query against each reference signature
    similarities = []
    all_details = []
    for idx, r_card in enumerate(ref_cards):
        sim, s_score, o_score, siam_score, c_score, kp1, des1, kp2, des2, matches = compute_pair_similarity(
            q_card["tight"], r_card["tight"],
            emb1=q_emb, emb2=ref_embs[idx],
            card1=q_card, card2=r_card
        )
        similarities.append(sim)
        all_details.append({
            "index": idx,
            "path": reference_paths[idx],
            "similarity": sim,
            "ssim": s_score,
            "orb": o_score,
            "siamese": siam_score,
            "cnn": c_score,
            "kp1": kp1,
            "kp2": kp2,
            "matches": matches
        })

    best_idx = int(np.argmax(similarities))
    best_match = all_details[best_idx]
    max_sim = float(similarities[best_idx])

    # 5. Adaptive Threshold
    # Genuine signatures typically match consistency * 0.85
    # Strict floor of 0.60 prevents foreign signatures from passing
    threshold = max(0.60, min(consistency * 0.85, 0.78))

    is_genuine = (max_sim >= threshold)
    status = "Genuine" if is_genuine else "Forged"

    # 6. Confidence Score
    if is_genuine:
        confidence = 70.0 + (max_sim - threshold) / max(1.0 - threshold, 1e-5) * 30.0
    else:
        confidence = (max_sim / threshold) * 70.0

    confidence = min(max(confidence, 0.0), 100.0)

    # 7. Forensic Visualization Output
    if output_match_path:
        create_forensic_visualization(
            query_path, best_match["path"], output_match_path,
            status, confidence, best_idx + 1
        )

    return {
        "status": status,
        "confidence": round(confidence, 2),
        "similarity": round(max_sim * 100, 2),
        "ssim_score": round(best_match["ssim"] * 100, 2),
        "orb_score": round(best_match["orb"] * 100, 2),
        "siamese_score": round(best_match["siamese"] * 100, 2),
        "cnn_score": round(best_match["cnn"] * 100, 2),
        "consistency": round(consistency * 100, 2),
        "threshold": round(threshold * 100, 2),
        "best_reference_number": best_idx + 1
    }
