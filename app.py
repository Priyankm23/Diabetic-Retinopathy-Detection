# ── Diabetic Retinopathy Detection App ──────────────────────────────────────
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import io

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "DR Detection",
    page_icon  = "👁️",
    layout     = "wide"
)

# ── Medical descriptions for each class ─────────────────────────────────────
CLASS_INFO = {
    "Mild": {
        "icon"       : "🟡",
        "severity"   : "Mild",
        "color"      : "#FFF3CD",
        "border"     : "#FFC107",
        "description": "Early stage diabetic retinopathy. Tiny balloon-like swellings "
                       "called microaneurysms appear in the blood vessels of the retina.",
        "action"     : "Schedule a follow-up eye exam within 12 months. "
                       "Maintain good blood sugar control.",
        "risk"       : "Low Risk"
    },
    "Moderate": {
        "icon"       : "🟠",
        "severity"   : "Moderate",
        "color"      : "#FFE5D0",
        "border"     : "#FF6B35",
        "description": "Some blood vessels that nourish the retina are blocked. "
                       "More widespread changes including hemorrhages and exudates.",
        "action"     : "See an ophthalmologist within 6 months. "
                       "Strict blood sugar and blood pressure control required.",
        "risk"       : "Moderate Risk"
    },
    "No_DR": {
        "icon"       : "🟢",
        "severity"   : "No DR",
        "color"      : "#D4EDDA",
        "border"     : "#28A745",
        "description": "No signs of diabetic retinopathy detected. "
                       "The retina appears healthy with no visible abnormalities.",
        "action"     : "Continue regular annual eye exams. "
                       "Maintain good diabetes management.",
        "risk"       : "No Risk"
    },
    "Proliferate_DR": {
        "icon"       : "🔴",
        "severity"   : "Proliferative DR",
        "color"      : "#F8D7DA",
        "border"     : "#DC3545",
        "description": "Advanced stage. New fragile blood vessels grow abnormally "
                       "on the retina and into the vitreous. High risk of vision loss.",
        "action"     : "⚠️ URGENT: See a retina specialist immediately. "
                       "Treatment such as laser surgery or injections may be required.",
        "risk"       : "Very High Risk"
    },
    "Severe": {
        "icon"       : "🔴",
        "severity"   : "Severe",
        "color"      : "#F8D7DA",
        "border"     : "#DC3545",
        "description": "Many blood vessels are blocked, depriving the retina of blood supply. "
                       "Large areas of the retina are damaged with widespread hemorrhages.",
        "action"     : "⚠️ URGENT: See an ophthalmologist within 2-4 weeks. "
                       "Risk of progression to proliferative DR is high.",
        "risk"       : "High Risk"
    }
}

CLASS_NAMES = ["Mild", "Moderate", "No_DR", "Proliferate_DR", "Severe"]

# ── Load model (cached so it only loads once) ────────────────────────────────
# @st.cache_resource tells streamlit to load the model only once
# and reuse it for every user interaction
# without this the model would reload on every button click — very slow
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("model/best_model_phase2.keras")
    return model

# ── Grad-CAM function ────────────────────────────────────────────────────────
def make_gradcam(img_array, model):
    # find last conv layer automatically
    last_conv_layer = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer.name
            break

    # create spy model
    grad_model = tf.keras.models.Model(
        inputs  = model.inputs,
        outputs = [model.get_layer(last_conv_layer).output, model.output]
    )

    with tf.GradientTape() as tape:
        outputs      = grad_model(img_array)
        conv_outputs = outputs[0]        # EagerTensor directly
        predictions  = outputs[1][0]     # ← outputs[1] is a list, [0] gets the tensor

        pred_numpy    = predictions.numpy()           # now works correctly
        pred_index    = int(np.argmax(pred_numpy[0]))
        class_channel = predictions[:, pred_index]

    grads        = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap      = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap      = tf.squeeze(heatmap)
    heatmap      = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy(), pred_numpy

def overlay_heatmap(original_img, heatmap, alpha=0.5):
    # resize heatmap smoothly
    heatmap_resized = cv2.resize(
        heatmap,
        (original_img.shape[1], original_img.shape[0]),
        interpolation=cv2.INTER_CUBIC
    )

    # create black border mask
    gray    = cv2.cvtColor(original_img, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    mask    = cv2.GaussianBlur(mask.astype(np.float32), (21, 21), 0) / 255.0

    # instead of JET colormap which causes color confusion
    # we create a simple RED overlay where intensity = heatmap value
    # high heatmap value → strong red tint
    # low heatmap value  → no tint, original image shows through
    red_overlay        = np.zeros_like(original_img, dtype=np.float32)
    red_overlay[:,:,0] = heatmap_resized * 255  # red channel
    red_overlay[:,:,1] = 0                       # no green
    red_overlay[:,:,2] = 0                       # no blue

    # blend: where heatmap is high → more red overlay
    #        where heatmap is low  → more original image
    heatmap_3ch = np.stack([heatmap_resized]*3, axis=-1)
    overlaid    = (red_overlay * heatmap_3ch * alpha +
                   original_img.astype(np.float32) * (1 - heatmap_3ch * alpha))

    # apply border mask — black areas stay black
    mask_3ch = np.stack([mask]*3, axis=-1)
    overlaid = overlaid * mask_3ch

    return np.uint8(np.clip(overlaid, 0, 255))  


def preprocess_image(uploaded_file):
    # convert uploaded file to numpy array for model
    img        = Image.open(uploaded_file).convert("RGB")
    img        = img.resize((224, 224))
    img_array  = np.array(img, dtype=np.float32)
    # keep 0-255 range — EfficientNet handles normalization internally
    return img_array, img

def plot_intensity_histogram(img_array):
    # Step 1: create retinal mask to ignore black border
    gray           = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    _, retina_mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)

    # Step 2: extract only retinal pixels (ignore black border)
    # flatten = convert 2D array to 1D list of pixel values
    retinal_pixels = gray[retina_mask > 0].flatten()

    # Step 3: plot histogram
    # histogram = bar chart showing how many pixels
    # exist at each brightness level (0=black to 255=white)
    #
    # What different histogram shapes mean:
    # peaks on LEFT  = many dark pixels = hemorrhages present
    # peaks on RIGHT = many bright pixels = exudates/optic disc
    # wide spread    = lots of variation = more severe DR
    # narrow peak    = uniform retina = healthier eye

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.hist(
        retinal_pixels,
        bins       = 64,        # 64 bars from 0 to 255
        color      = 'tomato',
        alpha      = 0.7,
        edgecolor  = 'none'
    )

    # add vertical lines showing key zones
    ax.axvspan(0,   80,  alpha=0.1, color='red',    label='Dark (hemorrhages)')
    ax.axvspan(80,  180, alpha=0.1, color='green',  label='Mid (normal tissue)')
    ax.axvspan(180, 255, alpha=0.1, color='yellow', label='Bright (exudates)')

    ax.set_xlabel("Pixel Brightness (0=dark, 255=bright)")
    ax.set_ylabel("Pixel Count")
    ax.set_title("Retinal Intensity Distribution")
    ax.legend(fontsize=6)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    # convert plot to image for streamlit
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    plt.close()

    # compute zone percentages
    dark_pct   = np.sum(retinal_pixels < 80)  / len(retinal_pixels) * 100
    mid_pct    = np.sum((retinal_pixels >= 80) &
                        (retinal_pixels < 180)) / len(retinal_pixels) * 100
    bright_pct = np.sum(retinal_pixels >= 180) / len(retinal_pixels) * 100

    return buf, dark_pct, mid_pct, bright_pct


# ── Task 2: Brightness Map ────────────────────────────────────────────────────
# Goal: highlight bright regions (exudates, optic disc)
#       and dark regions (hemorrhages)
# Concepts: color space conversion, thresholding, morphology
def brightness_map(img_array):

    # Step 1: convert to grayscale
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    # Step 2: create retinal mask to ignore black borders
    _, retina_mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)

    # Step 3: CLAHE — enhances local contrast
    # makes subtle brightness differences more visible
    # clipLimit=2.0 prevents over-amplifying noise
    clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Step 4: find BRIGHT regions (above 180 brightness)
    # bright regions = optic disc, hard exudates
    _, bright_mask = cv2.threshold(enhanced, 180, 255, cv2.THRESH_BINARY)

    # Step 5: find DARK regions (below 60 brightness)
    # dark regions = hemorrhages, microaneurysms
    _, dark_mask = cv2.threshold(enhanced, 60, 255, cv2.THRESH_BINARY_INV)

    # Step 6: apply retinal mask to both
    # removes false detections in black border area
    bright_mask = cv2.bitwise_and(bright_mask, retina_mask)
    dark_mask   = cv2.bitwise_and(dark_mask,   retina_mask)

    # Step 7: morphological opening
    # removes tiny noise dots that are too small to be real lesions
    # MORPH_OPEN = erosion then dilation
    kernel      = np.ones((5, 5), np.uint8)
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, kernel)
    dark_mask   = cv2.morphologyEx(dark_mask,   cv2.MORPH_OPEN, kernel)

    # Step 8: color the regions on original image
    result = img_array.copy()

    # bright regions → yellow highlight
    result[bright_mask > 0] = [255, 255, 0]

    # dark regions → red highlight
    # but only where retina exists (not border)
    dark_only = cv2.bitwise_and(dark_mask, retina_mask)
    result[dark_only > 0] = [255, 0, 0]

    # count pixels in each region
    bright_pixels = np.sum(bright_mask > 0)
    dark_pixels   = np.sum(dark_only   > 0)

    return result, bright_pixels, dark_pixels


# ── Task 3: Edge Detection ────────────────────────────────────────────────────
# Goal: detect edges of blood vessels and lesion boundaries
# Concepts: Canny edge detection, Gaussian blur, morphology
def detect_edges(img_array):

    # Step 1: use green channel
    # blood vessels are most visible in green channel
    # because hemoglobin absorbs green light
    green = img_array[:, :, 1]

    # Step 2: create retinal mask
    gray           = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    _, retina_mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)

    # Step 3: CLAHE to enhance vessel contrast
    clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(green)

    # Step 4: Gaussian blur before Canny
    # Canny is sensitive to noise
    # blur first to reduce false edges from noise
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

    # Step 5: Canny Edge Detection
    # most famous edge detection algorithm in CV
    # finds rapid brightness changes = edges
    # threshold1=30 = lower threshold (weak edges)
    # threshold2=90 = upper threshold (strong edges)
    # edges between 30-90 kept only if connected to strong edge
    edges = cv2.Canny(blurred, threshold1=30, threshold2=90)

    # Step 6: apply retinal mask
    # removes edges detected at black border
    edges = cv2.bitwise_and(edges, retina_mask)

    # Step 7: create colored edge overlay on original image
    result         = img_array.copy()
    # where edge is detected → color that pixel cyan
    result[edges > 0] = [0, 255, 255]

    # count edge pixels
    edge_pixels = np.sum(edges > 0)
    edge_density = (edge_pixels / np.sum(retina_mask > 0)) * 100

    return result, edge_density


# ── App UI ───────────────────────────────────────────────────────────────────
def main():
    # header
    st.title("👁️ Diabetic Retinopathy Detection")
    st.markdown(
        "Upload a retinal fundus image to detect the presence and "
        "severity of diabetic retinopathy using deep learning."
    )
    st.divider()

    # load model
    with st.spinner("Loading model..."):
        model = load_model()

    # sidebar info
    with st.sidebar:
        st.header("About")
        st.markdown("""
        This app uses an **EfficientNetB0** model trained on 38,000 
        retinal images to classify diabetic retinopathy severity.
        
        **Classes:**
        - 🟢 No DR
        - 🟡 Mild
        - 🟠 Moderate  
        - 🔴 Severe
        - 🔴 Proliferative DR
        
        **Model Performance:**
        - Mild recall:        88.4%
        - Moderate recall:    86.6%
        - Proliferate recall: 96.5%
        - Severe recall:      91.5%
        """)

        st.divider()
        st.markdown("""
        **⚠️ Disclaimer**
        
        This tool is for educational purposes only. 
        Always consult a qualified ophthalmologist 
        for medical diagnosis.
        """)

    # file uploader
    uploaded_file = st.file_uploader(
        "Upload a retinal fundus image",
        type=["jpg", "jpeg", "png"],
        help="Upload a clear retinal fundus photograph"
    )

    if uploaded_file is not None:

        # preprocess
        img_array, original_pil = preprocess_image(uploaded_file)
        img_batch = np.expand_dims(img_array, axis=0)

        # run prediction + gradcam
        with st.spinner("Analyzing image..."):
            heatmap, predictions = make_gradcam(img_batch, model)
            overlaid             = overlay_heatmap(img_array.astype(np.uint8), heatmap)

        pred_idx    = np.argmax(predictions[0])
        pred_class  = CLASS_NAMES[pred_idx]
        confidence  = predictions[0][pred_idx] * 100
        class_info  = CLASS_INFO[pred_class]

        st.divider()

        # ── Row 1: Images side by side ───────────────────────────────────────
        st.subheader("Image Analysis")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Original Image**")
            st.image(original_pil, use_container_width=True)

        with col2:
            st.markdown("**Grad-CAM Heatmap**")
            # heatmap only — colored
            heatmap_display = cv2.resize(heatmap, (224, 224), interpolation=cv2.INTER_CUBIC)
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(heatmap_display, cmap='jet')
            ax.axis('off')
            plt.tight_layout(pad=0)
            buf = io.BytesIO()
            plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
            buf.seek(0)
            plt.close()
            st.image(buf, use_container_width=True)

        with col3:
            st.markdown("**Overlay — Where Model Looked**")
            st.image(overlaid, use_container_width=True)

        st.caption(
            "🔴 Red/Orange = areas the model focused on most  |  "
            "🔵 Blue = areas the model ignored"
        )

        st.divider()

        # ── Row 2: Prediction result ─────────────────────────────────────────
        st.subheader("Prediction Result")

        # confidence bar for all classes
        col_result, col_chart = st.columns([1, 1])

        with col_result:
            # main prediction card
            st.markdown(
                f"""
                <div style="
                    background-color: {class_info['color']};
                    border-left: 6px solid {class_info['border']};
                    padding: 20px;
                    border-radius: 8px;
                    margin-bottom: 16px;
                ">
                    <h2 style="margin:0">{class_info['icon']} {class_info['severity']}</h2>
                    <p style="margin:4px 0; font-size:18px">
                        <b>Confidence: {confidence:.1f}%</b>
                    </p>
                    <p style="margin:4px 0">
                        <b>Risk Level:</b> {class_info['risk']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col_chart:
            # confidence bar chart for all 5 classes
            st.markdown("**Confidence per class:**")
            for i, (cls, prob) in enumerate(zip(CLASS_NAMES, predictions[0])):
                display_name = CLASS_INFO[cls]['severity']
                bar_color    = "🟢" if i == pred_idx else "⬜"
                st.markdown(f"{bar_color} **{display_name}**")
                st.progress(float(prob), text=f"{prob*100:.1f}%")

        st.divider()
        st.subheader("🔬 Classical CV Analysis")

        img_np = np.array(original_pil)

        col_boundary, col_brightness, col_edges = st.columns(3)

        with col_boundary:
            st.markdown("**Intensity Histogram**")
            hist_buf, dark_pct, mid_pct, bright_pct = plot_intensity_histogram(img_np)
            st.image(hist_buf, use_container_width=True)
            st.caption(
                f"🔴 Dark pixels (hemorrhages): {dark_pct:.1f}% | "
                f"🟢 Mid pixels (normal): {mid_pct:.1f}% | "
                f"🟡 Bright pixels (exudates): {bright_pct:.1f}%"
            )

        with col_brightness:
            st.markdown("**Brightness Map**")
            brightness_result, bright_px, dark_px = brightness_map(img_np)
            st.image(brightness_result, use_container_width=True)
            st.caption(
                f"🟡 Yellow = bright regions (exudates/optic disc): {bright_px} pixels | "
                f"🔴 Red = dark regions (hemorrhages): {dark_px} pixels"
            )

        with col_edges:
            st.markdown("**Edge Detection (Canny)**")
            edge_result, edge_density = detect_edges(img_np)
            st.image(edge_result, use_container_width=True)
            st.caption(
                f"Cyan = detected edges (vessel walls + lesion boundaries) | "
                f"Edge density: {edge_density:.1f}%"
            )
            
        st.divider()
            
        # ── Row 3: Medical information ───────────────────────────────────────
        st.subheader("Medical Information")

        col_desc, col_action = st.columns(2)

        with col_desc:
            st.markdown("**What this means:**")
            st.info(class_info['description'])

        with col_action:
            st.markdown("**Recommended action:**")
            if pred_class in ["Proliferate_DR", "Severe"]:
                st.error(class_info['action'])
            elif pred_class == "Moderate":
                st.warning(class_info['action'])
            elif pred_class == "Mild":
                st.warning(class_info['action'])
            else:
                st.success(class_info['action'])

        st.divider()
        st.caption(
            "⚠️ This tool is for educational purposes only. "
            "Always consult a qualified ophthalmologist for medical diagnosis."
        )

    else:
        # show placeholder when no image uploaded
        st.info("👆 Upload a retinal fundus image above to get started")

        # show sample of what app does
        st.markdown("### What this app does:")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**1. Classify**")
            st.markdown("Detects which of 5 DR severity levels is present in the retinal image")
        with c2:
            st.markdown("**2. Visualize**")
            st.markdown("Shows exactly which part of the retina the model focused on using Grad-CAM")
        with c3:
            st.markdown("**3. Explain**")
            st.markdown("Provides medical description and recommended next steps for each prediction")

if __name__ == "__main__":
    main()
