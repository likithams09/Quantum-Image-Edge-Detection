import streamlit as st
import numpy as np
import io
import urllib.request
import time
import socket
from PIL import Image, ImageFilter, ImageOps, ImageEnhance
from pathlib import Path

st.set_page_config(
    page_title="Quantum Image Processing Workbench",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #080D19;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background: #101827;
    border-right: 1px solid #26364D;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #F8FAFC;
}

.sub-title {
    color: #94A3B8;
    font-size: 14px;
    margin-bottom: 24px;
}

.section {
    font-size: 22px;
    font-weight: 700;
    color: #F8FAFC;
    margin: 20px 0 15px 0;
}

[data-testid="stMetric"] {
    background: #131E30;
    border: 1px solid #26364D;
    padding: 16px;
    border-radius: 12px;
}

.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg,#2563EB,#7C3AED);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    width: 100%;
    min-height: 42px;
}

div[data-testid="stFileUploader"] {
    background: #131E30;
    border: 1px dashed #475569;
    border-radius: 12px;
    padding: 12px;
}

hr {
    border-color: #26364D;
}

/* FIX STREAMLIT ALERT AND MESSAGE VISIBILITY */
[data-testid="stAlert"] {
    background-color: #1E293B !important;
    border: 1px solid #38BDF8 !important;
    border-radius: 10px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #F8FAFC !important;
}

/* INFO MESSAGE */
.stAlert [data-testid="stMarkdownContainer"] {
    color: #F8FAFC !important;
}

/* SUCCESS MESSAGE */
[data-testid="stAlert"][kind="success"] {
    background-color: #123524 !important;
}

/* WARNING MESSAGE */
[data-testid="stAlert"][kind="warning"] {
    background-color: #422D0B !important;
}

/* ERROR MESSAGE */
[data-testid="stAlert"][kind="error"] {
    background-color: #451A1A !important;
}

/* QUANTUM ENGINE TEXT */
h1, h2, h3, h4 {
    color: #FFFFFF !important;
}

p, span, label, li {
    color: #E2E8F0;
}

/* FILE UPLOADER TEXT */
[data-testid="stFileUploader"] * {
    color: #F8FAFC !important;
}

/* BUTTON TEXT */
.stButton button {
    color: #FFFFFF !important;
}

/* INPUT LABELS */
.stTextInput label,
.stSelectbox label,
.stFileUploader label {
    color: #F8FAFC !important;
}

/* BLACK FONT INSIDE LIGHT-COLOURED BOXES */
[data-testid="stAlert"] *,
[data-testid="stStatusWidget"] *,
[data-testid="stCode"] *,
.stCodeBlock *,
pre,
pre code {
    color: #000000 !important;
}

/* Light information and status containers */
[data-testid="stAlert"],
[data-testid="stStatusWidget"] {
    color: #000000 !important;
}

/* Text inside bordered containers */
[data-testid="stVerticalBlockBorderWrapper"] p,
[data-testid="stVerticalBlockBorderWrapper"] span,
[data-testid="stVerticalBlockBorderWrapper"] label {
    color: #000000 !important;
}

/* File paths and code text */
code {
    color: #000000 !important;
}
</style>
""", unsafe_allow_html=True)


def load_uploaded_image(uploaded):
    image = Image.open(uploaded)
    return ImageOps.exif_transpose(image).convert("RGB")


def load_external_image(url):
    if not url.startswith(("https://", "http://")):
        raise ValueError("Enter a valid HTTP or HTTPS image URL.")

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    with urllib.request.urlopen(request, timeout=15) as response:
        data = response.read(10 * 1024 * 1024 + 1)

    if len(data) > 10 * 1024 * 1024:
        raise ValueError("Image exceeds the 10 MB limit.")

    image = Image.open(io.BytesIO(data))
    return ImageOps.exif_transpose(image).convert("RGB")


def process_image(image, threshold, contrast, blur):
    start = time.perf_counter()

    gray = ImageOps.grayscale(image)

    if blur > 0:
        gray = gray.filter(ImageFilter.GaussianBlur(blur))

    enhanced = ImageEnhance.Contrast(gray).enhance(contrast)

    edge = enhanced.filter(ImageFilter.FIND_EDGES)

    array = np.array(edge)
    result_array = np.where(array >= threshold, 255, 0).astype(np.uint8)

    result = Image.fromarray(result_array)

    elapsed = (time.perf_counter() - start) * 1000

    return gray, edge, result, elapsed


def get_png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def quantum_module_status():
    root = Path(__file__).parent
    candidates = [
        root / "src" / "quantum" / "quantum_edge_detection.py",
        root / "quantum_edge_detection.py"
    ]
    return [str(path.relative_to(root)) for path in candidates if path.exists()]


# ---------------- SESSION STATE ----------------

if "current_image" not in st.session_state:
    st.session_state.current_image = None

if "image_name" not in st.session_state:
    st.session_state.image_name = ""

if "processed" not in st.session_state:
    st.session_state.processed = None


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## ⚛️ QUANTUM WORKBENCH")
    st.caption("IMAGE PROCESSING LABORATORY")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Image Workbench",
            "Results & Analytics",
            "Quantum Engine"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Upload Image")

    uploaded = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg", "bmp", "webp"]
    )

    if uploaded is not None:
        try:
            st.session_state.current_image = load_uploaded_image(uploaded)
            st.session_state.image_name = uploaded.name
        except Exception as e:
            st.error(str(e))

    st.markdown("### External Image URL")

    image_url = st.text_input(
        "Paste image URL",
        placeholder="https://example.com/image.jpg"
    )

    if st.button("Load Image URL"):
        try:
            if not image_url.strip():
                st.warning("Enter an image URL.")
            else:
                st.session_state.current_image = load_external_image(
                    image_url.strip()
                )
                st.session_state.image_name = "External Image"
                st.session_state.processed = None
                st.success("Image loaded!")
        except Exception as e:
            st.error(f"Unable to load image: {e}")

    st.divider()
    st.markdown("### Processing Parameters")

    threshold = st.slider(
        "Edge Threshold",
        10, 250, 80, 5
    )

    contrast = st.slider(
        "Contrast",
        0.5, 3.0, 1.5, 0.1
    )

    blur = st.slider(
        "Noise Reduction",
        0.0, 3.0, 0.0, 0.5
    )

    st.divider()
    st.caption("Application status")

    if st.session_state.current_image is not None:
        st.success("Image ready")
    else:
        st.info("Waiting for image")


# ---------------- HEADER ----------------

left, right = st.columns([2, 1])

with left:
    st.markdown(
        '<div class="main-title">⚛️ Quantum Image Processing</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sub-title">Interactive image analysis, edge detection and quantum experiment workspace</div>',
        unsafe_allow_html=True
    )

with right:
    search = st.text_input(
        "Search features",
        placeholder="Search upload, edge, analytics, quantum..."
    )

if search:
    features = [
        "Image Upload",
        "External Image URL",
        "Image Preview",
        "Grayscale Conversion",
        "Edge Detection",
        "Image Analytics",
        "Download Results",
        "Quantum Engine"
    ]
    matches = [x for x in features if search.lower() in x.lower()]
    if matches:
        st.info("Matching features: " + " | ".join(matches))
    else:
        st.warning("No matching feature found.")

st.divider()


# ---------------- IMAGE WORKBENCH ----------------

if page == "Image Workbench":

    st.markdown(
        '<div class="section">Image Processing Workspace</div>',
        unsafe_allow_html=True
    )

    image = st.session_state.current_image

    if image is None:
        st.info("Upload an image or provide an external image URL using the sidebar.")

        st.markdown("### Supported formats")
        st.write("PNG · JPG · JPEG · BMP · WEBP")

    else:
        width, height = image.size

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Image Width", f"{width}px")
        c2.metric("Image Height", f"{height}px")
        c3.metric("Total Pixels", f"{width * height:,}")
        c4.metric("File Source", st.session_state.image_name[:18])

        st.divider()

        st.markdown("### Original Image")
        st.image(image, use_container_width=True)

        if st.button("⚡ RUN EDGE DETECTION", key="process"):

            with st.spinner("Processing image..."):
                gray, raw_edges, result, elapsed = process_image(
                    image,
                    threshold,
                    contrast,
                    blur
                )

                st.session_state.processed = {
                    "gray": gray,
                    "raw": raw_edges,
                    "result": result,
                    "time": elapsed,
                    "threshold": threshold
                }

            st.success("Image processing completed!")

        if st.session_state.processed is not None:
            result_data = st.session_state.processed

            st.divider()
            st.markdown("### Processing Results")

            a, b, c = st.columns(3)

            with a:
                st.image(
                    result_data["gray"],
                    caption="Grayscale",
                    use_container_width=True
                )

            with b:
                st.image(
                    result_data["raw"],
                    caption="Edge Response",
                    use_container_width=True
                )

            with c:
                st.image(
                    result_data["result"],
                    caption="Final Edge Detection",
                    use_container_width=True
                )

            st.metric(
                "Processing Time",
                f'{result_data["time"]:.2f} ms'
            )

            st.download_button(
                "Download Edge Detection Image",
                get_png_bytes(result_data["result"]),
                "edge_detection_result.png",
                "image/png"
            )


# ---------------- RESULTS & ANALYTICS ----------------

elif page == "Results & Analytics":

    st.markdown(
        '<div class="section">Image Analysis & Performance</div>',
        unsafe_allow_html=True
    )

    if st.session_state.processed is None:
        st.info("Process an image in the Image Workbench to see analytics.")

    else:
        data = st.session_state.processed
        image = st.session_state.current_image
        edges = np.array(data["result"])

        total = edges.size
        edge_pixels = int(np.count_nonzero(edges))
        background_pixels = total - edge_pixels
        percentage = (edge_pixels / total) * 100 if total else 0

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Pixels", f"{total:,}")
        c2.metric("Edge Pixels", f"{edge_pixels:,}")
        c3.metric("Background Pixels", f"{background_pixels:,}")
        c4.metric("Edge Density", f"{percentage:.2f}%")

        st.divider()

        st.markdown("### Edge Pixel Distribution")

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 3))
        ax.bar(
            ["Edge Pixels", "Background Pixels"],
            [edge_pixels, background_pixels]
        )
        ax.set_ylabel("Number of Pixels")
        ax.set_title("Detected Edge Distribution")
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("### Processing Configuration")

        st.write("**Source:**", st.session_state.image_name)
        st.write("**Threshold:**", data["threshold"])
        st.write("**Processing Time:**", f'{data["time"]:.2f} ms')
        st.write("**Image Dimensions:**", f"{image.width} × {image.height}")

        st.divider()

        st.markdown("### Export Results")

        col1, col2 = st.columns(2)

        with col1:
            st.download_button(
                "Download Processed Image",
                get_png_bytes(data["result"]),
                "processed_edges.png",
                "image/png"
            )

        with col2:
            report = (
                "IMAGE PROCESSING REPORT\n"
                "----------------------\n"
                f"Image: {st.session_state.image_name}\n"
                f"Width: {image.width}\n"
                f"Height: {image.height}\n"
                f"Total Pixels: {total}\n"
                f"Edge Pixels: {edge_pixels}\n"
                f"Background Pixels: {background_pixels}\n"
                f"Edge Density: {percentage:.2f}%\n"
                f"Threshold: {data['threshold']}\n"
                f"Processing Time: {data['time']:.2f} ms\n"
                "\nMethod: Classical FIND_EDGES baseline\n"
            )

            st.download_button(
                "Download Analysis Report",
                report,
                "image_analysis_report.txt",
                "text/plain"
            )


# ---------------- QUANTUM ENGINE ----------------

elif page == "Quantum Engine":

    st.markdown(
        '<div class="section">Quantum Processing Engine</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Inspect the availability of the project's quantum implementation "
        "and its experiment modules."
    )

    modules = quantum_module_status()

    if modules:
        st.success("Quantum implementation files detected.")

        for module in modules:
            st.code(module)

    else:
        st.warning(
            "Quantum implementation file was not found at the expected "
            "locations. Check the src/quantum folder."
        )

    st.divider()

    st.markdown("### Experiment Information")

    st.write("**Framework:** Qiskit")
    st.write("**Experiment:** Quantum Image Edge Detection")
    st.write("**Execution:** Depends on the project's Qiskit implementation")

    st.info(
        "The current image-processing results are generated by the classical "
        "baseline. Quantum measurements and circuit results must come from "
        "the actual quantum implementation. No simulated quantum result "
        "is fabricated by this dashboard."
    )

    st.markdown("### Quantum Source Files")

    root = Path(__file__).parent
    quantum_dir = root / "src" / "quantum"

    if quantum_dir.exists():
        for file in quantum_dir.glob("*.py"):
            st.write("📄", file.name)
    else:
        st.warning("The src/quantum directory was not found.")


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#64748B;padding:15px;">
        Quantum Image Processing Workbench · Python · Streamlit · Qiskit
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("""
<style>
.stApp {
    background-color: #080E1B;
    color: #F8FAFC;
}

h1, h2, h3, h4, h5 {
    color: #FFFFFF !important;
}

p, span, label, li {
    color: #E2E8F0;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stSidebar"] * {
    color: #F8FAFC !important;
}

[data-testid="stMetricValue"] {
    color: #38BDF8 !important;
}

[data-testid="stMetricLabel"] {
    color: #CBD5E1 !important;
}

[data-testid="stFileUploader"] {
    background-color: #172033;
    border: 1px dashed #38BDF8;
    border-radius: 12px;
    padding: 15px;
}

.stButton > button {
    background-color: #2563EB;
    color: white !important;
    border-radius: 8px;
    border: none;
}

.stTabs [data-baseweb="tab"] {
    color: white !important;
}

/* FIX STREAMLIT ALERT AND MESSAGE VISIBILITY */
[data-testid="stAlert"] {
    background-color: #1E293B !important;
    border: 1px solid #38BDF8 !important;
    border-radius: 10px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #F8FAFC !important;
}

/* INFO MESSAGE */
.stAlert [data-testid="stMarkdownContainer"] {
    color: #F8FAFC !important;
}

/* SUCCESS MESSAGE */
[data-testid="stAlert"][kind="success"] {
    background-color: #123524 !important;
}

/* WARNING MESSAGE */
[data-testid="stAlert"][kind="warning"] {
    background-color: #422D0B !important;
}

/* ERROR MESSAGE */
[data-testid="stAlert"][kind="error"] {
    background-color: #451A1A !important;
}

/* QUANTUM ENGINE TEXT */
h1, h2, h3, h4 {
    color: #FFFFFF !important;
}

p, span, label, li {
    color: #E2E8F0;
}

/* FILE UPLOADER TEXT */
[data-testid="stFileUploader"] * {
    color: #F8FAFC !important;
}

/* BUTTON TEXT */
.stButton button {
    color: #FFFFFF !important;
}

/* INPUT LABELS */
.stTextInput label,
.stSelectbox label,
.stFileUploader label {
    color: #F8FAFC !important;
}

/* BLACK FONT INSIDE LIGHT-COLOURED BOXES */
[data-testid="stAlert"] *,
[data-testid="stStatusWidget"] *,
[data-testid="stCode"] *,
.stCodeBlock *,
pre,
pre code {
    color: #000000 !important;
}

/* Light information and status containers */
[data-testid="stAlert"],
[data-testid="stStatusWidget"] {
    color: #000000 !important;
}

/* Text inside bordered containers */
[data-testid="stVerticalBlockBorderWrapper"] p,
[data-testid="stVerticalBlockBorderWrapper"] span,
[data-testid="stVerticalBlockBorderWrapper"] label {
    color: #000000 !important;
}

/* File paths and code text */
code {
    color: #000000 !important;
}
</style>
""", unsafe_allow_html=True)


# FIX: Improve visibility of Streamlit information and warning boxes
st.markdown("""
<style>
/* Information, warning and success boxes */
[data-testid="stAlert"] {
    background-color: #172033 !important;
    border: 1px solid #38BDF8 !important;
    border-radius: 12px !important;
}

/* Make alert text readable */
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #F8FAFC !important;
    opacity: 1 !important;
}

/* Alert icons */
[data-testid="stAlert"] svg {
    color: #38BDF8 !important;
    fill: #38BDF8 !important;
}

/* FIX STREAMLIT ALERT AND MESSAGE VISIBILITY */
[data-testid="stAlert"] {
    background-color: #1E293B !important;
    border: 1px solid #38BDF8 !important;
    border-radius: 10px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #F8FAFC !important;
}

/* INFO MESSAGE */
.stAlert [data-testid="stMarkdownContainer"] {
    color: #F8FAFC !important;
}

/* SUCCESS MESSAGE */
[data-testid="stAlert"][kind="success"] {
    background-color: #123524 !important;
}

/* WARNING MESSAGE */
[data-testid="stAlert"][kind="warning"] {
    background-color: #422D0B !important;
}

/* ERROR MESSAGE */
[data-testid="stAlert"][kind="error"] {
    background-color: #451A1A !important;
}

/* QUANTUM ENGINE TEXT */
h1, h2, h3, h4 {
    color: #FFFFFF !important;
}

p, span, label, li {
    color: #E2E8F0;
}

/* FILE UPLOADER TEXT */
[data-testid="stFileUploader"] * {
    color: #F8FAFC !important;
}

/* BUTTON TEXT */
.stButton button {
    color: #FFFFFF !important;
}

/* INPUT LABELS */
.stTextInput label,
.stSelectbox label,
.stFileUploader label {
    color: #F8FAFC !important;
}

/* BLACK FONT INSIDE LIGHT-COLOURED BOXES */
[data-testid="stAlert"] *,
[data-testid="stStatusWidget"] *,
[data-testid="stCode"] *,
.stCodeBlock *,
pre,
pre code {
    color: #000000 !important;
}

/* Light information and status containers */
[data-testid="stAlert"],
[data-testid="stStatusWidget"] {
    color: #000000 !important;
}

/* Text inside bordered containers */
[data-testid="stVerticalBlockBorderWrapper"] p,
[data-testid="stVerticalBlockBorderWrapper"] span,
[data-testid="stVerticalBlockBorderWrapper"] label {
    color: #000000 !important;
}

/* File paths and code text */
code {
    color: #000000 !important;
}
</style>
""", unsafe_allow_html=True)


# Dashboard visibility correction
st.markdown("""
<style>
/* Fix all Streamlit notification boxes */
[data-testid="stAlert"],
[data-testid="stNotification"],
div[role="alert"] {
    background: #172033 !important;
    border: 1px solid #38BDF8 !important;
    border-radius: 12px !important;
    padding: 16px !important;
}

/* Force readable text */
[data-testid="stAlert"] *,
[data-testid="stNotification"] *,
div[role="alert"] * {
    color: #F8FAFC !important;
    -webkit-text-fill-color: #F8FAFC !important;
    opacity: 1 !important;
}

/* Improve status and code blocks */
.stMarkdown, .stMarkdown p {
    color: #E2E8F0 !important;
}


/* FIX STREAMLIT ALERT AND MESSAGE VISIBILITY */
[data-testid="stAlert"] {
    background-color: #1E293B !important;
    border: 1px solid #38BDF8 !important;
    border-radius: 10px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #F8FAFC !important;
}

/* INFO MESSAGE */
.stAlert [data-testid="stMarkdownContainer"] {
    color: #F8FAFC !important;
}

/* SUCCESS MESSAGE */
[data-testid="stAlert"][kind="success"] {
    background-color: #123524 !important;
}

/* WARNING MESSAGE */
[data-testid="stAlert"][kind="warning"] {
    background-color: #422D0B !important;
}

/* ERROR MESSAGE */
[data-testid="stAlert"][kind="error"] {
    background-color: #451A1A !important;
}

/* QUANTUM ENGINE TEXT */
h1, h2, h3, h4 {
    color: #FFFFFF !important;
}

p, span, label, li {
    color: #E2E8F0;
}

/* FILE UPLOADER TEXT */
[data-testid="stFileUploader"] * {
    color: #F8FAFC !important;
}

/* BUTTON TEXT */
.stButton button {
    color: #FFFFFF !important;
}

/* INPUT LABELS */
.stTextInput label,
.stSelectbox label,
.stFileUploader label {
    color: #F8FAFC !important;
}

/* BLACK FONT INSIDE LIGHT-COLOURED BOXES */
[data-testid="stAlert"] *,
[data-testid="stStatusWidget"] *,
[data-testid="stCode"] *,
.stCodeBlock *,
pre,
pre code {
    color: #000000 !important;
}

/* Light information and status containers */
[data-testid="stAlert"],
[data-testid="stStatusWidget"] {
    color: #000000 !important;
}

/* Text inside bordered containers */
[data-testid="stVerticalBlockBorderWrapper"] p,
[data-testid="stVerticalBlockBorderWrapper"] span,
[data-testid="stVerticalBlockBorderWrapper"] label {
    color: #000000 !important;
}

/* File paths and code text */
code {
    color: #000000 !important;
}
</style>
""", unsafe_allow_html=True)





# FINAL BLACK FONT FIX START
st.markdown("""
<style>

/* FORCE BLACK TEXT INSIDE ALL INFORMATION BOXES */
[data-testid="stAlert"],
[data-testid="stAlert"] *,
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div,
[data-testid="stAlert"] label,
[data-testid="stAlert"] li {
    color: #000000 !important;
}

/* INFO BOX BACKGROUND */
[data-testid="stAlert"] {
    background-color: #EAF2FF !important;
}

/* SUCCESS, WARNING AND ERROR MESSAGE TEXT */
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] *,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
    color: #000000 !important;
}

/* STATUS AND APPLICATION MESSAGE BOXES */
[data-testid="stStatusWidget"] *,
[data-testid="stNotification"] * {
    color: #000000 !important;
}

/* EXPERIMENT INFORMATION BOXES */
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMarkdownContainer"] p {
    color: #000000 !important;
}

/* KEEP MAIN DASHBOARD TEXT WHITE */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #FFFFFF !important;
}

</style>
""", unsafe_allow_html=True)
# FINAL BLACK FONT FIX END

